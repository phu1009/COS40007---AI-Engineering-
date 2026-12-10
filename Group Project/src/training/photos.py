"""CelebA-Spoof whole photos -> the Pi's own face crops (data source "photos", team model v0.3.0).

    python -m src.training.data --work work/team        # with data.source: photos in configs/team_model.yaml

Every photo goes through exactly the code the Pi runs (src/edge/vision.py): YuNet at the Pi's detector
width, the YuNet -> RetinaFace box mapping and crop_patch at the model's crop scale (2.7x, like the
pre-trained MiniFASNetV2), so training, test and deployment see the same crops. Photos come from the
official train / test split; subject, attack type, lighting and face attributes are joined from the
crop dataset's label.csv by file name (the original CelebA-Spoof image id).
"""

import concurrent.futures as cf
import os
from pathlib import Path

import numpy as np
import pandas as pd

_DET = None  # one YuNet per worker process


def _init(model_path, width, score, adapt, scale, size):
    import cv2

    from src.edge.vision import YuNetDetector

    global _DET
    cv2.setNumThreads(1)
    _DET = (YuNetDetector(model_path, width, score), adapt, scale, size)


def _crop(item):
    """(name, jpeg/png bytes) -> (name, 80x80 BGR crop or None when no face is found)."""
    import cv2

    from src.edge.vision import crop_patch, to_training_box

    det, adapt, scale, size = _DET
    name, data = item
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return name, None
    faces = det.detect(img)
    if not faces:
        return name, None
    return name, crop_patch(img, to_training_box(faces[0].box, adapt), scale, size)


def shard_names(cfg, local_dir=None):
    """All parquet files of the photo dataset, from the Hub or a local folder (tests)."""
    if local_dir:
        return sorted(str(p.relative_to(local_dir)) for p in Path(local_dir).rglob("*.parquet"))
    from huggingface_hub import HfApi

    repo = cfg["data"]["photos"]["hf_dataset"]
    return sorted(f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="data"))


def pick(names, split, n):
    """n shards of one split, spread evenly (deterministic: the same shards every run)."""
    chosen = sorted(x for x in names if f"/{split}-" in f"/{x.split('/')[-1]}")
    if n <= 0 or n >= len(chosen):
        return chosen
    return [chosen[int(round(i * (len(chosen) - 1) / max(1, n - 1)))] for i in range(n)]


def fetch(cfg, shard, work, local_dir=None):
    if local_dir:
        return Path(local_dir) / shard
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(cfg["data"]["photos"]["hf_dataset"], shard, repo_type="dataset",
                                cache_dir=str(Path(work) / "hub")))


def drop(path, local_dir=None):
    if local_dir:
        return
    blob = Path(path).resolve()  # the hub cache keeps a symlink to the blob: free both
    Path(path).unlink(missing_ok=True)
    blob.unlink(missing_ok=True)


def crop_shards(cfg, shards, work, workers=0, local_dir=None):
    """Detect and crop every photo of these shards. Returns (names, live flags, crops, photos seen)."""
    import pyarrow.parquet as pq

    from src.edge.settings import ROOT as PROJECT, load_config as load_pad_config

    pre = load_pad_config()["preprocessing"]
    d = cfg["data"]
    init = (str(PROJECT / pre["detector_model"]["path"]), pre["detector_input_width"], pre["detector_score"],
            pre["box_to_training_geometry"], float(d["crop_scale"]), int(d["input_size"]))
    names, live, crops, seen = [], [], [], 0
    with cf.ProcessPoolExecutor(workers or os.cpu_count() or 2, initializer=_init, initargs=init) as ex:
        for shard in shards:
            path = fetch(cfg, shard, work, local_dir)
            rows = pq.read_table(path, columns=["Filepath", "Class"]).to_pylist()
            drop(path, local_dir)
            cls = {r["Filepath"]["path"]: r["Class"] for r in rows}
            items = [(r["Filepath"]["path"], r["Filepath"]["bytes"]) for r in rows]
            seen += len(items)
            for name, crop in ex.map(_crop, items, chunksize=64):
                if crop is not None:
                    names.append(name)
                    live.append(int(cls[name] == "live"))
                    crops.append(crop)
            print(f"[photos] {shard}: {len(names)} faces from {seen} photos", flush=True)
    x = np.stack(crops) if crops else np.empty((0, d["input_size"], d["input_size"], 3), np.uint8)
    return np.array(names), np.array(live, np.int8), x, seen


def build(cfg, work, labels, local_dir=None, workers=0):
    """labels: data.label_index() of the crop dataset (one row per original image). Writes work/data/*.npz."""
    d, p = cfg["data"], cfg["data"]["photos"]
    rng = np.random.default_rng(d["seed"])
    lab = labels.assign(name=labels["path"].str.split("/").str[-1]).drop_duplicates("name").set_index("name")
    all_shards = shard_names(cfg, local_dir)
    counts, parts = {}, {}
    for split, n in (("train", p["train_shards"]), ("test", p["test_shards"])):
        names, live, x, seen = crop_shards(cfg, pick(all_shards, split, n), work, workers, local_dir)
        meta = pd.DataFrame({"path": names, "live": live})
        joined = meta["path"].isin(lab.index)
        meta = meta.join(lab.drop(columns=["path", "live"]), on="path")
        meta["split"] = split
        meta["spoof_type"] = np.where(meta["live"] == 1, "live", meta["spoof_type"].fillna("?"))
        for c in ("illumination", "environment"):
            meta[c] = meta[c].fillna("-")
        for c in ("subject",):
            meta[c] = meta[c].fillna("")
        meta = meta.fillna(-1)
        flags = [c for c in meta.columns if c not in ("path", "split", "subject", "spoof_type", "illumination", "environment")]
        meta[flags] = meta[flags].astype(np.int8)  # live + face attributes: 0 / 1 / -1, not 1.0 after the join's NaN
        counts[f"{split}_photos"] = {"photos": seen, "faces": len(names), "no_face": seen - len(names),
                                     "labels_joined": int(joined.sum())}
        if split == "train":  # only photos whose subject is known can be split by person
            keep = joined.to_numpy()
            meta, x = meta[keep].reset_index(drop=True), x[keep]
        parts[split] = (meta, x)
    train_meta, train_x = parts["train"]
    test_meta, test_x = parts["test"]
    overlap = set(train_meta["subject"]) & set(test_meta.loc[test_meta["subject"] != "", "subject"])
    ok = ~train_meta["subject"].isin(overlap).to_numpy()
    train_meta, train_x = train_meta[ok].reset_index(drop=True), train_x[ok]
    subjects = np.array(sorted(train_meta["subject"].unique()))
    val_subj = set(rng.choice(subjects, int(round(len(subjects) * d["val_subject_fraction"])), replace=False))
    train_meta.loc[train_meta["subject"].isin(val_subj), "split"] = "val"
    data = Path(work) / "data"
    data.mkdir(parents=True, exist_ok=True)
    for split, limit in (("train", d["max_train_per_class"]), ("val", d["max_val_per_class"]), ("test", 0)):
        if split == "test":
            meta, x = test_meta, test_x
        else:
            idx = []
            for c in (0, 1):
                pool = np.flatnonzero((train_meta["split"].to_numpy() == split) & (train_meta["live"].to_numpy() == c))
                idx.append(np.sort(rng.choice(pool, min(limit, len(pool)), replace=False)) if limit else pool)
            idx = np.concatenate(idx)
            meta, x = train_meta.iloc[idx].reset_index(drop=True), train_x[idx]
        np.savez(data / f"{split}.npz", x=x, y=meta["live"].to_numpy())
        meta.to_csv(data / f"{split}.csv", index=False)
        counts[split] = {"images": len(meta), "subjects": int(meta.loc[meta["subject"] != "", "subject"].nunique()),
                         "live": int(meta["live"].sum()), "spoof": int((1 - meta["live"]).sum()),
                         "spoof_types": meta.loc[meta["live"] == 0, "spoof_type"].value_counts().to_dict()}
        print(f"[photos] {split}: {counts[split]}", flush=True)
    counts["train_subjects_dropped_also_in_test"] = sorted(overlap)
    tr = set(train_meta.loc[train_meta["split"] == "train", "subject"])
    assert not tr & set(train_meta.loc[train_meta["split"] == "val", "subject"]), "a subject in train and val"
    assert not tr & set(test_meta["subject"]) - {""}, "a subject in train and test"
    return counts
