"""CelebA-Spoof for the team model: download, label index, subject-disjoint splits, 80x80 crops.

Two sources (data.source in configs/team_model.yaml): the dataset's own 1.5x crops (v0.2.0), or
"photos": whole photos cropped by the Pi's own YuNet at the model's crop scale (v0.3.0, src/training/photos.py).

    python -m src.training.data --work work/team            # download + build work/team/data/*.npz

Images and crops stay in the work folder (git-ignored); only counts go into the report.
Labels come from the dataset's label.csv (the 44 CelebA-Spoof annotations per image).
"""

import argparse
import concurrent.futures as cf
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "team_model.yaml"

SPOOF_TYPES = {1: "photo", 2: "poster", 3: "a4_print", 4: "face_mask", 5: "upper_body_mask", 6: "region_mask",
               7: "pc_screen", 8: "pad_screen", 9: "phone_screen", 10: "3d_mask"}
ILLUMINATION = {1: "normal", 2: "strong", 3: "back", 4: "dark"}
ENVIRONMENT = {1: "indoor", 2: "outdoor"}
# CelebA face attributes (label.csv columns 0-39) used for the bias breakdown of bona fide faces
ATTRIBUTES = {"male": 20, "young": 39, "eyeglasses": 15, "pale_skin": 26, "heavy_makeup": 18, "wearing_hat": 35}


def load_config(path=CONFIG):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def label_source(cfg):
    """Where the crops and label.csv come from: data.labels for the "photos" source, else data itself."""
    return cfg["data"].get("labels", cfg["data"])


def download(cfg, work):
    """The crop archive (split in parts on the Hub) -> work/raw/<root>. Skips work that is already done."""
    d = label_source(cfg)
    raw = Path(work) / "raw"
    if (raw / d["root"] / "label.csv").is_file():
        return raw / d["root"]
    from huggingface_hub import hf_hub_download

    raw.mkdir(parents=True, exist_ok=True)
    joined = raw / "archive.zip"
    with open(joined, "wb") as out:
        for name in d["files"]:
            part = hf_hub_download(d["hf_dataset"], name, repo_type="dataset", cache_dir=str(raw / "hub"))
            with open(part, "rb") as f:
                shutil.copyfileobj(f, out, 1 << 24)
    shutil.rmtree(raw / "hub", ignore_errors=True)
    with zipfile.ZipFile(joined) as z:
        z.extractall(raw)
    joined.unlink()
    return raw / d["root"]


def label_index(root):
    """One row per image: path, split, subject, live, spoof type, illumination, environment, face attributes."""
    lab = pd.read_csv(Path(root) / "label.csv", index_col=0)
    parts = lab.index.str.split("/", expand=True)
    df = pd.DataFrame({"path": lab.index, "split": parts.get_level_values(0), "subject": parts.get_level_values(1),
                       "live": (lab["43"].to_numpy() == 0).astype(np.int8),
                       "spoof_type": lab["40"].map(SPOOF_TYPES).fillna("live").to_numpy(),
                       "illumination": lab["41"].map(ILLUMINATION).fillna("-").to_numpy(),
                       "environment": lab["42"].map(ENVIRONMENT).fillna("-").to_numpy()})
    for name, col in ATTRIBUTES.items():
        df[name] = np.where(df["live"] == 1, lab[str(col)].to_numpy(), -1).astype(np.int8)  # live faces only
    exists = np.array([(Path(root) / p).is_file() for p in df["path"]])
    return df[exists].reset_index(drop=True), int((~exists).sum())


def assign_splits(df, cfg):
    """train / val (10 % of the train SUBJECTS) / test (official intra-test), then sample per class."""
    d = cfg["data"]
    rng = np.random.default_rng(d["seed"])
    # the official split has a few subject ids in both train and test: keep them in test only
    overlap = set(df.loc[df["split"] == "train", "subject"]) & set(df.loc[df["split"] == "test", "subject"])
    df = df[~((df["split"] == "train") & df["subject"].isin(overlap))]
    subjects = np.array(sorted(df.loc[df["split"] == "train", "subject"].unique()))
    val_subj = set(rng.choice(subjects, int(round(len(subjects) * d["val_subject_fraction"])), replace=False))
    df = df.copy()
    df.loc[(df["split"] == "train") & df["subject"].isin(val_subj), "split"] = "val"
    keep = []
    for split, limit in (("train", d["max_train_per_class"]), ("val", d["max_val_per_class"]),
                         ("test", d.get("max_test", 0))):
        part = df[df["split"] == split]
        if split == "test":
            keep.append(part.sample(n=limit, random_state=d["seed"]) if limit and len(part) > limit else part)
            continue
        for live in (0, 1):
            g = part[part["live"] == live]
            keep.append(g.sample(n=min(limit, len(g)), random_state=d["seed"]) if limit else g)
    out = pd.concat(keep).sort_values(["split", "subject", "path"]).reset_index(drop=True)
    out.attrs["dropped_overlap_subjects"] = sorted(overlap)
    for a in ("train", "val"):
        for b in ("val", "test"):
            if a != b:
                shared = set(out.loc[out["split"] == a, "subject"]) & set(out.loc[out["split"] == b, "subject"])
                assert not shared, f"subjects in both {a} and {b}: {sorted(shared)[:5]}"
    return out


def read_crop(path, size):
    """BGR uint8 size x size, resized like src/edge/vision.crop_patch (cv2 INTER_LINEAR)."""
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    return cv2.resize(img, (size, size))


def load_images(paths, size, workers=8):
    out = np.empty((len(paths), size, size, 3), np.uint8)
    with cf.ThreadPoolExecutor(workers) as ex:
        for i, img in enumerate(ex.map(lambda p: read_crop(p, size), paths, chunksize=256)):
            out[i] = img
    return out


def build(cfg, work, local_photos=None, workers=0):
    root = download(cfg, work)
    df, missing = label_index(root)
    if cfg["data"].get("source") == "photos":  # whole photos through the Pi's detector and crop (v0.3.0)
        from .photos import build as build_photos

        counts = build_photos(cfg, work, df, local_photos, workers)
        counts["labels_without_file"] = missing
        (Path(work) / "data" / "counts.json").write_text(json.dumps(counts, indent=2))
        return counts
    df = assign_splits(df, cfg)
    data = Path(work) / "data"
    data.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split].reset_index(drop=True)
        x = load_images([root / p for p in part["path"]], cfg["data"]["input_size"])
        np.savez(data / f"{split}.npz", x=x, y=part["live"].to_numpy())
        part.to_csv(data / f"{split}.csv", index=False)
        counts[split] = {"images": len(part), "subjects": int(part["subject"].nunique()),
                         "live": int(part["live"].sum()), "spoof": int((1 - part["live"]).sum()),
                         "spoof_types": part.loc[part["live"] == 0, "spoof_type"].value_counts().to_dict()}
        print(f"[data] {split}: {counts[split]}")
    counts["labels_without_file"] = missing
    counts["train_subjects_dropped_also_in_test"] = df.attrs.get("dropped_overlap_subjects", [])
    (data / "counts.json").write_text(json.dumps(counts, indent=2))
    return counts


def load_split(work, split):
    z = np.load(Path(work) / "data" / f"{split}.npz")
    return z["x"], z["y"], pd.read_csv(Path(work) / "data" / f"{split}.csv", dtype={"subject": str})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="work/team")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--local-photos", default=None, help="folder of parquet files instead of the Hub (tests)")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args(argv)
    build(load_config(args.config), args.work, args.local_photos, args.workers)


if __name__ == "__main__":
    main()
