"""Deployment check on whole CelebA-Spoof test photos: the Pi's own detector and crops for every model.

    python -m src.training.full_images --work work/team --shards 16

Each photo goes through exactly the code the Pi runs (src/edge/vision.py): YuNet at the Pi's detector
width, the YuNet -> RetinaFace box mapping, then each model's own crop (2.7x for the pre-trained
MiniFASNetV2, 1.5x for the team model) at 80x80. Photos come from the official test split, so no person
was seen in training; labels (spoof type, illumination) are joined from label.csv by file name.
No quality gates are applied (these are single photos, not a live camera); photos without a face are counted.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.edge.settings import ROOT as PROJECT, load_config as load_pad_config

from .data import CONFIG, download, label_index, load_config


def pick_shards(names, n):
    """n test shards spread evenly over the split (deterministic)."""
    test = sorted(x for x in names if "/test-" in x)
    if n >= len(test):
        return test
    return [test[int(round(i * (len(test) - 1) / max(1, n - 1)))] for i in range(n)]


def run(cfg, work, shards, team_onnx, local_dir=None):
    import cv2
    import onnxruntime as ort
    import pyarrow.parquet as pq

    from src.edge.vision import YuNetDetector, crop_patch, to_training_box

    from .lbp_svm import features

    pad = load_pad_config()
    pre = pad["preprocessing"]
    det = YuNetDetector(PROJECT / pre["detector_model"]["path"], pre["detector_input_width"], pre["detector_score"])
    adapt = pre["box_to_training_geometry"]
    models = {"minifasnet_v2_pretrained": (PROJECT / "models/minifasnet_v2_2.7_80x80.onnx", 2.7),
              "team": (Path(team_onnx), cfg["data"]["crop_scale"])}
    previous = PROJECT / "models/team_minifasnet_v2_1.5_80x80.onnx"  # v0.2.0, fetched by src.edge.fetch_models
    if previous.is_file() and Path(team_onnx).name != previous.name:
        models["team_v020"] = (previous, 1.5)
    sess = {k: ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]) for k, (p, _) in models.items()}
    lbp = None
    lbp_path = Path(work) / "model" / "lbp_svm.pkl"
    if lbp_path.is_file():
        import pickle

        lbp = pickle.loads(lbp_path.read_bytes())
    labels, _ = label_index(download(cfg, work))
    labels = labels[labels["split"] == "test"].assign(name=lambda d: d["path"].str.split("/").str[-1])
    labels = labels.drop_duplicates("name").set_index("name")
    repo = cfg["eval"]["full_images"]["hf_dataset"]
    if local_dir:
        names = sorted(str(q.relative_to(local_dir)) for q in Path(local_dir).rglob("*.parquet"))
    else:
        from huggingface_hub import HfApi

        names = [f.path for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="data")]
    rows = []
    for shard in pick_shards(names, shards):
        if local_dir:
            local = str(Path(local_dir) / shard)
        else:
            from huggingface_hub import hf_hub_download

            local = hf_hub_download(repo, shard, repo_type="dataset", cache_dir=str(Path(work) / "hub"))
        table = pq.read_table(local, columns=["Filepath", "Class"]).to_pylist()
        for r in table:
            name = r["Filepath"]["path"]
            img = cv2.imdecode(np.frombuffer(r["Filepath"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
            lab = labels.loc[name] if name in labels.index else None
            row = {"name": name, "live": int(r["Class"] == "live"), "labelled": lab is not None,
                   "spoof_type": lab["spoof_type"] if lab is not None else ("live" if r["Class"] == "live" else "?"),
                   "illumination": lab["illumination"] if lab is not None else "-", "face": False}
            faces = det.detect(img) if img is not None else []
            if faces:
                box = to_training_box(faces[0].box, adapt)
                row["face"] = True
                for k, (_, scale) in models.items():
                    x = crop_patch(img, box, scale).transpose(2, 0, 1)[None].astype(np.float32)
                    row[k] = float(sess[k].run(None, {"input": x})[0][0, 1])
                if lbp is not None:
                    d = lbp.decision_function(features(crop_patch(img, box, cfg["data"]["crop_scale"]))[None])[0]
                    row["lbp_svm"] = float(1 / (1 + np.exp(-d)))
            rows.append(row)
        if not local_dir:
            blob = Path(local).resolve()  # the hub cache keeps a symlink to the blob: free both
            Path(local).unlink(missing_ok=True)
            blob.unlink(missing_ok=True)
        print(f"[full] {shard}: {len(rows)} photos so far", flush=True)
    df = pd.DataFrame(rows)
    out = Path(work) / "scores"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "full_images.csv", index=False)
    info = {"photos": len(df), "no_face": int((~df["face"]).sum()), "unlabelled": int((~df["labelled"]).sum()),
            "detector_width": pre["detector_input_width"]}
    (out / "full_images.json").write_text(json.dumps(info, indent=2))
    print(f"[full] {info}")
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="work/team")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--shards", type=int, default=0, help="override eval.full_images.test_shards")
    ap.add_argument("--team-onnx", default=None)
    ap.add_argument("--local-photos", default=None, help="folder of parquet files instead of the Hub (tests)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    shards = args.shards or cfg["eval"]["full_images"]["test_shards"]
    team = args.team_onnx or str(Path(args.work) / "model" / f"{cfg['name']}.onnx")
    run(cfg, args.work, shards, team, args.local_photos)


if __name__ == "__main__":
    main()
