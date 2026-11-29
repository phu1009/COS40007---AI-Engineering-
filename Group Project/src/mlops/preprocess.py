"""DVC stage `preprocess`: validate every dataset, then build the model-ready sets.

Inputs : data/raw/ (base set, frozen test split) and data/new/<batch>/ (new-data batches)
Outputs: artifacts/data/      X_*.npy (uint8 images), y_*.npy (1 = live), meta_*.csv
         artifacts/preprocessing/  preprocessing.json, reference_stats.json, data_validation.json

Sets
  train / val : base train/val + the train/val part of every batch listed in
                params `train.include_batches` (new subjects only, Task 1 §3.1)
  test        : base test split - frozen, its sha256 is checked on every run
  audit       : held-out part of the included batches (fixed per-condition audit set)
  new         : every valid batch NOT yet included - what the monitor checks for drift
"""

import hashlib

import numpy as np

from .common import (ART_DATA, ART_PRE, ATTACK_TYPES, DATA_NEW, DATA_RAW, QUALITY_FEATURES, load_params, log,
                     quality_features, read_manifest, write_json, write_manifest)
from .synth import LIGHTING

META_FIELDS = ["subject_id", "attack_type", "lighting", "batch"]


def subject_fraction(subject_id):
    """Stable pseudo-random number in [0, 1) per subject (same split on every run)."""
    return int(hashlib.sha1(subject_id.encode()).hexdigest()[:8], 16) / 16 ** 8


def validate(name, images, rows, size, min_images, known_subjects=frozenset()):
    """Data-quality checks; returns (ok, list of problems)."""
    problems = []
    if images.dtype != np.uint8 or images.ndim != 4 or images.shape[1:] != (size, size, 3):
        problems.append(f"images must be uint8 (N, {size}, {size}, 3), got {images.dtype} {images.shape}")
    if len(rows) != len(images):
        problems.append(f"manifest has {len(rows)} rows for {len(images)} images")
    if len(images) < min_images:
        problems.append(f"only {len(images)} images (minimum {min_images})")
    for i, r in enumerate(rows):
        if r["attack_type"] not in ATTACK_TYPES:
            problems.append(f"row {i}: unknown attack_type {r['attack_type']!r}")
        elif int(r["label"]) != (1 if r["attack_type"] == "live" else 0):
            problems.append(f"row {i}: label does not match attack_type")
        if r["lighting"] not in LIGHTING:
            problems.append(f"row {i}: unknown lighting {r['lighting']!r}")
        if not r["subject_id"]:
            problems.append(f"row {i}: missing subject_id")
        if len(problems) > 20:
            break
    labels = {int(r["label"]) for r in rows}
    if labels != {0, 1}:
        problems.append(f"needs both live and attack samples, found labels {sorted(labels)}")
    overlap = {r["subject_id"] for r in rows} & known_subjects
    if overlap:
        problems.append(f"{len(overlap)} subject(s) already in the base set (leakage risk)")
    if images.ndim == 4 and len(images):
        hashes = {hashlib.md5(img.tobytes()).hexdigest() for img in images}
        if len(hashes) < len(images):
            problems.append(f"{len(images) - len(hashes)} duplicate images")
    return not problems, problems


def take(images, rows, mask):
    idx = np.flatnonzero(mask)
    return images[idx], [rows[i] for i in idx]


def save_set(name, images, rows, size):
    if len(images) == 0:
        images = np.zeros((0, size, size, 3), np.uint8)
    np.save(ART_DATA / f"X_{name}.npy", images)
    np.save(ART_DATA / f"y_{name}.npy", np.array([int(r["label"]) for r in rows], np.int8))
    path = ART_DATA / f"meta_{name}.csv"
    if rows:
        write_manifest(path, [{k: r[k] for k in META_FIELDS} for r in rows])
    else:
        path.write_text(",".join(META_FIELDS) + "\n", encoding="utf-8")


def main():
    p = load_params()
    size = int(p["data"]["img_size"])
    min_images = int(p["monitor"]["min_batch_images"])
    include = list(p["train"]["include_batches"] or [])
    fr = p["data"]["batch_split"]
    ART_DATA.mkdir(parents=True, exist_ok=True)
    ART_PRE.mkdir(parents=True, exist_ok=True)

    # ---- base set + frozen test check
    base_x = np.load(DATA_RAW / "images.npy")
    base_rows = read_manifest(DATA_RAW / "manifest.csv")
    ok, problems = validate("base", base_x, base_rows, size, min_images)
    split = np.array([r["split"] for r in base_rows])
    expected = (DATA_RAW / "frozen_test.sha256").read_text(encoding="utf-8").strip()
    actual = hashlib.sha256(base_x[split == "test"].tobytes()).hexdigest()
    if actual != expected:
        problems.append("frozen test set changed (sha256 mismatch)")
        ok = False
    subj = {s: {r["subject_id"] for r, sp in zip(base_rows, split) if sp == s} for s in ("train", "val", "test")}
    if subj["train"] & subj["test"] or subj["val"] & subj["test"] or subj["train"] & subj["val"]:
        problems.append("subject overlap between base train/val/test")
        ok = False
    if not ok:
        raise SystemExit("base dataset failed validation: " + "; ".join(problems))
    report = {"base": {"ok": True, "images": len(base_rows), "frozen_test_sha256": actual}, "batches": {}}

    sets = {k: take(base_x, base_rows, split == k) for k in ("train", "val", "test")}
    sets["audit"] = (base_x[:0], [])
    sets["new"] = (base_x[:0], [])
    known = {r["subject_id"] for r in base_rows}

    # ---- new-data batches
    batch_dirs = sorted(d for d in DATA_NEW.iterdir() if d.is_dir()) if DATA_NEW.is_dir() else []
    pending, quarantined = [], []
    for d in batch_dirs:
        x = np.load(d / "images.npy")
        rows = read_manifest(d / "manifest.csv")
        ok, problems = validate(d.name, x, rows, size, min_images, frozenset(known))
        report["batches"][d.name] = {"ok": ok, "images": len(rows), "problems": problems,
                                     "included_in_training": d.name in include}
        if not ok:
            quarantined.append(d.name)
            log("monitoring", f"data quality: batch {d.name} REJECTED - {'; '.join(problems)}")
            continue
        known |= {r["subject_id"] for r in rows}
        if d.name in include:
            f = np.array([subject_fraction(r["subject_id"]) for r in rows])
            for name, mask in (("train", f < fr[0]), ("val", (f >= fr[0]) & (f < fr[0] + fr[1])),
                               ("audit", f >= fr[0] + fr[1])):
                bx, br = take(x, rows, mask)
                sx, sr = sets[name]
                sets[name] = (np.concatenate([sx, bx]), sr + br)
        else:
            pending.append(d.name)
            sx, sr = sets["new"]
            sets["new"] = (np.concatenate([sx, x]), sr + rows)
    missing = [b for b in include if b not in report["batches"]]
    if missing:
        raise SystemExit(f"params train.include_batches lists unknown batches: {missing}")

    for name, (x, rows) in sets.items():
        save_set(name, x, rows, size)

    # ---- reference statistics of the training data (also usable as Pi telemetry reference)
    feats = quality_features(sets["train"][0])
    reference = {k: {"mean": round(float(np.mean(v)), 3), "std": round(float(np.std(v)), 3),
                     "p05": round(float(np.percentile(v, 5)), 3), "p50": round(float(np.percentile(v, 50)), 3),
                     "p95": round(float(np.percentile(v, 95)), 3)} for k, v in feats.items()}
    write_json(ART_PRE / "reference_stats.json", {"features": QUALITY_FEATURES, "train_images": len(sets["train"][1]),
                                                  "stats": reference})
    sizes = {k: len(v[1]) for k, v in sets.items()}
    write_json(ART_PRE / "preprocessing.json", {
        "img_size": size, "input": "RGB uint8 stored, model input = pixels / 255 (float32)",
        "base_split": "subject-disjoint 60/20/20, test frozen (sha256 checked)",
        "batch_split": {"train": fr[0], "val": fr[1], "audit": fr[2], "by": "subject"},
        "included_batches": include, "pending_batches": pending, "quarantined_batches": quarantined,
        "sizes": sizes,
    })
    write_json(ART_PRE / "data_validation.json", report)
    log("monitoring", f"preprocess: sizes {sizes}; included={include} pending={pending} quarantined={quarantined}")


if __name__ == "__main__":
    main()
