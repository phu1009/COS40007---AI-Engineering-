"""Classic baseline: colour LBP histograms + RBF SVM (Boulkenafet, Komulainen & Hadid, 2016).

    python -m src.training.lbp_svm --work work/team

Uniform LBP (P=8, R=1, 59 bins) on each channel of YCrCb and HSV -> 354 features per crop, scaled,
then an RBF SVM on a class-balanced sample of the train crops. The SVM decision value is turned into
a 0-1 score with a logistic function so the same threshold rule as the CNNs applies.
"""

import argparse
import concurrent.futures as cf
import json
import pickle
import time
from pathlib import Path

import numpy as np

from .data import CONFIG, load_config, load_split


def features(img_bgr):
    import cv2
    from skimage.feature import local_binary_pattern

    out = []
    for conv in (cv2.COLOR_BGR2YCrCb, cv2.COLOR_BGR2HSV):
        c = cv2.cvtColor(img_bgr, conv)
        for ch in range(3):
            lbp = local_binary_pattern(c[:, :, ch], 8, 1, "nri_uniform")
            h, _ = np.histogram(lbp, bins=59, range=(0, 59))
            out.append(h / h.sum())
    return np.concatenate(out).astype(np.float32)


def all_features(x, workers=4):
    with cf.ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(features, x, chunksize=512)))


def run(cfg, work):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC

    b = cfg["baseline_lbp"]
    rng = np.random.default_rng(cfg["data"]["seed"])
    xtr, ytr, _ = load_split(work, "train")
    idx = np.concatenate([rng.choice(np.flatnonzero(ytr == c), min(b["max_train_per_class"], int((ytr == c).sum())),
                                     replace=False) for c in (0, 1)])
    t0 = time.time()
    clf = make_pipeline(StandardScaler(), SVC(C=b["C"], kernel="rbf", gamma="scale"))
    clf.fit(all_features(xtr[idx]), ytr[idx])
    fit_s = time.time() - t0
    out = Path(work) / "scores"
    out.mkdir(parents=True, exist_ok=True)
    for split in ("val", "test"):
        x, _, _ = load_split(work, split)
        d = clf.decision_function(all_features(x))
        np.save(out / f"lbp_svm_{split}.npy", 1 / (1 + np.exp(-d)))
    t1 = time.time()
    xv, _, _ = load_split(work, "val")
    clf.decision_function(all_features(xv[:500], workers=1))
    per_crop_ms = (time.time() - t1) * 1000 / 500
    mdir = Path(work) / "model"
    mdir.mkdir(parents=True, exist_ok=True)
    with open(mdir / "lbp_svm.pkl", "wb") as f:
        pickle.dump(clf, f)
    info = {"train_samples": int(len(idx)), "support_vectors": int(clf[-1].support_vectors_.shape[0]),
            "fit_seconds": round(fit_s, 1), "ms_per_crop_runner": round(per_crop_ms, 2)}
    (mdir / "lbp_svm.json").write_text(json.dumps(info, indent=2))
    print(f"[lbp] {info}")
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="work/team")
    ap.add_argument("--config", default=str(CONFIG))
    args = ap.parse_args(argv)
    run(load_config(args.config), args.work)


if __name__ == "__main__":
    main()
