"""DVC stage `train`: train the PAD CNN and choose its threshold on validation data.

Outputs: artifacts/models/model.keras (DVC-cached, pushed to the DVC remote),
         artifacts/models/model_card.json (version, threshold, data version, sizes),
         artifacts/metrics/training_history.json
"""

import os
import subprocess
import time

import numpy as np

from .common import (ART_DATA, ART_METRICS, MODEL_CARD, MODEL_FILE, choose_threshold, data_version, load_params,
                     log, now_iso, pad_metrics, write_json)
from .model import build_model, load_set, predict, tf


def git_sha():
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:7]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    p = load_params()
    t = p["train"]
    tf.keras.utils.set_random_seed(int(t["seed"]))
    tf.config.experimental.enable_op_determinism()

    x_tr, y_tr, _ = load_set(ART_DATA, "train")
    x_va, y_va, meta_va = load_set(ART_DATA, "val")
    n_live, n_att = float(y_tr.sum()), float(len(y_tr) - y_tr.sum())
    class_weight = {0: len(y_tr) / (2 * n_att), 1: len(y_tr) / (2 * n_live)}   # live:attack imbalance

    model = build_model(int(p["data"]["img_size"]), float(t["learning_rate"]))
    start = time.time()
    hist = model.fit(
        x_tr.astype(np.float32) / 255.0, y_tr,
        validation_data=(x_va.astype(np.float32) / 255.0, y_va),
        epochs=int(t["epochs"]), batch_size=int(t["batch_size"]), class_weight=class_weight, verbose=2,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=int(t["early_stopping_patience"]),
                                                    restore_best_weights=True)],
    )
    seconds = time.time() - start

    val_scores = predict(model, x_va)
    thr = choose_threshold(val_scores, y_va, float(t["target_bpcer"]))
    val = pad_metrics(val_scores, y_va, [m["attack_type"] for m in meta_va], thr)

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_FILE)
    version = f'{p["model"]["name"]}@{p["model"]["version"]}'
    write_json(MODEL_CARD, {
        "model": p["model"]["name"], "version": p["model"]["version"], "model_id": version,
        "architecture": "depthwise-separable CNN (Group Task 2), input 64x64x3, sigmoid live score",
        "threshold": round(thr, 6), "threshold_rule": f"BPCER <= {t['target_bpcer']:.0%} on validation",
        "trained_at": now_iso(), "git_commit": git_sha(), "tensorflow": tf.__version__,
        "data_version": data_version(), "included_batches": list(t["include_batches"] or []),
        "train_images": len(y_tr), "val_images": len(y_va), "epochs_run": len(hist.history["loss"]),
        "training_seconds": round(seconds, 1), "parameters": int(model.count_params()),
        "validation": {k: val[k] for k in ("APCER", "APCER_max", "BPCER", "ACER", "roc_auc")},
    })
    ART_METRICS.mkdir(parents=True, exist_ok=True)
    write_json(ART_METRICS / "training_history.json", {
        "model_id": version, "epochs_run": len(hist.history["loss"]),
        "history": {k: [round(float(v), 5) for v in vals] for k, vals in hist.history.items()},
    })
    log("training", f"trained {version} on {len(y_tr)} images ({len(y_va)} val) in {seconds:.1f} s, "
                    f"threshold {thr:.4f}, val APCER_max {val['APCER_max']:.2%} BPCER {val['BPCER']:.2%}, "
                    f"batches={list(t['include_batches'] or [])}")


if __name__ == "__main__":
    main()
