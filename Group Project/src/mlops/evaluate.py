"""DVC stage `evaluate`: ISO/IEC 30107-3 metrics of the current model.

  test  : frozen base test set (unseen subjects) - overall and per lighting condition
  audit : held-out part of the new-data batches already used for training (per condition)
Outputs: artifacts/metrics/evaluation_metrics.json, monitoring/reports/performance_report.html
"""

import time

import numpy as np

from .common import ART_DATA, ART_METRICS, MODEL_CARD, MODEL_FILE, MON_REPORTS, pad_metrics, read_json, write_json
from .model import load_model, load_set, predict


def breakdown(scores, y, meta, thr, key):
    out = {}
    for value in sorted({m[key] for m in meta}):
        idx = np.array([m[key] == value for m in meta])
        out[value] = pad_metrics(scores[idx], y[idx], [m["attack_type"] for m in np.array(meta)[idx]], thr)
    return out


def evaluate_model(model, threshold):
    """Metrics of `model` on the test and audit sets (also used by the champion-challenger gate)."""
    result = {}
    for name in ("test", "audit"):
        x, y, meta = load_set(ART_DATA, name)
        if len(y) == 0:
            result[name] = None
            continue
        s = predict(model, x)
        m = pad_metrics(s, y, [r["attack_type"] for r in meta], threshold)
        m["by_lighting"] = breakdown(s, y, meta, threshold, "lighting")
        if name == "audit":
            m["by_batch"] = breakdown(s, y, meta, threshold, "batch")
        result[name] = m
        result[f"_{name}_scores"] = (s, y, meta)
    return result


def cpu_latency(model, x, n=100):
    """Single-image inference time on this machine (CI runner proxy, NOT the Raspberry Pi)."""
    x = x[:1].astype(np.float32) / 255.0
    for _ in range(5):
        model(x, training=False)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        model(x, training=False)
        times.append((time.perf_counter() - t) * 1000)
    return {"median_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2),
            "note": "measured on the CI runner CPU; Pi 3 latency is measured on the device (src/edge/bench.py)"}


def main():
    card = read_json(MODEL_CARD)
    model = load_model(MODEL_FILE)
    res = evaluate_model(model, card["threshold"])
    x_test, _, _ = load_set(ART_DATA, "test")
    out = {"model_id": card["model_id"], "threshold": card["threshold"], "data_version": card["data_version"],
           "test": res["test"], "audit": res["audit"], "cpu_latency": cpu_latency(model, x_test)}
    write_json(ART_METRICS / "evaluation_metrics.json", out)

    from .report import performance_report
    MON_REPORTS.mkdir(parents=True, exist_ok=True)
    (MON_REPORTS / "performance_report.html").write_text(performance_report(out, res, card), encoding="utf-8")
    t = res["test"]
    print(f"{card['model_id']} test: APCER {t['APCER']} BPCER {t['BPCER']:.2%} ACER {t['ACER']:.2%} "
          f"AUC {t['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
