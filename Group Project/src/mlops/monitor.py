"""DVC stage `monitor`: drift, performance and data-quality monitoring of the CURRENT model on the
new data that is not yet used for training, plus the retraining decision (Task 1 §3.2-3.3).

  data drift      : PSI (reference = training images) on image-quality features; a feature
                    drifts when PSI > psi_threshold AND the KS test is significant (p < ks_alpha)
  score drift     : PSI of the model's live scores (new data vs. validation data)
  performance     : APCER / BPCER / ACER of the current model on the new labelled data
                    (red-team audit). Alert if APCER or BPCER > 10 % or ACER > released + 3 pts
  data quality    : batches rejected by the preprocess validation
  new attack type : attack instrument not present in the training data
  volume          : new data >= 10 % of the training set (Task 1 time-based rule)

Outputs: monitoring/reports/drift_report.json, monitoring/reports/decision.json,
         artifacts/metrics/monitoring_metrics.json
"""

from collections import Counter

import numpy as np

from .common import (ART_DATA, ART_METRICS, ART_PRE, MODEL_CARD, MODEL_FILE, MON_REPORTS, QUALITY_FEATURES, ks_test,
                     load_params, log, now_iso, pad_metrics, psi, quality_features, read_json, write_json)


def main():
    p = load_params()
    mp = p["monitor"]
    card = read_json(MODEL_CARD)
    thr = float(card["threshold"])
    pre = read_json(ART_PRE / "preprocessing.json")
    validation = read_json(ART_PRE / "data_validation.json")
    released = read_json(ART_METRICS / "evaluation_metrics.json")

    from .model import load_model, load_set, predict
    x_new, y_new, meta_new = load_set(ART_DATA, "new")
    x_tr, _, meta_tr = load_set(ART_DATA, "train")
    pending, quarantined = pre["pending_batches"], pre["quarantined_batches"]

    drift = {"generated_at": now_iso(), "model_id": card["model_id"], "reference": "training images",
             "current": pending, "n_reference": len(x_tr), "n_current": len(x_new),
             "psi_threshold": mp["psi_threshold"], "ks_alpha": mp["ks_alpha"], "features": {}}
    metrics = {"generated_at": now_iso(), "model_id": card["model_id"], "threshold": thr,
               "pending_batches": pending, "new_images": len(x_new)}
    reasons, alerts = [], []

    for b in quarantined:
        problems = validation["batches"][b]["problems"]
        alerts.append({"severity": "warning", "type": "data_quality",
                       "message": f"batch {b} rejected by data validation: {'; '.join(problems[:3])}"})

    if len(x_new) == 0:
        drift["status"] = "no_new_data"
        metrics["status"] = "no_new_data"
        log("monitoring", f"monitor: no new data; model {card['model_id']} unchanged")
    else:
        # ---- data drift on image-quality features
        ref, cur = quality_features(x_tr), quality_features(x_new)
        drifted = []
        for k in QUALITY_FEATURES:
            v = psi(ref[k], cur[k], int(mp["psi_bins"]))
            d, pval = ks_test(ref[k], cur[k])
            flag = v > mp["psi_threshold"] and pval < mp["ks_alpha"]
            drift["features"][k] = {"psi": round(v, 4), "ks_stat": round(d, 4), "ks_p": round(pval, 6),
                                    "ref_mean": round(float(ref[k].mean()), 3),
                                    "cur_mean": round(float(cur[k].mean()), 3), "drift": bool(flag)}
            log("drift_detection", f"{k}: PSI={v:.3f} KS={d:.3f} p={pval:.2g} ref_mean={ref[k].mean():.2f} "
                                   f"cur_mean={cur[k].mean():.2f} -> {'DRIFT' if flag else 'ok'}")
            if flag:
                drifted.append(k)

        # ---- score drift + performance of the current model on the new labelled data
        model = load_model(MODEL_FILE)
        x_va, _, _ = load_set(ART_DATA, "val")
        s_new, s_val = predict(model, x_new), predict(model, x_va)
        score_psi = psi(s_val, s_new, int(mp["psi_bins"]))
        drift["score_psi"] = round(score_psi, 4)
        drift["data_drift"] = bool(drifted)
        drift["drifted_features"] = drifted
        drift["status"] = "drift" if drifted else "stable"
        log("drift_detection", f"live-score PSI (new vs validation) = {score_psi:.3f}")

        types = [m["attack_type"] for m in meta_new]
        perf = pad_metrics(s_new, y_new, types, thr)
        perf["by_batch"] = {}
        for b in pending:
            idx = np.array([m["batch"] == b for m in meta_new])
            perf["by_batch"][b] = pad_metrics(s_new[idx], y_new[idx], list(np.array(types)[idx]), thr)
        perf["by_lighting"] = {}
        for light in sorted({m["lighting"] for m in meta_new}):
            idx = np.array([m["lighting"] == light for m in meta_new])
            perf["by_lighting"][light] = pad_metrics(s_new[idx], y_new[idx], list(np.array(types)[idx]), thr)
        metrics["performance_on_new_data"] = perf
        metrics["status"] = "evaluated"

        released_acer = (released or {}).get("test", {}).get("ACER")
        perf_alerts = []
        if perf["APCER_max"] is not None and perf["APCER_max"] > mp["apcer_max"]:
            worst = max(perf["APCER"], key=perf["APCER"].get)
            perf_alerts.append(f"APCER {perf['APCER_max']:.1%} > {mp['apcer_max']:.0%} (worst: {worst})")
        if perf["BPCER"] is not None and perf["BPCER"] > mp["bpcer_max"]:
            perf_alerts.append(f"BPCER {perf['BPCER']:.1%} > {mp['bpcer_max']:.0%}")
        if released_acer is not None and perf["ACER"] is not None and perf["ACER"] > released_acer + mp["acer_margin"]:
            perf_alerts.append(f"ACER {perf['ACER']:.1%} vs released {released_acer:.1%} (+{mp['acer_margin']:.0%} limit)")

        train_types = {m["attack_type"] for m in meta_tr}
        new_types = sorted(set(types) - train_types)
        ratio = len(x_new) / max(len(x_tr), 1)
        metrics.update({"new_attack_types": new_types, "new_data_ratio": round(ratio, 4),
                        "class_counts": dict(Counter(types))})

        if drifted:
            alerts.append({"severity": "warning", "type": "data_drift",
                           "message": "data drift on " + ", ".join(
                               f"{k} (PSI {drift['features'][k]['psi']:.2f})" for k in drifted)})
        if perf_alerts:
            reasons.append("performance: " + "; ".join(perf_alerts))
            alerts.append({"severity": "critical", "type": "performance", "message": "; ".join(perf_alerts)})
        if new_types:
            reasons.append(f"new attack type(s): {', '.join(new_types)}")
            alerts.append({"severity": "warning", "type": "concept_drift",
                           "message": f"new attack instrument(s) in the audit data: {', '.join(new_types)}"})
        if ratio >= mp["new_data_ratio"]:
            reasons.append(f"new data = {ratio:.0%} of the training set (>= {mp['new_data_ratio']:.0%})")
        log("monitoring", f"monitor: {len(x_new)} new images from {pending}; drift={drifted or 'none'}; "
                          f"APCER_max={perf['APCER_max']:.2%} BPCER={perf['BPCER']:.2%} ACER={perf['ACER']:.2%}; "
                          f"ratio={ratio:.1%}; reasons={reasons or 'none'}")

    decision = {"generated_at": now_iso(), "model_id": card["model_id"], "pending_batches": pending,
                "retrain_recommended": bool(reasons) and bool(pending), "reasons": reasons, "alerts": alerts,
                "data_drift": drift.get("data_drift", False), "status": drift["status"]}
    if pending and not reasons:
        decision["note"] = "no retraining trigger fired; new data stays pending and is monitored again next run"
    MON_REPORTS.mkdir(parents=True, exist_ok=True)
    write_json(MON_REPORTS / "drift_report.json", drift)
    write_json(MON_REPORTS / "decision.json", decision)
    write_json(ART_METRICS / "monitoring_metrics.json", metrics)
    print(f"decision: retrain={decision['retrain_recommended']} reasons={reasons} alerts={len(alerts)}")


if __name__ == "__main__":
    main()
