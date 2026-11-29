"""Retraining orchestration used by the GitHub Actions workflow (and runnable by hand).

    python -m src.mlops.retrain decide --trigger push [--force true]   # after `dvc repro monitor`
    python -m src.mlops.retrain challenger                              # train + champion-challenger gate
    python -m src.mlops.retrain record --trigger push --mode full       # metadata, logs, alerts, dashboard

Champion-challenger (Task 1 §3.2): the pending batches are added to `train.include_batches`, the
model version gets MINOR + 1 and `dvc repro` trains the challenger. It replaces the champion only if
  1. on the validation set (base + new subjects) its APCER at BPCER <= 5 % matches or beats the
     champion's, and
  2. on the red-team audit set (held-out part of the new batches) its APCER is <= the champion's and
     its BPCER stays <= 10 %.
The frozen test set is reported but never used for the decision (Task 1 §3.1). If the gate fails,
every file is restored from the snapshot and the champion stays (rollback).
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from .common import (ART_DATA, ART_META, ART_METRICS, MODEL_CARD, MODEL_FILE, MON_ALERTS, MON_LOGS, MON_REPORTS,
                     ROOT, append_jsonl, choose_threshold, data_version, load_params, log, now_iso, pad_metrics,
                     quality_features, read_json, read_jsonl, update_params, write_json)

RUN_CTX = MON_REPORTS / "run_context.json"
GATE = MON_REPORTS / "gate_report.json"
SNAPSHOT = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "champion_snapshot"
FEATURES_TMP = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "run_features.npz"
SNAP_PATHS = ["params.yaml", "dvc.lock", "artifacts", "monitoring/reports"]


def gh_output(**kv):
    out = os.environ.get("GITHUB_OUTPUT")
    for k, v in kv.items():
        print(f"{k}={v}")
        if out:
            with open(out, "a", encoding="utf-8") as f:
                f.write(f"{k}={v}\n")


def truthy(v):
    return str(v).lower() in ("1", "true", "yes")


# ----------------------------------------------------------------------------- decide
def cmd_decide(args):
    dec = read_json(MON_REPORTS / "decision.json")
    force = truthy(args.force)
    retrain = bool(dec["retrain_recommended"]) or force
    reasons = list(dec["reasons"]) + ([f"manual: {args.reason}"] if force else [])
    ctx = {"time": now_iso(), "trigger": args.trigger, "force": force, "manual_reason": args.reason,
           "retrain": retrain, "reasons": reasons, "decision": dec,
           "drift": read_json(MON_REPORTS / "drift_report.json"),
           "monitoring": read_json(ART_METRICS / "monitoring_metrics.json"),
           "model_before": read_json(MODEL_CARD)["model_id"]}
    write_json(RUN_CTX, ctx)
    # keep the features of this run for the dashboard (the sets change if we retrain)
    from .model import load_set
    x_tr, _, _ = load_set(ART_DATA, "train")
    x_new, _, _ = load_set(ART_DATA, "new")
    if len(x_new):
        ref, cur = quality_features(x_tr), quality_features(x_new)
        np.savez(FEATURES_TMP, **{f"ref_{k}": v for k, v in ref.items()}, **{f"cur_{k}": v for k, v in cur.items()})
    elif FEATURES_TMP.exists():
        FEATURES_TMP.unlink()
    log("monitoring", f"decision ({args.trigger}): retrain={retrain} reasons={reasons or 'none'}")
    gh_output(retrain=str(retrain).lower())


# ----------------------------------------------------------------------------- challenger
def bump_minor(version):
    major, minor, _ = (int(v) for v in version.split("."))
    return f"{major}.{minor + 1}.0"


def snapshot(restore=False):
    for rel in SNAP_PATHS:
        src, dst = (SNAPSHOT / rel, ROOT / rel) if restore else (ROOT / rel, SNAPSHOT / rel)
        if dst.is_dir():
            shutil.rmtree(dst)
        elif dst.exists():
            dst.unlink()
        if src.is_dir():
            shutil.copytree(src, dst)
        elif src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def cmd_challenger(args):
    from .evaluate import evaluate_model
    from .model import load_model, load_set, predict

    p = load_params()
    ctx = read_json(RUN_CTX)
    pending = ctx["decision"]["pending_batches"]
    champion_card = read_json(MODEL_CARD)
    if SNAPSHOT.exists():
        shutil.rmtree(SNAPSHOT)
    snapshot()
    new_version = bump_minor(p["model"]["version"])
    include = list(p["train"]["include_batches"] or []) + [b for b in pending if b not in (p["train"]["include_batches"] or [])]
    update_params({"model.version": new_version, "train.include_batches": include})
    log("training", f"challenger {p['model']['name']}@{new_version}: training on base + {include}")
    subprocess.run(["dvc", "repro"], cwd=ROOT, check=True)

    challenger_card = read_json(MODEL_CARD)
    challenger_eval = read_json(ART_METRICS / "evaluation_metrics.json")
    champion_model = load_model(SNAPSHOT / "artifacts" / "models" / "model.keras")
    challenger_model = load_model(MODEL_FILE)
    g = p["gate"]
    target = float(p["train"]["target_bpcer"])

    # Task 1 §3.2: compare "APCER at BPCER <= 5 %" on the SAME validation set (base + new subjects),
    # i.e. each model at the threshold that gives BPCER <= 5 % on it; then use these operating points
    # on the red-team audit set. The frozen test set is only reported, never used for selection (§3.1).
    x_va, y_va, meta_va = load_set(ART_DATA, "val")
    types_va = [m["attack_type"] for m in meta_va]
    s_ch, s_cp = predict(challenger_model, x_va), predict(champion_model, x_va)
    thr_ch = float(challenger_card["threshold"])
    thr_cp = choose_threshold(s_cp, y_va, target)
    val_ch, val_cp = pad_metrics(s_ch, y_va, types_va, thr_ch), pad_metrics(s_cp, y_va, types_va, thr_cp)
    champion = evaluate_model(champion_model, thr_cp)
    ch_a, cp_a = challenger_eval["audit"], champion["audit"]
    ch_t, cp_t = challenger_eval["test"], champion["test"]
    checks = [
        {"check": f"validation: APCER at BPCER <= {target:.0%} matches or beats champion",
         "challenger": val_ch["APCER_max"], "champion": val_cp["APCER_max"], "limit": val_cp["APCER_max"],
         "pass": val_ch["APCER_max"] <= val_cp["APCER_max"]},
    ]
    if ch_a and cp_a:
        checks += [
            {"check": "red-team audit set: APCER matches or beats champion", "challenger": ch_a["APCER_max"],
             "champion": cp_a["APCER_max"], "limit": cp_a["APCER_max"], "pass": ch_a["APCER_max"] <= cp_a["APCER_max"]},
            {"check": f"red-team audit set: BPCER <= {g['audit_bpcer_max']:.0%}", "challenger": ch_a["BPCER"],
             "champion": cp_a["BPCER"], "limit": g["audit_bpcer_max"], "pass": ch_a["BPCER"] <= g["audit_bpcer_max"]},
        ]
    passed = all(c["pass"] for c in checks)
    report = {"time": now_iso(), "champion": champion_card["model_id"], "challenger": challenger_card["model_id"],
              "new_batches": pending, "checks": checks, "promoted": passed,
              "operating_points": {"challenger_threshold": thr_ch, "champion_threshold_on_new_val": thr_cp},
              "champion_metrics": {"test": {k: cp_t[k] for k in ("APCER", "APCER_max", "BPCER", "ACER")},
                                   "audit": None if not cp_a else {k: cp_a[k] for k in ("APCER", "APCER_max", "BPCER",
                                                                                         "ACER")}},
              "challenger_metrics": {"test": {k: ch_t[k] for k in ("APCER", "APCER_max", "BPCER", "ACER")},
                                     "audit": None if not ch_a else {k: ch_a[k] for k in ("APCER", "APCER_max", "BPCER",
                                                                                           "ACER")}},
              "note": "test-set metrics are reported only (never used for promotion); Pi 3 latency of a promoted "
                      "model is checked on the device after release (src/edge/bench.py)"}
    registry = read_json(ART_META / "registry.json", [])
    if not registry:   # first run: record the champion that was in place before this retraining
        registry = [{"model_id": champion_card["model_id"], "status": "champion",
                     "trained_at": champion_card["trained_at"], "included_batches": champion_card["included_batches"],
                     "test_acer": cp_t["ACER"], "audit_apcer_max": None, "note": "initial model"}]
    if passed:
        for r in registry:
            if r["status"] == "champion":
                r["status"] = "retired"
        registry.append({"model_id": challenger_card["model_id"], "status": "champion",
                         "trained_at": challenger_card["trained_at"], "included_batches": include,
                         "test_acer": ch_t["ACER"], "audit_apcer_max": ch_a["APCER_max"] if ch_a else None,
                         "note": f"promoted over {champion_card['model_id']}"})
        log("training", f"gate PASSED: {challenger_card['model_id']} promoted (champion was {champion_card['model_id']})")
    else:
        snapshot(restore=True)   # rollback: params, dvc.lock, artifacts and reports of the champion
        registry.append({"model_id": challenger_card["model_id"], "status": "rejected",
                         "trained_at": challenger_card["trained_at"], "included_batches": include,
                         "test_acer": ch_t["ACER"], "audit_apcer_max": ch_a["APCER_max"] if ch_a else None,
                         "note": "failed gate: " + "; ".join(c["check"] for c in checks if not c["pass"])})
        log("training", f"gate FAILED: {challenger_card['model_id']} rejected, {champion_card['model_id']} kept")
    write_json(ART_META / "registry.json", registry)
    write_json(GATE, report)
    gh_output(promoted=str(passed).lower())


# ----------------------------------------------------------------------------- record
def cmd_record(args):
    from .report import dashboard

    ctx = read_json(RUN_CTX)
    card = read_json(MODEL_CARD)
    evaluation = read_json(ART_METRICS / "evaluation_metrics.json")
    gate = read_json(GATE) if ctx["retrain"] and GATE.exists() and read_json(GATE)["time"] >= ctx["time"] else None
    registry = read_json(ART_META / "registry.json", [])
    first_run = not registry
    if first_run:   # first run: register the initial champion
        registry = [{"model_id": card["model_id"], "status": "champion", "trained_at": card["trained_at"],
                     "included_batches": card["included_batches"], "test_acer": evaluation["test"]["ACER"],
                     "audit_apcer_max": None, "note": "initial model"}]
        write_json(ART_META / "registry.json", registry)

    dec, drift, mon = ctx["decision"], ctx["drift"], ctx["monitoring"]
    perf = mon.get("performance_on_new_data") or {}
    if gate:
        outcome = (f"retrained → {gate['challenger']} promoted" if gate["promoted"]
                   else f"retrained → {gate['challenger']} rejected, {gate['champion']} kept")
    elif dec["pending_batches"]:
        outcome = "monitored – no retraining needed"
    elif first_run:
        outcome = f"initial model {card['model_id']} trained and registered"
    else:
        outcome = "no new data – model unchanged"
    if args.mode != "full":
        outcome += " (offline: DVC remote not configured)"

    alerts = [dict(a, time=ctx["time"]) for a in dec["alerts"]]
    if gate:
        alerts.append({"time": now_iso(), "severity": "info" if gate["promoted"] else "critical",
                       "type": "retraining", "message": outcome})
    for a in alerts:
        append_jsonl(MON_ALERTS / "alerts.jsonl", a)

    psis = [f["psi"] for f in (drift.get("features") or {}).values()]
    row = {"time": ctx["time"], "trigger": ctx["trigger"], "mode": args.mode, "model_id": card["model_id"],
           "pending": dec["pending_batches"], "psi_max": max(psis) if psis else None,
           "drifted": drift.get("drifted_features", []), "new_apcer_max": perf.get("APCER_max"),
           "new_bpcer": perf.get("BPCER"), "test_acer": evaluation["test"]["ACER"], "retrain": ctx["retrain"],
           "reasons": ctx["reasons"], "outcome": outcome, "alerts": len([a for a in alerts if a["severity"] != "info"]),
           "alerts_critical": len([a for a in alerts if a["severity"] == "critical"]), "run_url": args.run_url}
    append_jsonl(MON_LOGS / "monitoring_history.jsonl", row)

    ART_META.mkdir(parents=True, exist_ok=True)
    (ART_META / "data_version.txt").write_text(data_version() + "\n", encoding="utf-8")
    (ART_META / "model_version.txt").write_text(card["model_id"] + "\n", encoding="utf-8")
    if gate and gate["promoted"] or not (ART_META / "last_retrain.txt").exists():
        (ART_META / "last_retrain.txt").write_text(card["trained_at"] + "\n", encoding="utf-8")
    last_retrain = (ART_META / "last_retrain.txt").read_text(encoding="utf-8").strip()

    feats = np.load(FEATURES_TMP) if FEATURES_TMP.exists() else None
    html = dashboard({
        "card": card, "decision": dec, "drift": drift, "monitoring": mon, "evaluation": evaluation,
        "history": read_jsonl(MON_LOGS / "monitoring_history.jsonl"), "alerts": read_jsonl(MON_ALERTS / "alerts.jsonl"),
        "registry": read_json(ART_META / "registry.json", []), "last_retrain": last_retrain,
        "data_version": data_version(), "generated_at": now_iso(),
        "ref_features": None if feats is None else {k[4:]: feats[k] for k in feats.files if k.startswith("ref_")},
        "cur_features": None if feats is None else {k[4:]: feats[k] for k in feats.files if k.startswith("cur_")},
    })
    (MON_REPORTS / "monitoring_dashboard.html").write_text(html, encoding="utf-8")

    # markdown summary (job summary, notification issue) and commit message
    psi_txt = "–" if row["psi_max"] is None else f"{row['psi_max']:.3f}"
    lines = [f"## Group 3 – Retrain & Monitor ({ctx['trigger']})", "",
             f"**Outcome:** {outcome}", "",
             "| Item | Value |", "|---|---|",
             f"| Champion model | `{card['model_id']}` (threshold {card['threshold']:.4f}) |",
             f"| Data version | `{data_version()}` |",
             f"| New data checked | {', '.join(dec['pending_batches']) or 'none'} |",
             f"| Max feature PSI | {psi_txt} (drift: {', '.join(row['drifted']) or 'none'}) |",
             f"| Current model on new data | APCER {fmt(row['new_apcer_max'])} · BPCER {fmt(row['new_bpcer'])} |",
             f"| Frozen test set | ACER {fmt(row['test_acer'])} |",
             f"| Retraining reasons | {'; '.join(ctx['reasons']) or 'none'} |"]
    if gate:
        lines += ["", "### Champion–challenger gate", "", "| Check | Challenger | Champion | Limit | Result |",
                  "|---|---|---|---|---|"]
        lines += [f"| {c['check']} | {fmt(c['challenger'])} | {fmt(c['champion'])} | {fmt(c['limit'])} | "
                  f"{'✅ pass' if c['pass'] else '❌ fail'} |" for c in gate["checks"]]
    if alerts:
        lines += ["", "### Alerts", ""] + [f"- **{a['severity']}** ({a['type']}): {a['message']}" for a in alerts]
    if args.run_url:
        lines += ["", f"Run: {args.run_url}"]
    (MON_REPORTS / "run_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if gate and gate["promoted"]:
        subject = f"chore(model): promote {gate['challenger']} after retraining on {', '.join(gate['new_batches']) or 'same data'}"
    elif gate:
        subject = f"chore(model): reject challenger {gate['challenger']}, keep {gate['champion']}"
    elif first_run:
        subject = f"chore(model): register initial model {card['model_id']}"
    else:
        subject = f"chore(monitoring): {ctx['trigger']} run – {outcome}"
    body = [f"Trigger: {ctx['trigger']} | mode: {args.mode}", f"Data version: {data_version()}",
            f"Reasons: {'; '.join(ctx['reasons']) or 'none'}", f"Run: {args.run_url or 'local'}", "", "[skip ci]"]
    Path(os.environ.get("RUNNER_TEMP", "/tmp"), "commit_message.txt").write_text(
        subject + "\n\n" + "\n".join(body) + "\n", encoding="utf-8")
    notify = any(a["severity"] in ("warning", "critical") for a in alerts) or bool(gate)
    title = f"[MLOps] {outcome} – {ctx['trigger']} {ctx['time'][:10]}"
    gh_output(notify=str(notify).lower(), issue_title=title.replace("\n", " "))
    print("\n".join(lines))


def fmt(v):
    return "–" if v is None else f"{v:.1%}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decide")
    d.add_argument("--trigger", default="manual")
    d.add_argument("--force", default="false")
    d.add_argument("--reason", default="")
    sub.add_parser("challenger")
    r = sub.add_parser("record")
    r.add_argument("--trigger", default="manual")
    r.add_argument("--mode", default="local")
    r.add_argument("--run-url", default="")
    args = ap.parse_args(argv)
    {"decide": cmd_decide, "challenger": cmd_challenger, "record": cmd_record}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
