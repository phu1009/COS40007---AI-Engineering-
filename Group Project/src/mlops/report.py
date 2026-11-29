"""HTML reports: performance_report.html (evaluate stage) and monitoring_dashboard.html (after
every pipeline run). Self-contained files: charts are embedded PNGs, no internet needed."""

import base64
import html
import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import QUALITY_FEATURES, roc_curve  # noqa: E402

CSS = """
body{font-family:Segoe UI,system-ui,sans-serif;margin:0;background:#f5f6f8;color:#1d2433}
header{background:#1d3557;color:#fff;padding:18px 28px}header h1{margin:0;font-size:22px}
header p{margin:4px 0 0;opacity:.85;font-size:13px}main{padding:20px 28px;max-width:1200px}
h2{font-size:17px;margin:26px 0 10px;border-bottom:2px solid #d9dee7;padding-bottom:4px}
.cards{display:flex;flex-wrap:wrap;gap:12px}.card{background:#fff;border-radius:8px;padding:12px 16px;
min-width:170px;box-shadow:0 1px 3px rgba(0,0,0,.08)}.card .k{font-size:12px;color:#5b6475}
.card .v{font-size:19px;font-weight:600;margin-top:2px}.ok{color:#2a9d55}.warn{color:#d98e04}.bad{color:#c62828}
table{border-collapse:collapse;background:#fff;font-size:13px;margin:6px 0 10px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
th,td{padding:6px 10px;border-bottom:1px solid #e6e9ef;text-align:left}th{background:#eef1f6}
img{max-width:100%;background:#fff;border-radius:8px;box-shadow:0 1px 3px rgba(0,0,0,.08)}
.note{font-size:12px;color:#5b6475}
"""


def fig_to_img(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def pct(v):
    return "–" if v is None else f"{v:.1%}"


def esc(v):
    return html.escape(str(v))


def table(headers, rows):
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def page(title, subtitle, body):
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{esc(title)}</title>"
            f"<style>{CSS}</style></head><body><header><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></header>"
            f"<main>{body}</main></body></html>")


def metrics_rows(groups):
    rows = []
    for name, m in groups.items():
        if not m:
            continue
        apcer = ", ".join(f"{k} {v:.1%}" for k, v in m["APCER"].items()) or "–"
        rows.append([esc(name), m["n"], apcer, pct(m["BPCER"]), pct(m["ACER"]),
                     "–" if m["roc_auc"] is None else f"{m['roc_auc']:.4f}"])
    return rows


def performance_report(out, res, card):
    t = out["test"]
    cards = "".join(f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in [
        ("Model", esc(card["model_id"])), ("Threshold (val, BPCER ≤ 5%)", f"{card['threshold']:.4f}"),
        ("Test APCER (max)", pct(t["APCER_max"])), ("Test BPCER", pct(t["BPCER"])), ("Test ACER", pct(t["ACER"])),
        ("Test ROC-AUC", f"{t['roc_auc']:.4f}"), ("CPU latency p95", f"{out['cpu_latency']['p95_ms']} ms")])
    body = f"<div class='cards'>{cards}</div>"
    cm = t["confusion_matrix"]
    body += "<h2>Frozen test set (unseen subjects)</h2>" + table(
        ["Precision (live)", "Recall (live)", "F1", "Accuracy", "Live→live", "Live→attack", "Attack→live",
         "Attack→attack"],
        [[f"{t['precision']:.3f}", f"{t['recall']:.3f}", f"{t['f1']:.3f}", f"{t['accuracy']:.3f}",
          cm["live_as_live"], cm["live_as_attack"], cm["attack_as_live"], cm["attack_as_attack"]]])
    body += "<h2>Test set by lighting condition</h2>" + table(
        ["Lighting", "Images", "APCER", "BPCER", "ACER", "ROC-AUC"], metrics_rows(t["by_lighting"]))
    if out["audit"]:
        a = out["audit"]
        body += "<h2>Audit set (held-out part of the new-data batches used for training)</h2>" + table(
            ["Batch", "Images", "APCER", "BPCER", "ACER", "ROC-AUC"], metrics_rows(a["by_batch"]))
        body += table(["Lighting", "Images", "APCER", "BPCER", "ACER", "ROC-AUC"], metrics_rows(a["by_lighting"]))

    s, y, meta = res["_test_scores"]
    types = np.array([m["attack_type"] for m in meta])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    fpr, tpr = roc_curve(s, y)
    ax[0].plot(fpr, tpr, lw=2, label=f"AUC {t['roc_auc']:.3f}")
    ax[0].plot([0, 1], [0, 1], "--", color="grey")
    ax[0].scatter([t["APCER_max"]], [1 - t["BPCER"]], color="red", zorder=3, label="operating point")
    ax[0].set(title="ROC – test set", xlabel="APCER (attacks accepted)", ylabel="1 – BPCER")
    ax[0].legend(loc="lower right")
    for k, c in zip(["live", "print", "replay", "replay_oled"], ["tab:green", "tab:orange", "tab:red", "tab:purple"]):
        if (types == k).any():
            ax[1].hist(s[types == k], bins=20, range=(0, 1), alpha=.6, color=c, label=k)
    ax[1].axvline(card["threshold"], color="black", ls="--", label="threshold")
    ax[1].set(title="Live-score distribution – test set", xlabel="live score")
    ax[1].legend()
    mat = np.array([[cm["live_as_live"], cm["live_as_attack"]], [cm["attack_as_live"], cm["attack_as_attack"]]])
    ax[2].imshow(mat, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax[2].text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=15,
                       color="white" if mat[i, j] > mat.max() / 2 else "black")
    ax[2].set_xticks([0, 1], ["pred. live", "pred. attack"])
    ax[2].set_yticks([0, 1], ["live", "attack"])
    ax[2].set_title("Confusion matrix – test set")
    body += "<h2>Charts</h2>" + fig_to_img(fig)
    body += (f"<p class='note'>CPU latency: median {out['cpu_latency']['median_ms']} ms, p95 "
             f"{out['cpu_latency']['p95_ms']} ms per image – {esc(out['cpu_latency']['note'])}.</p>")
    return page("Performance report – Anti-Spoofing PAD model", f"{card['model_id']} · data {card['data_version']} · "
                f"trained {card['trained_at']} · commit {card['git_commit']}", body)


def dashboard(ctx):
    """ctx: model card, decision, drift report, monitoring metrics, history rows, alerts, registry,
    reference/current quality features (dicts of arrays or None)."""
    card, dec, drift, mon = ctx["card"], ctx["decision"], ctx["drift"], ctx["monitoring"]
    last = ctx["history"][-1] if ctx["history"] else {}
    status = last.get("outcome", "–")
    if "rejected" in status:
        cls = "bad"
    elif "promoted" in status:
        cls = "ok"
    else:
        cls = "bad" if last.get("alerts_critical") else ("warn" if last.get("alerts") else "ok")
    cards = [("Champion model", esc(card["model_id"])), ("Last retrain", esc(ctx["last_retrain"])),
             ("Data version", esc(ctx["data_version"])), ("Last run", esc(last.get("time", "–"))),
             ("Trigger", esc(last.get("trigger", "–"))), ("Outcome", f"<span class='{cls}'>{esc(status)}</span>"),
             ("Test ACER", pct(ctx["evaluation"]["test"]["ACER"]))]
    body = "<div class='cards'>" + "".join(
        f"<div class='card'><div class='k'>{k}</div><div class='v'>{v}</div></div>" for k, v in cards) + "</div>"

    # alerts
    body += "<h2>Alerts (latest first)</h2>"
    alerts = ctx["alerts"][-12:][::-1]
    body += table(["Time", "Severity", "Type", "Message"], [
        [esc(a["time"]), f"<span class='{'bad' if a['severity'] == 'critical' else 'warn'}'>{esc(a['severity'])}"
         "</span>", esc(a["type"]), esc(a["message"])] for a in alerts]) if alerts else "<p class='ok'>No alerts.</p>"

    # drift
    body += "<h2>Data drift – latest run</h2>"
    if drift.get("features"):
        body += f"<p class='note'>Reference: {drift['n_reference']} training images · current: {drift['n_current']} " \
                f"new images from {esc(', '.join(drift['current']))} · drift = PSI > {drift['psi_threshold']} and " \
                f"KS p < {drift['ks_alpha']} · live-score PSI {drift.get('score_psi', '–')}</p>"
        body += table(["Feature", "PSI", "KS stat", "KS p-value", "Reference mean", "New mean", "Drift"], [
            [k, f"{v['psi']:.3f}", f"{v['ks_stat']:.3f}", f"{v['ks_p']:.3g}", v["ref_mean"], v["cur_mean"],
             "<b class='bad'>yes</b>" if v["drift"] else "<span class='ok'>no</span>"]
            for k, v in drift["features"].items()])
        if ctx.get("ref_features") is not None and ctx.get("cur_features") is not None:
            fig, ax = plt.subplots(1, len(QUALITY_FEATURES), figsize=(18, 3.2))
            for a, k in zip(ax, QUALITY_FEATURES):
                a.hist(ctx["ref_features"][k], bins=30, alpha=.55, density=True, label="training (reference)")
                a.hist(ctx["cur_features"][k], bins=30, alpha=.55, density=True, label="new data")
                a.set_title(f"{k}  PSI {drift['features'][k]['psi']:.2f}", fontsize=10)
            ax[0].legend(fontsize=8)
            body += fig_to_img(fig)
    else:
        body += "<p class='note'>No new data waiting – nothing to compare in this run.</p>"

    # performance on new data
    perf = mon.get("performance_on_new_data")
    body += "<h2>Current model on the new labelled data (red-team audit)</h2>"
    if perf:
        groups = {"all new data": perf, **{k: v for k, v in perf["by_batch"].items()},
                  **{f"lighting {k}": v for k, v in perf["by_lighting"].items()}}
        body += table(["Group", "Images", "APCER", "BPCER", "ACER", "ROC-AUC"], metrics_rows(groups))
    else:
        body += "<p class='note'>No new labelled data in this run.</p>"
    body += f"<p><b>Decision:</b> {'retrain' if dec.get('retrain_recommended') else 'no retraining'} – " + \
            esc("; ".join(dec.get("reasons") or [dec.get("note", "no trigger fired")])) + "</p>"

    # history
    hist = ctx["history"]
    if hist:
        body += "<h2>Run history</h2>"
        fig, ax = plt.subplots(1, 2, figsize=(15, 3.6))
        xs = list(range(1, len(hist) + 1))
        ax[0].plot(xs, [h.get("psi_max") or 0 for h in hist], marker="o", label="max feature PSI")
        ax[0].axhline(0.2, color="red", ls="--", label="PSI threshold 0.2")
        ax[0].set(title="Data drift per run", xlabel="run")
        ax[0].legend()
        for key, lab in (("new_apcer_max", "APCER (new data)"), ("new_bpcer", "BPCER (new data)"),
                         ("test_acer", "ACER (frozen test)")):
            ax[1].plot(xs, [h.get(key) if h.get(key) is not None else np.nan for h in hist], marker="o", label=lab)
        ax[1].axhline(0.10, color="red", ls="--", label="10 % alert")
        ax[1].set(title="Model performance per run", xlabel="run", ylim=(0, 1.05))
        for a in ax:
            a.set_xticks(xs)
        ax[1].legend(fontsize=8)
        body += fig_to_img(fig)
        body += table(["#", "Time", "Trigger", "Model", "New data", "Max PSI", "APCER new", "BPCER new", "Outcome"], [
            [i, esc(h["time"]), esc(h["trigger"]), esc(h["model_id"]), esc(", ".join(h.get("pending") or []) or "–"),
             "–" if h.get("psi_max") is None else f"{h['psi_max']:.2f}", pct(h.get("new_apcer_max")),
             pct(h.get("new_bpcer")), esc(h["outcome"])] for i, h in enumerate(hist, 1)][::-1])

    # model registry
    reg = ctx["registry"]
    if reg:
        body += "<h2>Model registry (champion – challenger)</h2>" + table(
            ["Model", "Status", "Trained", "Training batches", "Test ACER", "Audit APCER", "Note"], [
                [esc(r["model_id"]), esc(r["status"]), esc(r.get("trained_at", "–")),
                 esc(", ".join(r.get("included_batches") or []) or "base only"), pct(r.get("test_acer")),
                 pct(r.get("audit_apcer_max")), esc(r.get("note", ""))] for r in reg[::-1]])
    return page("Monitoring dashboard – Anti-Spoofing PAD model (Group 3)",
                f"COS40007 Group 3 · generated {ctx['generated_at']}", body)
