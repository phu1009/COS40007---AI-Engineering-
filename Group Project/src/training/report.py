"""Compare the team model with the baselines and write the results (JSON + Markdown + ROC figure).

    python -m src.training.report --work work/team --out docs/training

Thresholds are chosen on VALIDATION (BPCER <= 5 %, Task 1 DD5) and then applied unchanged to the test
data. The pre-trained MiniFASNetV2 keeps its deployed threshold (0.50) in the whole-photo check,
because it has no validation scores on its own 2.7x crop; AUC and EER need no threshold.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.edge.settings import ROOT as PROJECT

from . import metrics as M
from .data import ATTRIBUTES, CONFIG, load_config, load_split

NAMES = {"team": "Team model (MiniFASNetV2 fine-tuned, 1.5x crop)",
         "pretrained": "MiniFASNetV2 pre-trained, same 1.5x crop (no fine-tuning)",
         "lbp_svm": "Colour LBP + RBF SVM (classic baseline)",
         "minifasnet_v2_pretrained": "MiniFASNetV2 pre-trained, its own 2.7x crop (deployed today)"}


def pct(v):
    return "–" if v is None else f"{100 * v:.1f} %"


def ci(r):
    return f"{pct(r['rate'])} ({100 * r['ci95'][0]:.1f}–{100 * r['ci95'][1]:.1f})" if r["n"] else "–"


def crops_section(cfg, work):
    _, yva, dva = load_split(work, "val")
    _, yte, dte = load_split(work, "test")
    target = cfg["eval"]["target_bpcer"]
    out = {}
    for key in ("team", "pretrained", "lbp_svm"):
        f_val, f_test = Path(work) / "scores" / f"{key}_val.npy", Path(work) / "scores" / f"{key}_test.npy"
        if not f_val.is_file():
            continue
        sv, st = np.load(f_val), np.load(f_test)
        tau = M.threshold_for_bpcer(sv[yva == 1], target)
        r = M.summary(st, yte == 1, dte["spoof_type"].to_numpy(), tau)
        r["val"] = M.evaluate(sv, yva == 1, dva["spoof_type"].to_numpy(), tau)
        r["apcer_by_illumination"] = M.by_group(st, yte == 1, dte["illumination"].to_numpy(), tau, "apcer")
        r["apcer_by_environment"] = M.by_group(st, yte == 1, dte["environment"].to_numpy(), tau, "apcer")
        r["bpcer_by_attribute"] = {a: M.by_group(st, yte == 1, dte[a].to_numpy(), tau, "bpcer") for a in ATTRIBUTES}
        out[key] = r
    return out


def full_section(cfg, work):
    f = Path(work) / "scores" / "full_images.csv"
    if not f.is_file():
        return None
    df = pd.read_csv(f)
    faces = df[df["face"]]
    _, yva, _ = load_split(work, "val")
    target = cfg["eval"]["target_bpcer"]
    res = {"photos": len(df), "no_face": int((~df["face"]).sum()),
           "no_face_live": int(((~df["face"]) & (df["live"] == 1)).sum()), "models": {}}
    for key in ("minifasnet_v2_pretrained", "team", "lbp_svm"):
        if key not in faces:
            continue
        s, live, sp = faces[key].to_numpy(), faces["live"].to_numpy() == 1, faces["spoof_type"].to_numpy()
        entry = {"auc": M.auc(s, live), "eer": M.eer(s, live), "at_0.50": M.evaluate(s, live, sp, 0.5)}
        if key != "minifasnet_v2_pretrained":
            sv = np.load(Path(work) / "scores" / f"{key}_val.npy")
            entry["at_val_threshold"] = M.evaluate(s, live, sp, M.threshold_for_bpcer(sv[yva == 1], target))
        res["models"][key] = entry
    return res


def latency(cfg, work, runs=300):
    """ms per 80x80 crop, ONNX Runtime, 1 thread, on the machine running this (not the Pi)."""
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    out = {}
    for key, path in (("minifasnet_v2_pretrained", PROJECT / "models/minifasnet_v2_2.7_80x80.onnx"),
                      ("team", Path(work) / "model" / f"{cfg['name']}.onnx")):
        if not path.is_file():
            continue
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        x = np.random.default_rng(0).uniform(0, 255, (1, 3, 80, 80)).astype(np.float32)
        for _ in range(20):
            sess.run(None, {"input": x})
        t = []
        for _ in range(runs):
            t0 = time.perf_counter()
            sess.run(None, {"input": x})
            t.append((time.perf_counter() - t0) * 1000)
        out[key] = {"median_ms": round(float(np.median(t)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2),
                    "size_mb": round(path.stat().st_size / 1e6, 2)}
    lbp = Path(work) / "model" / "lbp_svm.json"
    if lbp.is_file():
        out["lbp_svm"] = {"median_ms": json.loads(lbp.read_text())["ms_per_crop_runner"], "size_mb": None}
    return out


def roc_figure(cfg, work, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, yte, _ = load_split(work, "test")
    fig, ax = plt.subplots(figsize=(5.2, 4.2), dpi=150)
    for key, style in (("team", "-"), ("pretrained", "--"), ("lbp_svm", ":")):
        f = Path(work) / "scores" / f"{key}_test.npy"
        if not f.is_file():
            continue
        s = np.load(f)
        t = np.unique(s)[::-1]
        pos, neg = np.sort(s[yte == 1]), np.sort(s[yte == 0])
        apcer = (len(neg) - np.searchsorted(neg, t, "left")) / len(neg)
        bpcer = np.searchsorted(pos, t, "left") / len(pos)
        label = {"team": "Team model", "pretrained": "MiniFASNetV2 pre-trained", "lbp_svm": "LBP + SVM"}[key]
        ax.plot(apcer, 1 - bpcer, style, label=label)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_xlabel("APCER (attacks accepted)")
    ax.set_ylabel("1 − BPCER (bona fide accepted)")
    ax.set_title("CelebA-Spoof intra-test, face crops")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)


def markdown(cfg, res):
    c, f, lat, tr, counts = res["crops"], res["full_images"], res["latency"], res["training"], res["data"]
    L = [f"# Team PAD model v{cfg['version']} – results on CelebA-Spoof", "",
         f"Generated by `.github/workflows/team-model.yml` (run {res['run']}) from `configs/team_model.yaml`. "
         "Thresholds are chosen on validation (BPCER ≤ 5 %) and applied unchanged to test. "
         "Rates with 95 % Wilson intervals.", "",
         "## Data", "",
         "| Split | Images | Subjects | Bona fide | Attacks |", "|---|---|---|---|---|"]
    for s in ("train", "val", "test"):
        d = counts[s]
        L.append(f"| {s} | {d['images']:,} | {d['subjects']:,} | {d['live']:,} | {d['spoof']:,} |")
    L += ["", "Validation subjects are taken from the official train split (no person is in two splits); test is the "
          "official intra-test split. Attack types in this copy: photo, poster, A4 print, PC / pad / phone screen "
          "(no masks).", "", "## Face crops (CelebA-Spoof intra-test)", "",
          "| Model | AUC | EER | Threshold | APCER (all) | Worst APCER | BPCER | ACER |", "|---|---|---|---|---|---|---|---|"]
    for k, r in c.items():
        L.append(f"| {NAMES[k]} | {r['auc']:.4f} | {pct(r['eer']['eer'])} | {r['threshold']:.3f} | "
                 f"{ci(r['apcer_all'])} | {pct(r['apcer_worst'])} | {ci(r['bpcer'])} | {pct(r['acer'])} |")
    species = sorted({s for r in c.values() for s in r["apcer_per_species"]})
    L += ["", "APCER per attack type (PAI species):", "", "| Attack type | " + " | ".join(NAMES[k].split(" (")[0]
          for k in c) + " |", "|---" * (len(c) + 1) + "|"]
    for sp in species:
        L.append(f"| {sp} (n={next(iter(c.values()))['apcer_per_species'].get(sp, {'n': 0})['n']:,}) | "
                 + " | ".join(ci(r["apcer_per_species"][sp]) if sp in r["apcer_per_species"] else "–"
                              for r in c.values()) + " |")
    if "team" in c:
        t = c["team"]
        L += ["", "Team model, attacks accepted by lighting and place:", "",
              "| Group | APCER |", "|---|---|"]
        L += [f"| {g} | {ci(v)} |" for g, v in {**t["apcer_by_illumination"], **t["apcer_by_environment"]}.items()]
        L += ["", "Team model, bona fide faces rejected (BPCER) by CelebA attribute – a first bias check "
              "(CelebA has no skin-tone label; *pale skin* is only a coarse proxy):", "",
              "| Attribute | without | with |", "|---|---|---|"]
        for a, g in t["bpcer_by_attribute"].items():
            L.append(f"| {a.replace('_', ' ')} | {ci(g['0']) if '0' in g else '–'} | {ci(g['1']) if '1' in g else '–'} |")
    if f:
        L += ["", "## Whole photos through the Pi's own pipeline", "",
              f"{f['photos']:,} test photos → YuNet (Pi settings) → each model's own crop. No face found in "
              f"{f['no_face']:,} photos ({f['no_face_live']:,} bona fide); they are left out below.", "",
              "| Model | AUC | EER | At threshold | APCER (all) | Worst APCER | BPCER |", "|---|---|---|---|---|---|---|"]
        for k, r in f["models"].items():
            for label, e in (("0.50", r["at_0.50"]), ("validation", r.get("at_val_threshold"))):
                if e is None:
                    continue
                L.append(f"| {NAMES[k].split(' (')[0]} | {r['auc']:.4f} | {pct(r['eer']['eer'])} | {label} "
                         f"({e['threshold']:.3f}) | {ci(e['apcer_all'])} | {pct(e['apcer_worst'])} | {ci(e['bpcer'])} |")
    L += ["", "## Size and speed (GitHub runner CPU, 1 thread – the Pi 3 is measured with `src.edge.bench`)", "",
          "| Model | ms / crop (median) | File |", "|---|---|---|"]
    for k, v in lat.items():
        size = f"{v['size_mb']} MB" if v.get("size_mb") else "–"
        L.append(f"| {NAMES[k].split(' (')[0]} | {v['median_ms']} | {size} |")
    if tr:
        L += ["", "## Training", "",
              f"Fine-tuned from the Minivision pre-trained MiniFASNetV2 ({tr['params']:,} parameters). Best epoch "
              f"{tr['best']['epoch']} (fewest validation attacks accepted at validation BPCER 5 %); ONNX `{tr['onnx']}` ({tr['size_mb']} MB), sha256 "
              f"`{tr['sha256']}`, ONNX Runtime vs PyTorch max difference {tr['parity_max_abs_diff']:.1e}.", "",
              "| Epoch | Loss | Val AUC | Val APCER | Val BPCER | Val ACER | Seconds |", "|---|---|---|---|---|---|---|"]
        for h in tr["history"]:
            L.append(f"| {h['epoch']} | {h.get('loss', 0):.4f} | {h['auc']:.4f} | {pct(h['apcer_all'])} | "
                     f"{pct(h['bpcer'])} | {pct(h['acer'])} | {h.get('seconds', '–')} |")
    L += ["", "![ROC](team_model_roc.png)", ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--work", default="work/team")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--out", default="docs/training")
    ap.add_argument("--run", default="local")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr_file = Path(args.work) / "model" / "training.json"
    res = {"version": cfg["version"], "run": args.run,
           "data": json.loads((Path(args.work) / "data" / "counts.json").read_text()),
           "training": json.loads(tr_file.read_text()) if tr_file.is_file() else None,
           "crops": crops_section(cfg, args.work), "full_images": full_section(cfg, args.work),
           "latency": latency(cfg, args.work)}
    (out / "team_model_metrics.json").write_text(json.dumps(res, indent=2, default=float))
    roc_figure(cfg, args.work, out / "team_model_roc.png")
    (out / "team-model-results.md").write_text(markdown(cfg, res), encoding="utf-8")
    print((out / "team-model-results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
