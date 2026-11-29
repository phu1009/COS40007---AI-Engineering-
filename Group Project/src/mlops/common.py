"""Shared helpers for the Task 3 MLOps pipeline: paths, parameters, logging, image-quality
features, PAD metrics (ISO/IEC 30107-3) and drift statistics. No TensorFlow import here, so the
unit tests and the Group Project CI can use this module without installing TensorFlow."""

import csv
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]  # the "Group Project" folder
PARAMS = ROOT / "params.yaml"

DATA_RAW = ROOT / "data" / "raw"
DATA_NEW = ROOT / "data" / "new"
DATA_SPECS = ROOT / "data" / "specs"

ART = ROOT / "artifacts"
ART_DATA = ART / "data"
ART_MODELS = ART / "models"
ART_PRE = ART / "preprocessing"
ART_METRICS = ART / "metrics"
ART_META = ART / "metadata"

MON = ROOT / "monitoring"
MON_REPORTS = MON / "reports"
MON_LOGS = MON / "logs"
MON_ALERTS = MON / "alerts"

MODEL_FILE = ART_MODELS / "model.keras"
MODEL_CARD = ART_MODELS / "model_card.json"

ATTACK_TYPES = ["live", "print", "replay", "replay_oled"]
QUALITY_FEATURES = ["brightness", "contrast", "sharpness", "colour_cast", "saturation"]


# ----------------------------------------------------------------------------- files and logs
def load_params(path=PARAMS):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def update_params(updates, path=PARAMS):
    """Change single values in params.yaml in place ("section.key" -> value), keeping comments."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    for dotted, value in updates.items():
        section, key = dotted.split(".")
        in_section, done = False, False
        for i, line in enumerate(lines):
            if line and not line.startswith((" ", "#")):
                in_section = line.split(":")[0] == section
            elif in_section and line.startswith(f"  {key}:"):
                comment = line[line.index("#"):] if "#" in line else ""
                new = f"  {key}: {yaml.safe_dump(value, default_flow_style=True).strip().removesuffix('...').strip()}"
                lines[i] = (new.ljust(25) + " " + comment).rstrip() if comment else new
                done = True
                break
        if not done:
            raise KeyError(f"{dotted} not found in {path}")
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def now_iso():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def read_json(path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def read_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def log(name, message):
    """Append a time-stamped line to monitoring/logs/<name>.log and print it."""
    MON_LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{now_iso()} | {message}"
    with open(MON_LOGS / f"{name}.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(f"[{name}] {message}")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_manifest(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def dvc_md5(dvc_file):
    """md5 recorded in a .dvc pointer file (the version of that data)."""
    path = Path(dvc_file)
    if not path.is_file():
        return None
    outs = yaml.safe_load(path.read_text(encoding="utf-8")).get("outs", [{}])
    return outs[0].get("md5")


def data_version():
    raw, new = dvc_md5(ROOT / "data" / "raw.dvc"), dvc_md5(ROOT / "data" / "new.dvc")
    return f"raw:{(raw or 'none')[:8]} new:{(new or 'none')[:8]}"


# ----------------------------------------------------------------------------- image quality
def quality_features(images):
    """Per-image quality features on uint8 RGB images (N, H, W, 3). They mirror the checks the
    Raspberry Pi runs before inference (brightness, blur) so the same features can be monitored
    for drift on the edge device as aggregates, without storing any face image."""
    x = images.astype(np.float32)
    gray = x.mean(axis=3)
    lap = (-4 * gray[:, 1:-1, 1:-1] + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1]
           + gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:])
    return {
        "brightness": gray.mean(axis=(1, 2)),
        "contrast": gray.std(axis=(1, 2)),
        "sharpness": lap.var(axis=(1, 2)),
        "colour_cast": (x[..., 2] - x[..., 0]).mean(axis=(1, 2)),
        "saturation": (x.max(axis=3) - x.min(axis=3)).mean(axis=(1, 2)),
    }


# ----------------------------------------------------------------------------- PAD metrics
def choose_threshold(scores, labels, target_bpcer):
    """Highest threshold whose BPCER on the given (validation) data is <= target."""
    live = np.sort(np.asarray(scores)[np.asarray(labels) == 1])
    if len(live) == 0:
        return 0.5
    k = int(np.floor(target_bpcer * len(live)))
    return float(live[min(k, len(live) - 1)])


def pad_metrics(scores, labels, attack_types, thr):
    """ISO/IEC 30107-3 metrics at threshold `thr` (live = positive class)."""
    scores, labels, attack_types = np.asarray(scores), np.asarray(labels), np.asarray(attack_types)
    pred_live = scores >= thr
    live = labels == 1
    out = {"n": int(len(labels)), "n_live": int(live.sum()), "n_attack": int((~live).sum()),
           "threshold": round(float(thr), 4)}
    out["BPCER"] = float(np.mean(~pred_live[live])) if live.any() else None
    apcer = {}
    for a in ATTACK_TYPES[1:]:
        m = attack_types == a
        if m.any():
            apcer[a] = float(np.mean(pred_live[m]))
    out["APCER"] = apcer
    out["APCER_max"] = max(apcer.values()) if apcer else None
    if out["APCER_max"] is not None and out["BPCER"] is not None:
        out["ACER"] = (out["APCER_max"] + out["BPCER"]) / 2
    else:
        out["ACER"] = None
    tp = int(np.sum(pred_live & live))
    fn = int(np.sum(~pred_live & live))
    fp = int(np.sum(pred_live & ~live))
    tn = int(np.sum(~pred_live & ~live))
    out["confusion_matrix"] = {"live_as_live": tp, "live_as_attack": fn,
                               "attack_as_live": fp, "attack_as_attack": tn}
    out["accuracy"] = (tp + tn) / max(len(labels), 1)
    out["precision"] = tp / (tp + fp) if tp + fp else 0.0
    out["recall"] = tp / (tp + fn) if tp + fn else 0.0
    p, r = out["precision"], out["recall"]
    out["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    out["roc_auc"] = roc_auc(scores, labels) if live.any() and (~live).any() else None
    return out


def roc_curve(scores, labels):
    order = np.argsort(-np.asarray(scores), kind="stable")
    lab = np.asarray(labels)[order]
    tpr = np.concatenate([[0], np.cumsum(lab) / max(lab.sum(), 1)])
    fpr = np.concatenate([[0], np.cumsum(1 - lab) / max((1 - lab).sum(), 1)])
    return fpr, tpr


def roc_auc(scores, labels):
    fpr, tpr = roc_curve(scores, labels)
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


# ----------------------------------------------------------------------------- drift statistics
def psi(reference, current, bins=10, eps=1e-4):
    """Population Stability Index with quantile bins taken from the reference sample."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, eps, None), np.clip(cur, eps, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def ks_test(reference, current):
    """Two-sample Kolmogorov-Smirnov statistic and asymptotic p-value (no SciPy needed)."""
    a, b = np.sort(np.asarray(reference, float)), np.sort(np.asarray(current, float))
    values = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, values, side="right") / len(a)
    cdf_b = np.searchsorted(b, values, side="right") / len(b)
    d = float(np.max(np.abs(cdf_a - cdf_b)))
    n = len(a) * len(b) / (len(a) + len(b))
    lam = (math.sqrt(n) + 0.12 + 0.11 / math.sqrt(n)) * d
    p = 2 * sum((-1) ** (k - 1) * math.exp(-2 * k * k * lam * lam) for k in range(1, 101))
    return d, float(min(max(p, 0.0), 1.0))
