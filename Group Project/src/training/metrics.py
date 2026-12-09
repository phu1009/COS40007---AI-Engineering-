"""ISO/IEC 30107-3 style metrics for per-image scores (numpy only, so CI can test it without torch).

score = p_live in [0, 1]; a sample is accepted as bona fide when score >= threshold.
APCER is reported per PAI species (spoof type) and for the worst species; BPCER over bona fide samples;
ACER = (worst APCER + BPCER) / 2, as in the CelebA-Spoof paper. Every rate has a 95 % Wilson interval.
"""

import numpy as np

from src.edge.evaluate import wilson

MIN_SPECIES = 30  # species with fewer attack samples are listed but not used for the worst-case APCER


def threshold_for_bpcer(live_scores, target):
    """Highest threshold whose BPCER on these bona fide scores is <= target (Task 1 DD5, chosen on validation)."""
    s = np.sort(np.asarray(live_scores, float))
    if not len(s):
        raise ValueError("no bona fide scores")
    k = int(np.floor(target * len(s)))  # at most k of n bona fide samples may fall below the threshold
    return float(s[k]) if k < len(s) else float(s[-1])


def rate(errors, n):
    lo, hi = wilson(int(errors), int(n))
    return {"rate": (errors / n) if n else None, "errors": int(errors), "n": int(n), "ci95": [lo, hi]}


def auc(scores, live):
    """Probability that a random bona fide sample scores above a random attack (ties count half)."""
    scores, live = np.asarray(scores, float), np.asarray(live, bool)
    n_pos, n_neg = int(live.sum()), int((~live).sum())
    if not n_pos or not n_neg:
        return None
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    avg_rank = np.cumsum(counts) - (counts - 1) / 2  # average 1-based rank of each distinct value
    r = avg_rank[inv]
    return float((r[live].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def eer(scores, live):
    """Equal error rate (APCER over all attacks = BPCER) and its threshold."""
    scores, live = np.asarray(scores, float), np.asarray(live, bool)
    pos, neg = np.sort(scores[live]), np.sort(scores[~live])
    if not len(pos) or not len(neg):
        return {"eer": None, "threshold": None}
    t = np.unique(scores)
    apcer = (len(neg) - np.searchsorted(neg, t, "left")) / len(neg)
    bpcer = np.searchsorted(pos, t, "left") / len(pos)
    k = int(np.argmin(np.abs(apcer - bpcer)))
    return {"eer": float((apcer[k] + bpcer[k]) / 2), "threshold": float(t[k])}


def evaluate(scores, live, species, threshold):
    """Metrics at one threshold. species: spoof type per sample ('live' for bona fide)."""
    scores, live, species = np.asarray(scores, float), np.asarray(live, bool), np.asarray(species)
    acc = scores >= threshold
    per = {}
    for sp in sorted(set(species[~live])):
        m = (~live) & (species == sp)
        per[sp] = rate(acc[m].sum(), m.sum())
    big = [v["rate"] for v in per.values() if v["n"] >= MIN_SPECIES]
    worst = max(big) if big else None
    bpcer = rate((~acc[live]).sum(), live.sum())
    return {"threshold": float(threshold), "apcer_all": rate(acc[~live].sum(), (~live).sum()), "apcer_per_species": per,
            "apcer_worst": worst, "bpcer": bpcer,
            "acer": (worst + bpcer["rate"]) / 2 if worst is not None and bpcer["rate"] is not None else None}


def by_group(scores, live, groups, threshold, kind):
    """kind='bpcer': error rate of bona fide samples per group; kind='apcer': of attacks per group."""
    scores, live, groups = np.asarray(scores, float), np.asarray(live, bool), np.asarray(groups)
    acc = scores >= threshold
    sel = live if kind == "bpcer" else ~live
    out = {}
    for g in sorted(set(groups[sel])):
        m = sel & (groups == g)
        out[str(g)] = rate((~acc[m]).sum() if kind == "bpcer" else acc[m].sum(), m.sum())
    return out


def summary(scores, live, species, threshold):
    out = evaluate(scores, live, species, threshold)
    out["auc"] = auc(scores, live)
    out["eer"] = eer(scores, live)
    return out
