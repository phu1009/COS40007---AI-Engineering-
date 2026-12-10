"""Evaluation report for the attempts recorded with src/edge/collect.py (ISO/IEC 30107-3 metrics).

    python -m src.edge.evaluate logs/eval/*.jsonl
    python -m src.edge.evaluate logs/eval/*.jsonl --md docs/edge/results/eval-2026-12-10.md --csv logs/eval/sweep.csv
    python -m src.edge.evaluate logs/eval/day1.jsonl --test logs/eval/day2.jsonl   # choose on day 1, report day 2

Metrics (an attempt is classified "bona fide" when the device would let it through: median liveness
score >= threshold and, when the challenge was on, the challenge passed):
  APCER per attack type  attacks of that type classified bona fide / attacks of that type with a decision
  APCER (max)            the worst attack type - the number ISO/IEC 30107-3 asks to report
  BPCER                  real faces classified as attack / real faces with a decision
  no decision            attempts that ended RETRY or TECH_FAILURE (no face, too dark, ...), reported
                         separately and left out of APCER / BPCER
Every rate comes with a 95 % Wilson interval: with 20 attacks and 0 errors the true APCER can still be
up to 16 %, so small test sets are reported as ranges, not as "0 %".

Threshold: among the thresholds that keep BPCER <= the target (default 5 %, the iBeta bar), those with
the lowest APCER are kept and the middle one is suggested - the most room on both sides for faces and
attacks that are not in the data. Choosing and reporting on the same attempts is optimistic, so --test
reports on attempts that were not used to choose.

Face match (recognition.match_threshold): genuine scores (a real face vs the same person's registration)
and impostor scores (vs every other registered person) give FNMR and FMR; attack scores show how many
photos and videos would pass face recognition alone - the reason the liveness check exists.

Only scores are read; the files contain no images or face templates. Pure Python (runs anywhere).
"""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

BONA_FIDE = "bona_fide"
ATTACK_TYPES = {  # PAI species used in docs/edge/evaluation.md
    "print": "Printed photo",
    "screen_photo": "Photo on a phone / tablet screen",
    "screen_video": "Video replayed on a screen",
    "mask": "Paper mask / cut-out",
}
NO_SCORE = ("RETRY", "TECH_FAILURE")


# --- loading -----------------------------------------------------------------------------------
def load(paths):
    """Attempt records of the given .jsonl files, minus those the operator discarded."""
    attempts, discarded = [], set()
    for path in paths:
        for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{i}: not JSON ({e})") from e
            if rec.get("kind") == "discard":
                discarded.add(rec["attempt_uid"])
            elif rec.get("kind") == "attempt":
                attempts.append(rec)
    kept = [r for r in attempts if r["uid"] not in discarded]
    return kept, len(attempts) - len(kept)


def pad_model_of(rec, default="minifasnet_v2_2.7_80x80.onnx"):
    """The PAD model file(s) an attempt used ('+'-joined); records made before collect saved it used V2."""
    return "+".join(rec.get("pad_models") or [default])


def only_model(records, name, config=None):
    """Attempts made with one PAD model, given by its short name in pad_config.yaml (v2, v1se, team, team-v0.2)."""
    from .settings import load_config

    files = {f.get("name"): f["path"].split("/")[-1] for f in (config or load_config())["model"]["files"]}
    if name not in files:
        raise SystemExit(f"unknown model '{name}' (known: {', '.join(k for k in files if k)})")
    return [r for r in records if pad_model_of(r) == files[name]]


# --- statistics --------------------------------------------------------------------------------
def wilson(k, n, z=1.96):
    """95 % Wilson score interval of k errors in n trials, as (low, high); (0, 1) when n = 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def accepted(rec, threshold):
    """True = classified bona fide, False = classified attack, None = no decision."""
    if rec.get("decision") == "TECH_FAILURE" or rec.get("score_live") is None:
        return None
    ok = rec["score_live"] >= threshold
    if rec.get("challenge_enabled"):
        ch = rec.get("challenge") or {}
        if ch.get("reason") == "TECH_ERROR":
            return None
        ok = ok and bool(ch.get("run")) and bool(ch.get("passed"))
    return ok


def error_rate(records, threshold):
    """(errors, decided, no_decision) for one group: an error is an attack accepted or a real face rejected."""
    errors = decided = none = 0
    for r in records:
        a = accepted(r, threshold)
        if a is None:
            none += 1
            continue
        decided += 1
        errors += a if r["label"] != BONA_FIDE else (not a)
    return errors, decided, none


def groups(records):
    """{'bona_fide': [...], 'print': [...], ...} in a stable order (real faces first)."""
    g = defaultdict(list)
    for r in records:
        g[BONA_FIDE if r["label"] == BONA_FIDE else r["pai"]].append(r)
    order = [BONA_FIDE] + [t for t in ATTACK_TYPES if t in g] + sorted(t for t in g if t not in ATTACK_TYPES
                                                                       and t != BONA_FIDE)
    return {k: g[k] for k in order if k in g}


def metrics(records, threshold):
    """BPCER, APCER per attack type and APCER max at one threshold."""
    out = {"threshold": threshold, "types": {}}
    for name, recs in groups(records).items():
        k, n, none = error_rate(recs, threshold)
        out["types"][name] = {"attempts": len(recs), "decided": n, "errors": k, "no_decision": none,
                              "rate": k / n if n else None, "ci": wilson(k, n)}
    attacks = {k: v for k, v in out["types"].items() if k != BONA_FIDE and v["decided"]}
    out["bpcer"] = (out["types"].get(BONA_FIDE) or {}).get("rate")
    out["apcer_max"] = max((v["rate"] for v in attacks.values()), default=None)
    out["apcer_worst_type"] = max(attacks, key=lambda k: attacks[k]["rate"], default=None)
    return out


def sweep(records, thresholds=None):
    thresholds = thresholds or [round(0.05 * i, 2) for i in range(1, 20)]
    return [metrics(records, t) for t in thresholds]


def recommend(records, target_bpcer=0.05, grid=None):
    """Threshold with BPCER <= target and the lowest APCER (worst attack type). When a range of thresholds
    does equally well, its middle is taken: the most room for real faces and attacks not in the data.
    Returns {"threshold", "low", "high", "apcer_max", "bpcer"} or None (no threshold meets the target)."""
    grid = grid or [round(0.01 * i, 2) for i in range(1, 100)]
    feasible = [(t, m) for t, m in ((t, metrics(records, t)) for t in grid)
                if m["bpcer"] is not None and m["bpcer"] <= target_bpcer + 1e-9]
    if not feasible:
        return None
    best = min(m["apcer_max"] or 0.0 for _, m in feasible)
    chosen = [(t, m) for t, m in feasible if (m["apcer_max"] or 0.0) <= best + 1e-9]
    t, m = chosen[len(chosen) // 2]
    return {"threshold": t, "low": chosen[0][0], "high": chosen[-1][0], "apcer_max": m["apcer_max"],
            "bpcer": m["bpcer"]}


# --- face match --------------------------------------------------------------------------------
def match_scores(records):
    """genuine / impostor scores of real faces and attack-vs-target scores, from the 'match' field."""
    genuine, impostor, attack = [], [], []
    for r in records:
        scores = (r.get("match") or {}).get("scores") or {}
        if not scores:
            continue
        for uid, s in scores.items():
            if r["label"] == BONA_FIDE:
                (genuine if uid == r["subject"] else impostor).append(s)
            elif uid == r["subject"]:
                attack.append(s)
    return genuine, impostor, attack


def match_report(records, threshold):
    genuine, impostor, attack = match_scores(records)
    if not genuine and not impostor:
        return None
    fnm = sum(1 for s in genuine if s < threshold)
    fm = sum(1 for s in impostor if s >= threshold)
    suggest = threshold if not impostor else max(threshold, math.ceil((max(impostor) + 0.05) * 1000) / 1000)
    return {"threshold": threshold, "genuine": len(genuine), "impostor": len(impostor), "attack": len(attack),
            "genuine_min": min(genuine, default=None), "genuine_median": statistics.median(genuine) if genuine else None,
            "impostor_max": max(impostor, default=None),
            "impostor_median": statistics.median(impostor) if impostor else None,
            "fnmr": (fnm / len(genuine)) if genuine else None, "fnmr_ci": wilson(fnm, len(genuine)),
            "fmr": (fm / len(impostor)) if impostor else None, "fmr_ci": wilson(fm, len(impostor)),
            "suggested": suggest,
            "fnmr_at_suggested": (sum(1 for s in genuine if s < suggest) / len(genuine)) if genuine else None,
            "attack_match_rate": (sum(1 for s in attack if s >= threshold) / len(attack)) if attack else None,
            "attack_median": statistics.median(attack) if attack else None}


# --- report ------------------------------------------------------------------------------------
def pct(v):
    return "–" if v is None else f"{100 * v:.1f} %"


def ci(c):
    return f"{100 * c[0]:.1f}–{100 * c[1]:.1f} %"


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    return out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def type_name(k):
    return "Real face (bona fide)" if k == BONA_FIDE else ATTACK_TYPES.get(k, k)


def metrics_table(m):
    rows = []
    for k, v in m["types"].items():
        rows.append([type_name(k), "BPCER" if k == BONA_FIDE else "APCER", v["attempts"], v["decided"],
                     v["errors"], pct(v["rate"]), ci(v["ci"]) if v["decided"] else "–", v["no_decision"]])
    return table(["Presentation", "Metric", "Attempts", "With decision", "Errors", "Rate", "95 % CI",
                  "No decision"], rows)


def breakdown(records, key, threshold):
    rows = []
    for value in sorted({str(r.get(key) or "–") for r in records}):
        recs = [r for r in records if str(r.get(key) or "–") == value]
        bona = [r for r in recs if r["label"] == BONA_FIDE]
        k, n, none = error_rate(bona, threshold)
        att = [r for r in recs if r["label"] != BONA_FIDE]
        ka, na, _ = error_rate(att, threshold)
        rows.append([value, len(bona), f"{pct(k / n if n else None)} ({k}/{n})", none,
                     f"{pct(ka / na if na else None)} ({ka}/{na})" if att else "–"])
    return table([key.capitalize(), "Real attempts", "BPCER", "No decision", "Attacks accepted"], rows)


def mode_name(on):
    return "challenge on" if on else "passive only (challenge off)"


def report(records, discarded=0, target=0.05, test=None):
    """Markdown report; `test` = separate attempts to report on after choosing the threshold."""
    lines = ["# Liveness evaluation report", ""]
    versions = Counter((pad_model_of(r), r.get("config_version"), r.get("device_id")) for r in records)
    subjects = sorted({r["subject"] for r in records})
    lines += [f"Attempts: **{len(records)}** from {len(subjects)} subject(s) ({', '.join(subjects)}), "
              f"{discarded} discarded by the operator. Sessions: {len({r['session'] for r in records})}.", ""]
    for (model, config, device), n in versions.items():
        lines.append(f"- {n} attempts: PAD model `{model}`, config v{config}, device `{device}`")
    if len(versions) > 1:
        lines.append("- **Mixed model / config / device versions** - compare like with like (`--model v2` / `--model team`).")
    lines.append("")
    count = Counter((r["label"] if r["label"] == BONA_FIDE else r["pai"], bool(r.get("challenge_enabled")))
                    for r in records)
    lines += table(["Presentation", "Passive only", "Challenge on"],
                   [[type_name(k), count[(k, False)], count[(k, True)]]
                    for k in groups(records)])
    lines.append("")

    for on in (False, True):
        recs = [r for r in records if bool(r.get("challenge_enabled")) == on]
        if not recs:
            continue
        device_t = Counter(r["threshold"] for r in recs).most_common(1)[0][0]
        lines += [f"## {mode_name(on).capitalize()}", ""]
        m = metrics(recs, device_t)
        lines += [f"### At the device threshold {device_t:.2f}", ""] + metrics_table(m) + [""]
        lines.append(f"APCER (worst attack type): **{pct(m['apcer_max'])}**"
                     + (f" ({type_name(m['apcer_worst_type'])})" if m["apcer_worst_type"] else "")
                     + f", BPCER: **{pct(m['bpcer'])}**.")
        lines.append("")
        rec = recommend(recs, target)
        lines += [f"### Threshold for BPCER <= {pct(target)}", ""]
        if rec is None:
            lines += [f"No threshold keeps BPCER <= {pct(target)} on these attempts (too few real attempts "
                      "with a decision, or the challenge alone rejects too many). Check the lighting and the "
                      "no-decision reasons before changing the threshold.", ""]
        else:
            rec_t = rec["threshold"]
            lines += [f"Thresholds from {rec['low']:.2f} to {rec['high']:.2f} keep BPCER <= {pct(target)} with the "
                      f"lowest APCER max ({pct(rec['apcer_max'])}). Suggested: **{rec_t:.2f}**, the middle "
                      f"(BPCER {pct(rec['bpcer'])}). To use it, set `decision.threshold: {rec_t:.2f}` in "
                      "configs/pad_config.yaml and raise `config_version`.", ""]
            if rec["apcer_max"]:
                worst = metrics(recs, rec_t)["apcer_worst_type"]
                lines += [f"{type_name(worst)} attacks still pass at every such threshold: their liveness scores "
                          "overlap with real faces, so the threshold alone cannot stop them. Report this as a "
                          "limit of the model in this setting.", ""]
            if test:
                tr = [r for r in test if bool(r.get("challenge_enabled")) == on]
                if tr:
                    lines += [f"**On the separate test attempts ({len(tr)}), at {rec_t:.2f}:**", ""]
                    lines += metrics_table(metrics(tr, rec_t)) + [""]
            else:
                lines += ["Chosen and reported on the same attempts: confirm on a new session with "
                          "`--test`.", ""]
        lines += ["### Threshold sweep", ""]
        head = ["Threshold", "BPCER"] + [f"APCER {k}" for k in groups(recs) if k != BONA_FIDE] + ["APCER max"]
        rows = []
        for s in sweep(recs):
            rows.append([f"{s['threshold']:.2f}", pct(s["bpcer"])]
                        + [pct(v["rate"]) for k, v in s["types"].items() if k != BONA_FIDE] + [pct(s["apcer_max"])])
        lines += table(head, rows) + [""]
        lines += [f"### By subject and lighting (at {device_t:.2f})", ""]
        lines += breakdown(recs, "subject", device_t) + [""] + breakdown(recs, "light", device_t) + [""]
        nd = Counter(r["decision"] + (f" ({r['passive_reason']})" if r.get("passive_reason") else "")
                     for r in recs if accepted(r, device_t) is None)
        if nd:
            lines += ["No-decision reasons: " + ", ".join(f"{k}: {v}" for k, v in nd.most_common()) + ".", ""]
        dur = [r["duration_ms"] for r in recs if r.get("duration_ms")]
        if dur:
            lines += [f"Attempt duration: median {statistics.median(dur) / 1000:.2f} s, "
                      f"max {max(dur) / 1000:.2f} s.", ""]
        if on:
            ch = [r["challenge"] for r in recs if (r.get("challenge") or {}).get("run")]
            fails = Counter(c["reason"] for c in ch if not c["passed"])
            bona_ch = [r["challenge"] for r in recs if r["label"] == BONA_FIDE and (r.get("challenge") or {}).get("run")]
            lines += [f"Challenge: {len(ch)} run, real faces passed {sum(c['passed'] for c in bona_ch)}/{len(bona_ch)}"
                      + (", failures: " + ", ".join(f"{k} {v}" for k, v in fails.most_common()) if fails else "")
                      + ".", ""]

    t_match = Counter((r.get("match") or {}).get("threshold") for r in records if r.get("match"))
    if t_match:
        mr = match_report(records, t_match.most_common(1)[0][0])
        if mr:
            lines += ["## Face match (SFace)", ""]
            lines += table(["", "Comparisons", "Median", "Worst", f"Error at {mr['threshold']:.3f}", "95 % CI"], [
                ["Genuine (same person)", mr["genuine"], f"{mr['genuine_median']:.3f}" if mr["genuine"] else "–",
                 f"{mr['genuine_min']:.3f} (min)" if mr["genuine"] else "–", f"FNMR {pct(mr['fnmr'])}",
                 ci(mr["fnmr_ci"]) if mr["genuine"] else "–"],
                ["Impostor (other person)", mr["impostor"], f"{mr['impostor_median']:.3f}" if mr["impostor"] else "–",
                 f"{mr['impostor_max']:.3f} (max)" if mr["impostor"] else "–", f"FMR {pct(mr['fmr'])}",
                 ci(mr["fmr_ci"]) if mr["impostor"] else "–"]]) + [""]
            if mr["impostor"]:
                lines.append(f"Suggested match threshold: **{mr['suggested']:.3f}** (the SFace value unless an "
                             f"impostor came within 0.05 of it); FNMR there {pct(mr['fnmr_at_suggested'])}. "
                             f"{mr['impostor']} impostor comparisons can only show FMR below "
                             f"{pct(wilson(0, mr['impostor'])[1])} - not the 0.1 % target.")
            if mr["attack"]:
                lines.append(f"Attack presentations vs their target: median match {mr['attack_median']:.3f}; "
                             f"**{pct(mr['attack_match_rate'])}** would pass face recognition alone - the liveness "
                             "check is what stops them.")
            lines.append("")
    return "\n".join(lines)


def write_csv(path, records):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        for on in (False, True):
            recs = [r for r in records if bool(r.get("challenge_enabled")) == on]
            if not recs:
                continue
            types = list(groups(recs))
            w.writerow(["challenge", "threshold"] + [f"{'bpcer' if k == BONA_FIDE else 'apcer_' + k}" for k in types])
            for s in sweep(recs, [round(0.01 * i, 2) for i in range(1, 100)]):
                w.writerow([int(on), s["threshold"]] + [s["types"][k]["rate"] for k in types])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="logs/eval/*.jsonl from src.edge.collect")
    ap.add_argument("--test", nargs="*", default=None, help="separate attempts to report on at the chosen threshold")
    ap.add_argument("--target-bpcer", type=float, default=0.05)
    ap.add_argument("--model", default=None, help="only attempts made with this PAD model (v2, v1se, team, team-v0.2)")
    ap.add_argument("--md", default=None, help="also write the report to this Markdown file")
    ap.add_argument("--csv", default=None, help="write the threshold sweep (0.01 steps) for plotting")
    args = ap.parse_args(argv)
    records, discarded = load(args.files)
    if args.model:
        records = only_model(records, args.model)
    if not records:
        print("no attempts in these files - record some with python -m src.edge.collect")
        return 1
    test = load(args.test)[0] if args.test else None
    if test is not None and args.model:
        test = only_model(test, args.model)
    text = report(records, discarded, args.target_bpcer, test)
    print(text)
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(text + "\n", encoding="utf-8")
        print(f"saved {args.md}", file=sys.stderr)
    if args.csv:
        write_csv(args.csv, records)
        print(f"saved {args.csv}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
