"""Summarise saved benchmark runs (logs/bench_*.json) as one table for the report.

    python -m src.edge.bench_report              # last 10 runs
    python -m src.edge.bench_report --last 6 --md logs/bench_table.md
"""

import argparse
import json
from pathlib import Path

from .settings import ROOT

COLS = ["tag", "ONNX thr", "spin", "CV thr", "det px", "models", "detect med/p95", "PAD med/p95",
        "process med/p95", "total med/p95", "FPS", "throttled", "max °C"]


def fmt(lat, key):
    v = (lat or {}).get(key)
    return f"{v['median']:.0f} / {v['p95']:.0f}" if v else "-"


def row(s):
    st = s.get("settings", {})
    lat = s.get("latency_ms", {})
    return [s.get("tag") or s.get("timestamp", ""), st.get("onnx_threads", s.get("onnx_threads", "-")),
            {True: "on", False: "off"}.get(st.get("onnx_spinning"), "-"), st.get("opencv_threads", "-"),
            st.get("detector_input_width", "-"), s.get("models", "-"), fmt(lat, "detect_ms"),
            fmt(lat, "pad_ms"), fmt(lat, "process_ms"), fmt(lat, "total_ms"), s.get("throughput_fps") or "-",
            s.get("throttled_end") or "-", (s.get("cpu_temp_c") or {}).get("max") or "-"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--last", type=int, default=10)
    ap.add_argument("--md", default=None, help="also write the table to this Markdown file")
    args = ap.parse_args(argv)
    files = sorted((ROOT / "logs").glob("bench_*.json"), key=lambda p: p.stat().st_mtime)[-args.last:]
    if not files:
        print("no logs/bench_*.json yet - run python -m src.edge.bench first")
        return 1
    rows = [[str(c) for c in row(json.loads(f.read_text()))] for f in files]
    widths = [max(len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(COLS)]
    for r in [COLS, ["-" * w for w in widths]] + rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    print("times in ms (median / p95); process = detect + quality + PAD; total also waits for the next camera "
          "frame; 'throttled' must be 0x0 for a valid run")
    if args.md:
        lines = ["| " + " | ".join(COLS) + " |", "|" + "---|" * len(COLS)]
        lines += ["| " + " | ".join(r) + " |" for r in rows]
        Path(args.md).write_text("\n".join(lines) + "\n")
        print(f"saved {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
