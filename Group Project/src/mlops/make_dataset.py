"""Create a dataset (base set or a new-data batch) from a spec file in data/specs/.

    python -m src.mlops.make_dataset data/specs/base.yaml           # -> data/raw/
    python -m src.mlops.make_dataset data/specs/batch_02_lowlight_oled.yaml   # -> data/new/<name>/
    python -m src.mlops.make_dataset --all                          # every spec (CI offline mode)

After creating new data, version it with DVC:  dvc add data/new && dvc push
"""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import yaml

from .common import DATA_NEW, DATA_RAW, DATA_SPECS, load_params, write_manifest
from .synth import generate


def build(spec_path, size):
    spec = yaml.safe_load(Path(spec_path).read_text(encoding="utf-8"))
    images, rows = generate(spec, size)
    out = DATA_RAW if spec.get("kind") == "base" else DATA_NEW / spec["name"]
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "images.npy", images)
    write_manifest(out / "manifest.csv", rows)
    if spec.get("kind") == "base":   # freeze the test set: its hash is checked by every run
        test = np.array([r["split"] == "test" for r in rows])
        digest = hashlib.sha256(images[test].tobytes()).hexdigest()
        (out / "frozen_test.sha256").write_text(digest + "\n", encoding="utf-8")
    counts = {}
    for r in rows:
        counts[r["attack_type"]] = counts.get(r["attack_type"], 0) + 1
    print(f"{spec['name']}: {len(rows)} images -> {out.relative_to(out.parents[2])} {counts}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", nargs="*")
    ap.add_argument("--all", action="store_true", help="build every spec in data/specs/")
    args = ap.parse_args(argv)
    specs = sorted(DATA_SPECS.glob("*.yaml")) if args.all else [Path(s) for s in args.specs]
    if not specs:
        ap.error("give spec files or --all")
    size = int(load_params()["data"]["img_size"])
    for s in specs:
        build(s, size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
