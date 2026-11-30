"""Loading pad_config.yaml and applying command-line overrides (no OpenCV/ONNX needed).

Overrides let the app and the benchmark try a setting without editing the versioned config:

    --set runtime.onnx_threads=2 --set preprocessing.detector_input_width=240 --models v2
"""

import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]  # the "Group Project" folder
DEFAULT_CONFIG = ROOT / "configs" / "pad_config.yaml"


def load_config(path=DEFAULT_CONFIG):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def apply_overrides(cfg, sets=(), models=None):
    """Return a copy of cfg with `section.key=value` overrides (values parsed as YAML) and,
    if `models` is given, only the PAD model files whose path contains that text."""
    cfg = copy.deepcopy(cfg)
    for item in sets or ():
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like section.key=value, got '{item}'")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    if models:
        kept = [f for f in cfg["model"]["files"] if models in f["path"]]
        if not kept:
            raise ValueError(f"no model file matches '{models}'")
        cfg["model"]["files"] = kept
    cfg["_overrides"] = list(sets or ()) + ([f"models={models}"] if models else [])
    return cfg


def add_override_args(parser):
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a config value for this run, e.g. runtime.onnx_threads=2")
    parser.add_argument("--models", default=None, metavar="TEXT",
                        help="use only the PAD models whose file name contains TEXT, e.g. v2")
