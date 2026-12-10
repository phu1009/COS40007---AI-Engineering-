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


def active_model_files(model_cfg):
    """PAD model entries that are switched on (`enabled` defaults to true)."""
    files = [f for f in model_cfg["files"] if f.get("enabled", True)]
    if not files:
        raise ValueError("no PAD model is enabled in the config")
    return files


def model_version(model_cfg):
    """What the attempt log, the signed result and the pages call the PAD model in use: the package
    (minifasnet-baseline@0.1.0) unless an active file has a version of its own (the team model)."""
    active = active_model_files(model_cfg)
    if not any(f.get("version") for f in active):
        return f'{model_cfg["name"]}@{model_cfg["version"]}'
    return "+".join(f'{f.get("name") or f["path"].split("/")[-1]}@{f.get("version") or model_cfg["version"]}'
                    for f in active)


def apply_overrides(cfg, sets=(), models=None):
    """Return a copy of cfg with `section.key=value` overrides (values parsed as YAML) and, if
    `models` is given, only the PAD models whose path contains that text enabled ('all' = every model)."""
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
        def match(f):  # a model's short name (v2, v1se, team, team-v0.2) or, without one, part of its file name
            return models == f["name"] if f.get("name") else models in f["path"]

        if models != "all" and not any(match(f) for f in cfg["model"]["files"]):
            raise ValueError(f"no model matches '{models}'")
        for f in cfg["model"]["files"]:
            f["enabled"] = models == "all" or match(f)
        chosen = [f for f in cfg["model"]["files"] if f["enabled"]]
        own = not any(item.startswith("decision.threshold=") for item in sets or ())
        if own and len(chosen) == 1 and "threshold" in chosen[0]:  # a model with its own validated threshold
            cfg["decision"]["threshold"] = float(chosen[0]["threshold"])
    cfg["_overrides"] = list(sets or ()) + ([f"models={models}"] if models else [])
    return cfg


def add_override_args(parser):
    parser.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                        help="override a config value for this run, e.g. runtime.onnx_threads=2")
    parser.add_argument("--models", default=None, metavar="TEXT",
                        help="use only this PAD model (v2, v1se, team, team-v0.2) or 'all'")
