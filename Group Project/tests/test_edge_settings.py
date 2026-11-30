"""Config override tests (no OpenCV / ONNX Runtime needed)."""

import pytest

from src.edge.settings import active_model_files, apply_overrides, load_config


def test_overrides_parse_yaml_values_and_leave_original_untouched():
    cfg = load_config()
    out = apply_overrides(cfg, ["runtime.onnx_threads=3", "runtime.onnx_spinning=false",
                                "preprocessing.detector_input_width=240"])
    assert out["runtime"]["onnx_threads"] == 3
    assert out["runtime"]["onnx_spinning"] is False
    assert out["preprocessing"]["detector_input_width"] == 240
    assert load_config() == cfg and "_overrides" not in cfg  # the loaded config is not modified
    assert "runtime.onnx_threads=3" in out["_overrides"]


def test_model_selection_by_enabled_flag():
    names = lambda cfg: [f["path"].split("/")[-1] for f in active_model_files(cfg["model"])]  # noqa: E731
    assert names(load_config()) == ["minifasnet_v2_2.7_80x80.onnx"]  # Pi 3 default: V2 only
    assert len(names(apply_overrides(load_config(), models="all"))) == 2
    assert names(apply_overrides(load_config(), models="v1se")) == ["minifasnet_v1se_4.0_80x80.onnx"]
    for f in load_config()["model"]["files"]:  # disabled models are still downloaded and checked
        assert len(f["sha256"]) == 64


def test_bad_override_and_unknown_model_are_rejected():
    with pytest.raises(ValueError):
        apply_overrides(load_config(), ["runtime.onnx_threads"])
    with pytest.raises(ValueError):
        apply_overrides(load_config(), models="does-not-exist")
