"""Config override tests (no OpenCV / ONNX Runtime needed)."""

import pytest

from src.edge.settings import apply_overrides, load_config


def test_overrides_parse_yaml_values_and_leave_original_untouched():
    cfg = load_config()
    out = apply_overrides(cfg, ["runtime.onnx_threads=3", "runtime.onnx_spinning=false",
                                "preprocessing.detector_input_width=240"])
    assert out["runtime"]["onnx_threads"] == 3
    assert out["runtime"]["onnx_spinning"] is False
    assert out["preprocessing"]["detector_input_width"] == 240
    assert load_config() == cfg and "_overrides" not in cfg  # the loaded config is not modified
    assert "runtime.onnx_threads=3" in out["_overrides"]


def test_model_filter_keeps_matching_files_only():
    out = apply_overrides(load_config(), models="v2")
    assert [f["path"] for f in out["model"]["files"]] == ["models/minifasnet_v2_2.7_80x80.onnx"]


def test_bad_override_and_unknown_model_are_rejected():
    with pytest.raises(ValueError):
        apply_overrides(load_config(), ["runtime.onnx_threads"])
    with pytest.raises(ValueError):
        apply_overrides(load_config(), models="does-not-exist")
