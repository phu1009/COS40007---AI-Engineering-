"""Unit tests for the Task 3 MLOps pipeline (no TensorFlow needed, so they run in every CI job)."""

import numpy as np
import pytest

from src.mlops import common as C
from src.mlops.preprocess import subject_fraction, validate
from src.mlops.synth import generate

SPEC = {"name": "t", "kind": "batch", "seed": 7, "subjects": 4, "captures_per_class": 2,
        "lighting": {"normal": 1.0}, "attacks": ["print", "replay"]}


def test_generator_is_deterministic():
    a, rows_a = generate(SPEC, 32)
    b, rows_b = generate(SPEC, 32)
    assert a.dtype == np.uint8 and a.shape == (24, 32, 32, 3)
    assert np.array_equal(a, b) and rows_a == rows_b


def test_psi_is_small_for_same_distribution_and_large_for_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert C.psi(ref, rng.normal(0, 1, 5000)) < 0.05
    assert C.psi(ref, rng.normal(1.5, 1, 5000)) > 0.2


def test_ks_detects_shift_only():
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 2000)
    assert C.ks_test(ref, rng.normal(0, 1, 2000))[1] > 0.01
    assert C.ks_test(ref, rng.normal(1, 1, 2000))[1] < 1e-6


def test_threshold_keeps_bpcer_at_target():
    rng = np.random.default_rng(2)
    scores = np.concatenate([rng.uniform(0.5, 1, 200), rng.uniform(0, 0.6, 400)])
    labels = np.array([1] * 200 + [0] * 400)
    thr = C.choose_threshold(scores, labels, 0.05)
    m = C.pad_metrics(scores, labels, ["live"] * 200 + ["print"] * 400, thr)
    assert m["BPCER"] <= 0.05


def test_pad_metrics_per_attack_type():
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.6])
    labels = np.array([1, 1, 0, 0, 0])
    types = ["live", "live", "print", "replay", "replay"]
    m = C.pad_metrics(scores, labels, types, 0.5)
    assert m["BPCER"] == 0 and m["APCER"]["print"] == 1.0 and m["APCER"]["replay"] == 0.5
    assert m["ACER"] == pytest.approx(0.5)


def test_validation_rejects_bad_batches():
    x, rows = generate(SPEC, 32)
    ok, _ = validate("t", x, rows, 32, 10)
    assert ok
    bad = [dict(r) for r in rows]
    bad[0]["label"] = "0" if bad[0]["label"] == 1 else "1"
    assert not validate("t", x, bad, 32, 10)[0]                       # label/attack mismatch
    assert not validate("t", x, rows, 32, 100)[0]                     # too small
    assert not validate("t", x, rows, 32, 10, frozenset({rows[0]["subject_id"]}))[0]   # subject leakage
    assert not validate("t", x[:, :16], rows, 32, 10)[0]              # wrong image size


def test_subject_split_is_stable():
    assert subject_fraction("S01000") == subject_fraction("S01000")
    assert 0 <= subject_fraction("S01001") < 1


def test_update_params_keeps_comments(tmp_path):
    p = tmp_path / "params.yaml"
    p.write_text("# head\nmodel:\n  version: 1.0.0          # semver\ntrain:\n  include_batches: []     # managed\n")
    C.update_params({"model.version": "1.1.0", "train.include_batches": ["b1", "b2"]}, p)
    text = p.read_text()
    assert "# head" in text and "# semver" in text and "# managed" in text
    params = C.load_params(p)
    assert params["model"]["version"] == "1.1.0" and params["train"]["include_batches"] == ["b1", "b2"]
