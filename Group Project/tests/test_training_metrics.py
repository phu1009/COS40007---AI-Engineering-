"""ISO/IEC 30107-3 metrics of the team-model report (numpy only, no torch needed)."""

import numpy as np
import pytest

from src.training import metrics as M


def test_threshold_keeps_bpcer_at_or_below_target():
    live = np.linspace(0, 1, 200)
    t = M.threshold_for_bpcer(live, 0.05)
    assert np.mean(live < t) <= 0.05 and np.mean(live < np.nextafter(t, 1)) > 0.04


def test_apcer_per_species_worst_and_acer():
    s = np.array([0.9] * 100 + [0.1] * 50 + [0.8] * 10 + [0.2] * 40 + [0.9] * 5)
    live = np.array([True] * 100 + [False] * 105)
    sp = np.array(["live"] * 100 + ["photo"] * 60 + ["phone_screen"] * 40 + ["poster"] * 5)
    r = M.evaluate(s, live, sp, 0.5)
    assert r["apcer_per_species"]["photo"]["rate"] == pytest.approx(10 / 60)
    assert r["apcer_per_species"]["phone_screen"]["rate"] == 0
    assert r["apcer_per_species"]["poster"]["rate"] == 1.0  # listed ...
    assert r["apcer_worst"] == pytest.approx(10 / 60)       # ... but too few samples for the worst case
    assert r["bpcer"]["rate"] == 0 and r["acer"] == pytest.approx(5 / 60)
    lo, hi = r["apcer_per_species"]["photo"]["ci95"]
    assert lo < 10 / 60 < hi


def test_auc_and_eer():
    rng = np.random.default_rng(0)
    live = rng.random(2000) < 0.5
    s = np.round(rng.random(2000), 2) + 0.3 * live
    a = M.auc(s, live)
    pairs = (s[live][:, None] > s[~live][None, :]).mean() + 0.5 * (s[live][:, None] == s[~live][None, :]).mean()
    assert a == pytest.approx(pairs)
    e = M.eer(s, live)
    apcer, bpcer = np.mean(s[~live] >= e["threshold"]), np.mean(s[live] < e["threshold"])
    assert abs(apcer - bpcer) < 0.03 and e["eer"] == pytest.approx((apcer + bpcer) / 2)
    assert M.auc(np.array([0.5]), np.array([True])) is None


def test_groups():
    s = np.array([0.9, 0.2, 0.9, 0.9, 0.7, 0.1])
    live = np.array([True, True, True, True, False, False])
    g = np.array([1, 1, 0, 0, 0, 0])
    b = M.by_group(s, live, g, 0.5, "bpcer")
    assert b["1"]["rate"] == 0.5 and b["0"]["rate"] == 0
    assert M.by_group(s, live, g, 0.5, "apcer")["0"]["rate"] == 0.5
