"""Evaluation report tests on made-up attempt records (pure Python, runs in CI)."""

import json

import pytest

from src.edge import evaluate as E


def rec(pai="bona_fide", score=0.9, subject="s01", light="indoor", challenge=None, decision="PASS", match=None,
        uid=None):
    label = "bona_fide" if pai == "bona_fide" else "attack"
    return {"kind": "attempt", "uid": uid or f"u{id(object())}", "session": "s", "subject": subject, "pai": pai,
            "label": label, "light": light, "threshold": 0.5, "decision": decision, "score_live": score,
            "challenge_enabled": challenge is not None, "challenge": challenge, "match": match,
            "duration_ms": 1000.0, "model_version": "m", "config_version": 8, "device_id": "pi"}


def test_wilson_interval():
    lo, hi = E.wilson(0, 20)
    assert lo == 0 and hi == pytest.approx(0.161, abs=0.001)
    assert E.wilson(0, 0) == (0.0, 1.0)
    lo, hi = E.wilson(5, 10)
    assert lo < 0.5 < hi


def test_accepted_follows_score_challenge_and_no_decision():
    assert E.accepted(rec(score=0.7), 0.5) is True
    assert E.accepted(rec(score=0.3), 0.5) is False
    assert E.accepted(rec(score=None, decision="RETRY"), 0.5) is None
    assert E.accepted(rec(score=0.9, decision="TECH_FAILURE"), 0.5) is None
    assert E.accepted(rec(score=0.9, challenge={"run": True, "passed": False, "reason": "TIMEOUT"}), 0.5) is False
    assert E.accepted(rec(score=0.9, challenge={"run": True, "passed": True, "reason": None}), 0.5) is True
    assert E.accepted(rec(score=0.9, challenge={"run": True, "passed": False, "reason": "TECH_ERROR"}), 0.5) is None


def test_apcer_per_attack_type_and_bpcer():
    recs = ([rec(score=0.9)] * 9 + [rec(score=0.2)]
            + [rec("print", 0.1)] * 4 + [rec("print", 0.8)]
            + [rec("screen_video", 0.6)] * 2 + [rec("screen_video", 0.1)] * 2
            + [rec("screen_photo", None, decision="RETRY")])
    m = E.metrics(recs, 0.5)
    assert m["bpcer"] == pytest.approx(0.1)
    assert m["types"]["print"]["rate"] == pytest.approx(0.2)
    assert m["types"]["screen_video"]["rate"] == pytest.approx(0.5)
    assert m["apcer_max"] == pytest.approx(0.5) and m["apcer_worst_type"] == "screen_video"
    assert m["types"]["screen_photo"]["decided"] == 0 and m["types"]["screen_photo"]["no_decision"] == 1
    assert list(m["types"])[:3] == ["bona_fide", "print", "screen_photo"]


def test_recommend_takes_the_middle_of_the_best_range():
    recs = [rec(score=0.9)] * 19 + [rec(score=0.4)] + [rec("print", s) for s in (0.1, 0.2, 0.3)]
    r = E.recommend(recs, 0.05)
    assert (r["low"], r["high"]) == (0.31, 0.9)  # BPCER 1/20 = 5 % is allowed up to 0.90; APCER 0 above 0.30
    assert 0.55 <= r["threshold"] <= 0.65 and r["apcer_max"] == 0


def test_recommend_none_when_the_challenge_rejects_too_many_real_faces():
    fail = {"run": True, "passed": False, "reason": "TIMEOUT"}
    ok = {"run": True, "passed": True, "reason": None}
    recs = [rec(score=0.9, challenge=ok)] * 8 + [rec(score=0.9, challenge=fail)] * 2
    assert E.recommend(recs, 0.05) is None


def test_discarded_attempts_are_dropped(tmp_path):
    f = tmp_path / "e.jsonl"
    lines = [rec(uid="a"), rec(uid="b"), {"kind": "discard", "attempt_uid": "a"}]
    f.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    kept, discarded = E.load([f])
    assert [r["uid"] for r in kept] == ["b"] and discarded == 1


def test_face_match_genuine_impostor_and_attacks():
    recs = [rec(subject="s01", match={"threshold": 0.363, "scores": {"s01": 0.7, "s02": 0.1, "s03": 0.35}}),
            rec(subject="s02", match={"threshold": 0.363, "scores": {"s01": 0.05, "s02": 0.3, "s03": 0.0}}),
            rec("print", 0.1, subject="s01", match={"threshold": 0.363, "scores": {"s01": 0.6, "s02": 0.0}})]
    m = E.match_report(recs, 0.363)
    assert (m["genuine"], m["impostor"], m["attack"]) == (2, 4, 1)
    assert m["fnmr"] == pytest.approx(0.5) and m["fmr"] == 0
    assert m["suggested"] == pytest.approx(0.4)  # an impostor at 0.35 came within 0.05 of 0.363
    assert m["attack_match_rate"] == 1.0


def test_report_and_csv(tmp_path):
    ok = {"run": True, "passed": True, "reason": None}
    recs = ([rec(score=0.9)] * 5 + [rec("print", 0.2)] * 3
            + [rec(score=0.9, challenge=ok)] * 3 + [rec("screen_video", 0.9, challenge={**ok, "passed": False,
                                                                                    "reason": "WRONG_ACTION"})])
    text = E.report(recs)
    for part in ("## Passive only", "## Challenge on", "APCER (worst attack type)", "Threshold sweep",
                 "By subject and lighting", "Challenge: 4 run"):
        assert part in text
    E.write_csv(tmp_path / "s.csv", recs)
    rows = (tmp_path / "s.csv").read_text().splitlines()
    assert rows[0].startswith("challenge,threshold,bpcer") and len(rows) == 2 * 100


def test_attempts_are_compared_per_pad_model():
    recs = [{"uid": "a"}, {"uid": "b", "pad_models": ["team_minifasnet_v2_1.5_80x80.onnx"]},
            {"uid": "c", "pad_models": ["minifasnet_v2_2.7_80x80.onnx"]},
            {"uid": "d", "pad_models": ["team_minifasnet_v2_2.7_80x80.onnx"]}]
    assert E.pad_model_of(recs[0]) == "minifasnet_v2_2.7_80x80.onnx"  # older records: V2
    assert [r["uid"] for r in E.only_model(recs, "v2")] == ["a", "c"]
    assert [r["uid"] for r in E.only_model(recs, "team")] == ["d"]
    assert [r["uid"] for r in E.only_model(recs, "team-v0.2")] == ["b"]  # records of the previous team model
    with pytest.raises(SystemExit):
        E.only_model(recs, "nope")
