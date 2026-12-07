"""Active challenge tests with landmarks of a simple 3-D face model (no camera or model needed)."""

import math
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.edge import challenge as C
from src.edge import decision as D

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "pad_config.yaml").read_text())

# Head-centred 3-D points in half eye distances, camera view: x = image right, y = down, z = away from
# the camera. YuNet order: the person's right eye (image left), left eye, nose tip, mouth corners.
FACE = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.9, -0.8], [-0.8, 1.8, -0.3], [0.8, 1.8, -0.3]])


def landmarks(turn_deg=0.0, smile=0.0, flat=False, shift=(0.0, 0.0), scale=40.0):
    """Project the face turned `turn_deg` towards the person's LEFT (image right); `smile` widens the
    mouth; `flat` = a printed photo of the frontal face, turned the same way."""
    p = FACE.copy()
    p[3:, 0] *= 1 + smile
    if flat:
        p[:, 2] = 0.0
    t = math.radians(turn_deg)
    x = p[:, 0] * math.cos(t) - p[:, 2] * math.sin(t)
    return np.stack([x * scale + 320 + shift[0], p[:, 1] * scale + 200 + shift[1]], 1)


def frame(turn=0.0, smile=0.0, faces=1, flat=False, shift=(0.0, 0.0)):
    return C.PoseFrame(faces, (260 + shift[0], 160 + shift[1], 120, 150), landmarks(turn, smile, flat, shift))


class Clock:
    def __init__(self, step=0.1):
        self.t, self.step = 0.0, step

    def __call__(self):
        return self.t


def run(actions, frames, clock=None, cfg=CFG):
    clock = clock or Clock()
    ch = C.Challenge(cfg, clock=clock, actions=actions)
    for f in frames:
        ch.add(f)
        clock.t += clock.step
        if ch.done():
            break
    return ch


def straight(n=4):
    return [frame() for _ in range(n)]


def test_turning_left_moves_the_nose_to_positive_yaw():
    yaw, mouth = C.measures(landmarks(35))
    assert yaw > 0.25 and C.measures(landmarks(-35))[0] < -0.25
    assert abs(C.measures(landmarks(0))[0]) < 1e-9 and mouth == pytest.approx(0.8)


def test_turn_left_then_smile_passes():
    seq = straight() + [frame(turn=a) for a in (15, 30, 40, 40, 40)] + straight(5) + [frame(smile=0.3)] * 4
    ch = run([C.TURN_LEFT, C.SMILE], seq)
    assert ch.done() and ch.passed, ch.result()
    r = ch.result()
    assert [s["action"] for s in r["steps"]] == [C.TURN_LEFT, C.SMILE] and all(s["ok"] for s in r["steps"])
    assert r["neutral"]["yaw"] == pytest.approx(0, abs=1e-6)


def test_turning_the_wrong_way_fails():
    ch = run([C.TURN_LEFT], straight() + [frame(turn=-40)] * 5)
    assert ch.done() and not ch.passed and ch.reason == C.WRONG_ACTION
    assert "turn to your left" in ch.detail()


def test_turning_when_asked_to_smile_fails():
    ch = run([C.SMILE], straight() + [frame(turn=40)] * 5)
    assert ch.reason == C.WRONG_ACTION


def test_a_still_face_times_out():
    clock = Clock()
    ch = run([C.TURN_RIGHT], straight(80), clock)
    assert ch.reason == C.TIMEOUT
    assert 4.0 <= clock.t <= 4.6  # neutral frames + action_timeout_s
    assert ch.detail() == "No turn to your right seen within 4 s."


def test_a_flat_photo_turned_like_a_head_keeps_its_yaw():
    """Turning a printed photo only squeezes it sideways: nose offset and eye distance shrink together."""
    assert abs(C.measures(landmarks(40, flat=True))[0]) < 1e-9
    ch = run([C.TURN_LEFT], straight() + [frame(turn=a, flat=True) for a in range(0, 60, 2)] * 3)
    assert not ch.passed and ch.reason == C.TIMEOUT


def test_a_second_face_fails():
    assert run([C.SMILE], straight() + [frame(faces=2)]).reason == C.MULTIPLE_FACES


def test_a_face_that_jumps_fails():
    ch = run([C.TURN_LEFT], straight() + [frame(shift=(200, 0))])
    assert ch.reason == C.FACE_CHANGED


def test_single_noisy_frames_do_not_count():
    seq = straight() + [frame(turn=40), frame(), frame(), frame(turn=40), frame(), frame()] * 10
    assert run([C.TURN_LEFT], seq).reason == C.TIMEOUT


def test_must_look_straight_again_between_requests():
    """Still turned left when the smile is asked: nothing counts until the head is back."""
    seq = straight() + [frame(turn=40)] * 4 + [frame(turn=40, smile=0.3)] * 40
    ch = run([C.TURN_LEFT, C.SMILE], seq)
    assert ch.reason == C.NO_NEUTRAL and ch.steps_done[0]["ok"]


def test_mirrored_camera_swaps_left_and_right():
    cfg = {**CFG, "challenge": {**CFG["challenge"], "mirrored_camera": True}}
    assert run([C.TURN_RIGHT], straight() + [frame(turn=40)] * 4, cfg=cfg).passed


def test_actions_are_random_and_distinct():
    cfg = {**CFG, "challenge": {**CFG["challenge"], "steps": 2, "actions": list(C.ACTIONS)}}
    seen = {tuple(C.Challenge(cfg, rng=random.Random(i)).actions) for i in range(60)}
    assert len(seen) == 6 and all(len(set(a)) == 2 for a in seen)
    turns = {tuple(C.Challenge(CFG, rng=random.Random(i)).actions) for i in range(20)}
    assert turns == {(C.TURN_LEFT, C.TURN_RIGHT), (C.TURN_RIGHT, C.TURN_LEFT)}
    assert len(C.Challenge(CFG).actions) == CFG["challenge"]["steps"]


def test_settings_reject_unknown_actions():
    with pytest.raises(ValueError):
        C.settings({"challenge": {"actions": ["blink"]}})


def passive(decision=D.PASS):
    return {"decision": decision, "predicted_class": D.PREDICTED_CLASS.get(decision), "reason": None,
            "error_code": None, "hint": "", "duration_ms": 1200.0}


def test_apply_keeps_pass_only_when_the_challenge_passed():
    ok = run([C.TURN_LEFT], straight() + [frame(turn=40)] * 4)
    res = ok.apply(passive())
    assert res["decision"] == D.PASS and res["challenge"]["passed"] and res["duration_ms"] > 1200

    bad = run([C.TURN_LEFT], straight() + [frame(turn=-40)] * 4).apply(passive())
    assert bad["decision"] == D.SPOOF_SUSPECTED and bad["reason"] == C.CHALLENGE_FAILED
    assert bad["predicted_class"] == "attack" and bad["hint"] == C.HINT

    ch = C.Challenge(CFG, actions=[C.SMILE])
    ch.fail("camera: unplugged")
    tech = ch.apply(passive())
    assert tech["decision"] == D.TECH_FAILURE and tech["error_code"] == "CHALLENGE_ERROR"


def test_status_tells_what_to_do():
    clock = Clock()
    ch = C.Challenge(CFG, clock=clock, actions=[C.SMILE, C.TURN_LEFT])
    assert ch.status()["phase"] == C.NEUTRAL and ch.status()["title"] == "Look straight"
    for f in straight():
        ch.add(f)
    st = ch.status()
    assert st["phase"] == "action" and st["title"] == "Smile" and st["step"] == 1 and st["steps"] == 2
    assert C.not_run("passive check: SPOOF_SUSPECTED")["run"] is False


def test_a_smile_with_the_head_turned_does_not_count():
    """Turning alone changes the mouth / eye ratio, so a smile only counts with the head straight."""
    ch = run([C.SMILE], straight() + [frame(turn=20, smile=0.3)] * 60)
    assert ch.reason == C.TIMEOUT


def phase(key, turn=0.0, smile=0.0, n=30, jitter=0.01):
    vals = []
    for i in range(n):
        y, m = C.measures(landmarks(turn, smile))
        vals.append((y + jitter * ((i % 3) - 1), m * (1 + jitter * ((i % 2) - 0.5))))
    return key, vals, 0


SMILE_CFG = {**CFG, "challenge": {**CFG["challenge"], "actions": list(C.ACTIONS)}}


def check(left=40, right=-40, smile=0.2, offset=0.0, cfg=SMILE_CFG):
    return C.calibrate(cfg, [phase("straight", offset), phase("turn_left", offset + left), phase("straight", offset),
                             phase("turn_right", offset + right), phase("straight", offset),
                             phase("smile", offset, smile)])


def test_calibration_ok_for_clear_movements():
    out = check()
    assert out["ok"], out["lines"]
    assert out["peaks"][C.TURN_LEFT][0] > 0.25 and out["peaks"][C.TURN_RIGHT][1] < -0.25


def test_calibration_finds_swapped_left_and_right():
    out = check(left=-40, right=40)
    assert "mirrored" in out["issues"] and out["suggest"]["challenge.mirrored_camera"] is True


def test_calibration_suggests_lower_thresholds_for_small_movements():
    out = check(left=25, right=-25, smile=0.06)
    assert "turn_small" in out["issues"] and 0.12 <= out["suggest"]["challenge.turn_yaw"] < 0.25
    assert "smile_small" in out["issues"] and 0.03 <= out["suggest"]["challenge.smile_gain"] < 0.08


def test_calibration_warns_when_the_camera_is_not_in_front():
    out = check(offset=40)
    assert "not_facing" in out["issues"]


def test_calibration_without_a_face():
    out = C.calibrate(CFG, [("straight", [], 40)])
    assert out["issues"] == ["no_face"] and not out["ok"]


def test_calibration_noise_ignores_the_way_back_from_a_turn():
    back = ("straight", [C.measures(landmarks(a)) for a in (40, 30, 20, 10, 0, 0, 0, 0, 0, 0)], 0)
    out = C.calibrate(SMILE_CFG, [phase("straight"), phase("turn_left", 40), back, phase("turn_right", -40),
                            phase("straight"), phase("smile", smile=0.06)])
    assert out["noise"][0] < 0.02 and "smile_small" in out["issues"]


def test_calibration_ignores_the_smile_when_it_is_not_used():
    out = check(smile=0.01, cfg=CFG)
    assert out["ok"], out["lines"]
