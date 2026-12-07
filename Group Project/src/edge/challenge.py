"""Active liveness challenge: random head turns or a smile, checked from the 5 face landmarks.

Runs after the passive check (MiniFASNet) has passed, when `challenge.enabled` is true in the config.
The device picks `steps` actions at random (no repeats) with the operating system's random source and
asks for them one after another; before each prompt the person looks straight at the camera again.
The planned actions and what was seen are part of the signed result, next to the backend's nonce.

What each action measures (both are ratios of landmark distances, so a flat photo that is tilted,
turned or moved closer keeps the same values - only a real head can change them):
  turn_left / turn_right  yaw = sideways offset of the nose tip from the eye midpoint, in eye distances
                          (recognition.head_pose); positive = the person turned to THEIR left
  smile                   mouth width (mouth corners) / eye distance
Both are compared with the person's own neutral values, measured just before the first prompt, and
smoothed over 3 frames because single-frame landmarks jitter (about +-0.1 yaw on the Pi's crops).

A step fails on the wrong movement (turning the other way, or turning when asked to smile), when no
movement is seen in time, when a second face appears, or when the face jumps between frames (a photo
swapped for another). Any failure ends the challenge; the attempt is then SPOOF_SUSPECTED.

Limits (also in docs/edge/evaluation.md): a video of the real person that happens to show the asked
movements in the asked order can pass (1 in 2 with the two turns, 1 in 6 with smile too); injected camera
streams are out of scope here. The challenge adds a few seconds to every attempt, so its benefit
(APCER for replayed videos) and its cost (BPCER, time) are measured with src/edge/collect.py.

Pure Python + numpy: no camera or model needed, so it is unit-tested in CI.
"""

import math
import secrets
import statistics
import time
from dataclasses import dataclass

import numpy as np

from .recognition import head_pose

TURN_LEFT, TURN_RIGHT, SMILE = "turn_left", "turn_right", "smile"
ACTIONS = (TURN_LEFT, TURN_RIGHT, SMILE)
NEUTRAL = "neutral"

# Text for the page, the preview banner and the terminal: (short title, instruction).
PROMPTS = {
    NEUTRAL: ("Look straight", "Look straight at the camera."),
    TURN_LEFT: ("Turn left", "Turn your head slowly to your left."),
    TURN_RIGHT: ("Turn right", "Turn your head slowly to your right."),
    SMILE: ("Smile", "Smile broadly at the camera."),
}
SEEN = {TURN_LEFT: "turn to your left", TURN_RIGHT: "turn to your right", SMILE: "smile"}

CHALLENGE_FAILED = "CHALLENGE_FAILED"  # decision reason when the passive check passed but the challenge did not
# Why a step failed
TIMEOUT = "TIMEOUT"
WRONG_ACTION = "WRONG_ACTION"
FACE_CHANGED = "FACE_CHANGED"
MULTIPLE_FACES = "MULTIPLE_FACES"
NO_NEUTRAL = "NO_NEUTRAL"
TECH_ERROR = "TECH_ERROR"
HINT = "Follow the instruction under the camera: turn or smile when asked."

DEFAULTS = {"actions": [TURN_LEFT, TURN_RIGHT], "steps": 2, "turn_yaw": 0.25, "smile_gain": 0.08, "smile_max_yaw": 0.12,
            "confirm_frames": 2,
            "neutral_frames": 3, "neutral_yaw": 0.15, "first_neutral_yaw": 0.3, "action_timeout_s": 4.0,
            "neutral_timeout_s": 3.0, "max_jump": 0.5, "max_scale": 1.5, "smooth_frames": 3,
            "mirrored_camera": False}


def settings(cfg):
    """Challenge settings from the full config (missing keys take the defaults above)."""
    c = {**DEFAULTS, **(cfg.get("challenge") or {})}
    unknown = [a for a in c["actions"] if a not in ACTIONS]
    if unknown or not c["actions"]:
        raise ValueError(f"challenge.actions: unknown {unknown}, use {list(ACTIONS)}")
    c["steps"] = max(1, min(int(c["steps"]), len(c["actions"])))
    return c


def enabled(cfg):
    return bool((cfg.get("challenge") or {}).get("enabled"))


def measures(landmarks, mirrored=False):
    """(yaw, mouth) of one face: yaw > 0 = turned to the person's left; mouth = mouth width / eye distance."""
    lm = np.asarray(landmarks, np.float64)
    yaw, _ = head_pose(lm)
    eye = float(np.hypot(*(lm[1] - lm[0]))) or 1.0
    mouth = float(np.hypot(*(lm[4] - lm[3]))) / eye
    return (-yaw if mirrored else yaw), mouth


@dataclass
class PoseFrame:
    """One camera frame during the challenge: how many faces, and the main face's box and landmarks."""
    faces: int
    box: tuple | None = None
    landmarks: object = None
    ms: float = 0.0


class Challenge:
    """Feed it one PoseFrame per camera frame until done(); then result() / apply()."""

    def __init__(self, cfg, rng=None, clock=time.monotonic, actions=None):
        self.c = settings(cfg)
        rng = rng or secrets.SystemRandom()
        self.actions = list(actions) if actions else rng.sample(list(self.c["actions"]), self.c["steps"])
        self.clock = clock
        self.started = clock()
        self.phase, self.step, self.phase_started = NEUTRAL, 0, self.started
        self.base = None          # (yaw, mouth) looking straight, from the first neutral frames
        self.window = []          # last measures, for the 3-frame median
        self.neutral = []         # neutral measures of the current neutral phase
        self.streak, self.wrong_streak, self.peak = 0, 0, 0.0
        self.last_box = None
        self.steps_done = []      # one dict per step: action, ok, ms, reason, peak
        self.reason = None        # why it failed (None while running or after passing)
        self.error = None
        self.frames, self.frame_ms = 0, []

    # --- progress ----------------------------------------------------------------------------
    def done(self):
        return self.reason is not None or len(self.steps_done) == len(self.actions)

    @property
    def passed(self):
        return self.reason is None and len(self.steps_done) == len(self.actions)

    @property
    def action(self):
        return self.actions[min(self.step, len(self.actions) - 1)]

    def status(self):
        """For the page / terminal: what to show right now."""
        key = NEUTRAL if self.phase == NEUTRAL else self.action
        title, prompt = PROMPTS[key]
        limit = self.c["neutral_timeout_s"] if self.phase == NEUTRAL else self.c["action_timeout_s"]
        return {"phase": self.phase, "action": self.action, "title": title, "prompt": prompt,
                "step": min(self.step + 1, len(self.actions)), "steps": len(self.actions),
                "completed": len(self.steps_done),
                "seconds_left": round(max(0.0, limit - (self.clock() - self.phase_started)), 1)}

    def prompt(self):
        return self.status()["prompt"]

    # --- frames ------------------------------------------------------------------------------
    def fail(self, error):
        """Technical problem (camera, model): the attempt ends as TECH_FAILURE."""
        if not self.done():
            self.error = str(error)
            self._stop(TECH_ERROR)

    def _stop(self, reason):
        self.steps_done.append({"action": self.action, "ok": False, "reason": reason,
                                "ms": round((self.clock() - self.phase_started) * 1000),
                                "peak": round(self.peak, 3) if self.phase != NEUTRAL else None})
        self.reason = reason

    def add(self, pf):
        if self.done():
            return
        now = self.clock()
        self.frames += 1
        if pf.ms:
            self.frame_ms.append(pf.ms)
        if pf.faces > 1:
            return self._stop(MULTIPLE_FACES)
        if pf.faces == 1 and pf.landmarks is not None:
            if self._jumped(pf.box):
                return self._stop(FACE_CHANGED)
            self.last_box = pf.box
            self.window = (self.window + [measures(pf.landmarks, self.c["mirrored_camera"])])[-self.c["smooth_frames"]:]
            yaw = statistics.median(m[0] for m in self.window)
            mouth = statistics.median(m[1] for m in self.window)
            if self.phase == NEUTRAL:
                self._neutral(yaw, mouth, now)
            else:
                self._act(yaw, mouth, now)
            if self.done():
                return
        limit = self.c["neutral_timeout_s"] if self.phase == NEUTRAL else self.c["action_timeout_s"]
        if now - self.phase_started >= limit:
            self._stop(NO_NEUTRAL if self.phase == NEUTRAL else TIMEOUT)

    def _jumped(self, box):
        """A face that moves more than max_jump face widths, or grows/shrinks by max_scale, between two
        detected frames is treated as a different face (e.g. one photo swapped for another)."""
        if self.last_box is None or box is None:
            return False
        (x0, y0, w0, h0), (x1, y1, w1, h1) = self.last_box, box
        shift = float(np.hypot(x1 + w1 / 2 - x0 - w0 / 2, y1 + h1 / 2 - y0 - h0 / 2))
        scale = max(w1 / max(w0, 1e-6), w0 / max(w1, 1e-6))
        return shift > self.c["max_jump"] * max(w0, 1.0) or scale > self.c["max_scale"]

    def _neutral(self, yaw, mouth, now):
        c = self.c
        if self.base is None:  # first time: any roughly frontal face sets the person's neutral values
            ok = abs(yaw) <= c["first_neutral_yaw"]
        else:                  # later: back to the neutral values (head straight, not smiling)
            ok = (abs(yaw - self.base[0]) <= c["neutral_yaw"]
                  and mouth < self.base[1] * (1 + c["smile_gain"]))
        self.neutral = self.neutral + [(yaw, mouth)] if ok else []
        if len(self.neutral) >= c["neutral_frames"]:
            if self.base is None:
                self.base = (statistics.median(m[0] for m in self.neutral),
                             statistics.median(m[1] for m in self.neutral))
            self.phase, self.phase_started = "action", now
            self.streak = self.wrong_streak = 0
            self.peak = 0.0
            self.window = self.window[-1:]  # the next action starts from the latest frame

    def _act(self, yaw, mouth, now):
        c, action = self.c, self.action
        d_yaw, gain = yaw - self.base[0], mouth / max(self.base[1], 1e-6) - 1
        if action == TURN_LEFT:
            hit, wrong, value = d_yaw >= c["turn_yaw"], d_yaw <= -c["turn_yaw"], d_yaw
        elif action == TURN_RIGHT:
            hit, wrong, value = d_yaw <= -c["turn_yaw"], d_yaw >= c["turn_yaw"], -d_yaw
        else:  # smile, with the head kept straight (turning alone changes the mouth / eye ratio)
            hit = gain >= c["smile_gain"] and abs(d_yaw) < c["smile_max_yaw"]
            wrong, value = abs(d_yaw) >= c["turn_yaw"], gain
        self.peak = max(self.peak, value)
        self.streak = self.streak + 1 if hit else 0
        self.wrong_streak = self.wrong_streak + 1 if wrong else 0
        if self.wrong_streak >= c["confirm_frames"]:
            return self._stop(WRONG_ACTION)
        if self.streak >= c["confirm_frames"]:
            self.steps_done.append({"action": action, "ok": True, "reason": None,
                                    "ms": round((now - self.phase_started) * 1000), "peak": round(self.peak, 3)})
            self.step += 1
            self.phase, self.phase_started, self.neutral = NEUTRAL, now, []

    # --- outcome -----------------------------------------------------------------------------
    def detail(self):
        """One sentence for the person: what went wrong (empty when passed)."""
        if self.reason is None:
            return ""
        a = self.action
        return {
            TIMEOUT: f"No {SEEN[a]} seen within {self.c['action_timeout_s']:g} s.",
            WRONG_ACTION: f"Wrong movement: the request was to {SEEN[a]}.",
            FACE_CHANGED: "The face jumped between frames.",
            MULTIPLE_FACES: "More than one face appeared during the challenge.",
            NO_NEUTRAL: "Look straight at the camera before each request.",
            TECH_ERROR: f"The challenge stopped: {self.error}",
        }[self.reason]

    def result(self):
        return {"run": True, "actions": list(self.actions), "passed": self.passed, "reason": self.reason,
                "detail": self.detail(), "steps": list(self.steps_done),
                "neutral": None if self.base is None else {"yaw": round(self.base[0], 3), "mouth": round(self.base[1], 3)},
                "duration_ms": round((self.clock() - self.started) * 1000, 1), "frames": self.frames,
                "frame_ms_median": round(statistics.median(self.frame_ms), 1) if self.frame_ms else None}

    def apply(self, res):
        """Combine with a passive result (decision.Attempt.result()): only PASS + passed challenge stays PASS."""
        from . import decision as D

        r = self.result()
        res["challenge"] = r
        res["duration_ms"] = round(res.get("duration_ms", 0.0) + r["duration_ms"], 1)
        if self.error is not None:
            res.update(decision=D.TECH_FAILURE, predicted_class=None, reason=f"challenge: {self.error}",
                       error_code="CHALLENGE_ERROR", hint="")
        elif res["decision"] == D.PASS and not self.passed:
            res.update(decision=D.SPOOF_SUSPECTED, predicted_class=D.PREDICTED_CLASS[D.SPOOF_SUSPECTED],
                       reason=CHALLENGE_FAILED, error_code=None, hint=HINT)
        return res


def not_run(why):
    """Challenge switched on, but not started (the passive check did not pass, or no face)."""
    return {"run": False, "actions": [], "passed": None, "reason": why, "detail": "", "steps": [],
            "neutral": None, "duration_ms": 0.0, "frames": 0, "frame_ms_median": None}


def _smooth(values, n=3):
    return [statistics.median(values[max(0, i - n + 1):i + 1]) for i in range(len(values))]


def calibrate(cfg, phases):
    """Summary of `selftest --challenge-check`: phases = [(key, [(yaw, mouth), ...], missed), ...] with keys
    straight / turn_left / turn_right / smile in the order they were asked. Returns a dict with the
    measured values, the problems found, suggested config values and printable lines."""
    c = settings(cfg)
    # neutral values and still-face noise from the first "look straight" only: the later ones include
    # the movement back from a turn, which is not noise
    first = next((vals for k, vals, _ in phases if k == "straight"), [])
    first = first[len(first) * 2 // 5:]
    straight = first
    out = {"ok": False, "issues": [], "suggest": {}, "lines": []}
    issue, say = out["issues"].append, out["lines"].append
    if len(first) < 3:
        issue("no_face")
        say("No face measured while looking straight: check the light and the camera position, then retry.")
        return out
    b_yaw, b_mouth = statistics.median(v[0] for v in first), statistics.median(v[1] for v in first)
    # robust spread (1.4826 x median absolute deviation): a few jumpy frames do not count as noise
    n_yaw = 1.4826 * statistics.median(abs(v[0] - b_yaw) for v in straight)
    n_mouth = 1.4826 * statistics.median(abs(v[1] / b_mouth - 1) for v in straight)
    out.update(neutral=(b_yaw, b_mouth), noise=(n_yaw, n_mouth))
    say(f"Looking straight: yaw {b_yaw:+.2f} (0 = facing the camera), still-face noise yaw +-{n_yaw:.3f}, "
        f"mouth +-{100 * n_mouth:.1f} %")
    for key, vals, missed in phases:
        if vals:
            ys, ms = [v[0] for v in vals], [100 * (v[1] / b_mouth - 1) for v in vals]
            say(f"    {key:10s} {len(vals):3d} frames ({missed} missed): yaw {min(ys):+.2f}..{max(ys):+.2f}, "
                f"mouth {min(ms):+.0f}..{max(ms):+.0f} %")
    if abs(b_yaw) > 0.2:
        issue("not_facing")
        say("  ! The face was already turned while 'looking straight': put the camera right above the screen "
            "people look at, so a straight look faces the lens.")

    def deltas(key):
        vals = next((v for k, v, _ in phases if k == key), [])
        return _smooth([y - b_yaw for y, _ in vals]), _smooth([m / b_mouth - 1 for _, m in vals]), vals

    t = c["turn_yaw"]
    peaks = {}
    for key, sign in ((TURN_LEFT, 1), (TURN_RIGHT, -1)):
        d, _, vals = deltas(key)
        peaks[key] = (max(d, default=0.0), min(d, default=0.0))
        want = peaks[key][0] if sign > 0 else peaks[key][1]
        other = peaks[key][1] if sign > 0 else peaks[key][0]
        label = "left" if sign > 0 else "right"
        if not vals:
            issue(f"{key}_no_face")
            say(f"Turn {label}: no face measured (turned too far, or out of the picture).")
        elif sign * want >= t:
            say(f"Turn {label}: {want:+.2f}, needs {sign * t:+.2f} - OK")
        elif sign * other >= t or -sign * other >= t:
            say(f"Turn {label}: {want:+.2f} the expected way, but {other:+.2f} the other way")
        else:
            say(f"Turn {label}: {want:+.2f}, needs {sign * t:+.2f} - too small")
    left_hi, left_lo = peaks[TURN_LEFT]
    right_hi, right_lo = peaks[TURN_RIGHT]
    if left_lo <= -t and right_hi >= t and left_hi < t and right_lo > -t:
        issue("mirrored")
        out["suggest"]["challenge.mirrored_camera"] = not c["mirrored_camera"]
        say(f"  ! Left and right are swapped: set challenge.mirrored_camera: {str(not c['mirrored_camera']).lower()}")
    elif left_hi < t or right_lo > -t:
        smallest = min(left_hi, -right_lo)
        if smallest >= max(0.12, 4 * n_yaw):
            issue("turn_small")
            out["suggest"]["challenge.turn_yaw"] = math.floor(0.8 * smallest * 100) / 100
            say(f"  ! Turns reached only {smallest:.2f}: turn further, or set challenge.turn_yaw: "
                f"{out['suggest']['challenge.turn_yaw']:.2f}")
        else:
            issue("turn_missing")
            say("  ! No clear head turn seen: retry and turn about 30-45 degrees, holding it for a second.")

    d, g, vals = deltas(SMILE)
    straight_smile = [gi for di, gi in zip(d, g) if abs(di) < c["smile_max_yaw"]]
    peak = max(straight_smile, default=0.0)
    out["peaks"] = {**peaks, SMILE: peak}
    if SMILE not in c["actions"]:
        say(f"Smile (not in challenge.actions): +{100 * peak:.0f} %, would need +{100 * c['smile_gain']:.0f} %")
    elif peak >= c["smile_gain"]:
        say(f"Smile: +{100 * peak:.0f} %, needs +{100 * c['smile_gain']:.0f} % - OK")
    else:
        say(f"Smile: +{100 * peak:.0f} %, needs +{100 * c['smile_gain']:.0f} % - too small")
        floor = max(0.03, 4 * n_mouth)
        if peak >= floor + 0.01:
            issue("smile_small")
            out["suggest"]["challenge.smile_gain"] = max(floor, math.floor(0.75 * peak * 100) / 100)
            say(f"  ! Set challenge.smile_gain: {out['suggest']['challenge.smile_gain']:.2f}, or smile wider")
        else:
            issue("smile_missing")
            say("  ! The smile is not measurable with this camera: smile wider and retry, or leave smile out "
                "of challenge.actions.")
    missed = sum(m for _, _, m in phases)
    total = missed + sum(len(v) for _, v, _ in phases)
    if total and missed / total > 0.2:
        issue("missed_frames")
        say(f"  ! {missed}/{total} frames without landmarks: more light on the face, or move closer.")
    out["ok"] = not out["issues"]
    say("Challenge settings fit this camera and person." if out["ok"] else
        "Fix the points marked ! and run the check again.")
    return out
