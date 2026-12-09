"""Decision engine for one login attempt (pure Python, no camera or model needed).

An attempt collects per-frame observations until it has enough valid frames or times out,
then returns one of four outcomes. Any technical error fails closed: it can never PASS.
"""

import statistics
import threading
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field

PASS = "PASS"
SPOOF_SUSPECTED = "SPOOF_SUSPECTED"
RETRY = "RETRY"
TECH_FAILURE = "TECH_FAILURE"

# Per-frame reasons. Only OK frames carry a liveness score.
OK = "OK"
NO_FACE = "NO_FACE"
MULTIPLE_FACES = "MULTIPLE_FACES"
FACE_TOO_SMALL = "FACE_TOO_SMALL"
TOO_DARK = "TOO_DARK"
TOO_BRIGHT = "TOO_BRIGHT"
BLURRY = "BLURRY"
FACE_NOT_FRONTAL = "FACE_NOT_FRONTAL"  # registration only: head turned or tilted

NOT_COUNTED = {RETRY, TECH_FAILURE}  # lockout: no-decision outcomes (see RetryLimiter)

PREDICTED_CLASS = {PASS: "bona_fide", SPOOF_SUSPECTED: "attack"}  # RETRY / TECH_FAILURE: no class

# Technical error codes (TECH_FAILURE); RETRY uses the frame reasons above as its error_code.
CAMERA_UNAVAILABLE = "CAMERA_UNAVAILABLE"
CAMERA_ERROR = "CAMERA_ERROR"
PIPELINE_ERROR = "PIPELINE_ERROR"

USER_HINTS = {
    NO_FACE: "No face found - look straight at the camera.",
    MULTIPLE_FACES: "More than one face - only one person in front of the camera.",
    FACE_TOO_SMALL: "Move closer to the camera.",
    TOO_DARK: "Too dark - add light in front of your face.",
    TOO_BRIGHT: "Too bright - avoid strong light behind or on the camera.",
    BLURRY: "Image is blurry - hold still.",
    FACE_NOT_FRONTAL: "Look straight at the camera, head upright.",
}


@dataclass
class FrameObservation:
    reason: str
    p_live: float | None = None
    timings_ms: dict = field(default_factory=dict)


@dataclass
class Decision:
    status: str
    score: float | None
    reason: str | None


def decide(observations, threshold, min_valid, aggregation="median", error=None):
    """Turn the frames of one attempt into a decision (fail closed)."""
    if error is not None:
        return Decision(TECH_FAILURE, None, str(error))
    scores = [o.p_live for o in observations if o.reason == OK and o.p_live is not None]
    if len(scores) < min_valid:
        bad = Counter(o.reason for o in observations if o.reason != OK)
        reason = bad.most_common(1)[0][0] if bad else NO_FACE
        return Decision(RETRY, None, reason)
    score = statistics.median(scores) if aggregation == "median" else statistics.fmean(scores)
    if score >= threshold:
        return Decision(PASS, score, None)
    return Decision(SPOOF_SUSPECTED, score, None)


class Attempt:
    """Collects frames for one login attempt."""

    def __init__(self, cfg, clock=time.monotonic, attempt_id=None):
        d = cfg["decision"]
        self.threshold = float(d["threshold"])
        self.frames_needed = int(d["frames_per_attempt"])
        self.min_valid = int(d.get("min_valid_frames", (self.frames_needed + 1) // 2))
        self.aggregation = d.get("aggregation", "median")
        self.timeout_s = float(d["attempt_timeout_s"])
        self.clock = clock
        self.started = clock()
        self.attempt_id = attempt_id or uuid.uuid4().hex[:12]
        self.observations = []
        self.error = None
        self.error_code = None

    @property
    def valid_frames(self):
        return sum(1 for o in self.observations if o.reason == OK)

    def add(self, obs):
        self.observations.append(obs)

    def fail(self, error, code="TECH_ERROR"):
        """Technical failure (camera, model, ...): the attempt ends as TECH_FAILURE."""
        if self.error is None:
            self.error, self.error_code = error, code

    def done(self):
        return (self.error is not None or self.valid_frames >= self.frames_needed
                or self.clock() - self.started >= self.timeout_s)

    def last_hint(self):
        for o in reversed(self.observations[-5:]):
            if o.reason != OK:
                return USER_HINTS.get(o.reason, "")
        return "Hold still..."

    def result(self):
        dec = decide(self.observations, self.threshold, self.min_valid, self.aggregation, self.error)
        stages = {}
        for o in self.observations:
            for k, v in o.timings_ms.items():
                stages.setdefault(k, []).append(v)
        return {
            "attempt_id": self.attempt_id,
            "purpose": "login",   # identity.IdentityService.finish() sets enroll / adds "identity"
            "identity": None,
            "decision": dec.status,
            "predicted_class": PREDICTED_CLASS.get(dec.status),
            "error_code": self.error_code if dec.status == TECH_FAILURE else (dec.reason if dec.status == RETRY else None),
            "score_live": None if dec.score is None else round(dec.score, 4),
            "threshold": self.threshold,
            "reason": dec.reason,
            "hint": USER_HINTS.get(dec.reason, "") if dec.status == RETRY else "",
            "frames_captured": len(self.observations),
            "frames_valid": self.valid_frames,
            "frame_reasons": dict(Counter(o.reason for o in self.observations)),
            "duration_ms": round((self.clock() - self.started) * 1000, 1),
            "median_stage_ms": {k: round(statistics.median(v), 2) for k, v in stages.items()},
        }


class RetryLimiter:
    """Locks the login after `retry_limit` rejected attempts in a row.

    Only a rejection counts (SPOOF_SUSPECTED, NO_MATCH, a failed challenge): the device saw a face and
    said no. RETRY (no face, too dark, too far, blurry) and TECH_FAILURE are no-decision attempts in
    ISO/IEC 30107-3 terms - counting them would lock out a genuine user who stood in the wrong place
    without making an attack any harder, since a RETRY reveals no score. They neither count nor reset.
    """

    def __init__(self, retry_limit, lockout_minutes, clock=time.monotonic):
        self.retry_limit = int(retry_limit)
        self.lockout_s = float(lockout_minutes) * 60
        self.clock = clock
        self.failures = 0
        self.locked_until = 0.0

    def locked_for(self):
        return max(0.0, self.locked_until - self.clock())

    def clear(self):
        """Administrator unlock: forget the failures and the lock."""
        self.failures, self.locked_until = 0, 0.0

    def register(self, status):
        if status == PASS:
            self.failures = 0
            return
        if status in NOT_COUNTED:  # no decision was made: logged, but not held against the user
            return
        self.failures += 1
        if self.failures >= self.retry_limit:
            self.locked_until = self.clock() + self.lockout_s
            self.failures = 0


class LockoutBook:
    """One RetryLimiter per claimed user (1:1 login) plus one for the device (liveness-only and 1:N
    logins), so failed attempts against one account do not lock every other registered user out."""

    DEVICE = "_device"

    def __init__(self, retry_limit, lockout_minutes, clock=time.monotonic, max_keys=1000):
        self.args = (retry_limit, lockout_minutes, clock)
        self.max_keys = max_keys
        self.limiters = {}
        self.lock = threading.Lock()

    def _get(self, key):
        key = key or self.DEVICE
        if key not in self.limiters:
            if len(self.limiters) >= self.max_keys:  # forget users that are not locked
                for k in [k for k, v in self.limiters.items() if v.locked_for() == 0 and v.failures == 0]:
                    del self.limiters[k]
            self.limiters[key] = RetryLimiter(*self.args)
        return self.limiters[key]

    @property
    def retry_limit(self):
        return int(self.args[0])

    @property
    def lockout_minutes(self):
        return float(self.args[1])

    def locked_for(self, key=None):
        with self.lock:
            return self._get(key).locked_for()

    def register(self, key, status):
        with self.lock:
            self._get(key).register(status)

    def failures(self, key=None):
        with self.lock:
            return self._get(key).failures

    def clear(self, key=None):
        """Administrator unlock of one user (or the device-wide limiter). True if it was locked."""
        with self.lock:
            lim = self.limiters.get(key or self.DEVICE)
            if lim is None:
                return False
            was = lim.locked_for() > 0
            lim.clear()
            return was
