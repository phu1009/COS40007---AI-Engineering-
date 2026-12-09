"""Who is it? Login (1:1 verify / 1:N identify) and registration, run after the liveness decision.

Order of checks (fail closed at every step):
  1. liveness: the attempt must PASS the PAD check first - a spoof is never matched or registered;
  2. samples: only frames that individually scored live are embedded (sharpest first), and all of
     them must show the same face (consistency), so a photo slipped in between live frames or a
     second person cannot decide the identity;
  3. login: cosine(probe, user's templates) >= threshold -> PASS, else NO_MATCH;
     1:N also needs a margin over the second-best user;
  4. registration: consent recorded, no other user may already match the face (DUPLICATE), and
     adding a template to an existing user requires the new face to match that user first
     (IDENTITY_MISMATCH) - so nobody can attach their face to someone else's account.
"""

import sqlite3
import time
from dataclasses import dataclass

from . import decision as D
from .recognition import aligned_crop, best_score, identify, make_probe, select_samples
from .users import valid_user_id

LOGIN, ENROLL = "login", "enroll"
NO_MATCH = "NO_MATCH"                    # live, but not the claimed / any registered user
ENROLLED = "ENROLLED"
DUPLICATE = "DUPLICATE"                  # registration refused: face already belongs to another user
IDENTITY_MISMATCH = "IDENTITY_MISMATCH"  # 'add' refused: new face does not match the existing user
NOT_ENOUGH_SAMPLES = "NOT_ENOUGH_SAMPLES"
INCONSISTENT_FACE = "INCONSISTENT_FACE"

HINTS = {
    NO_MATCH: "Face does not match a registered user.",
    DUPLICATE: "This face is already registered to another account.",
    IDENTITY_MISMATCH: "The face does not match the existing registration of this user.",
    NOT_ENOUGH_SAMPLES: "Hold still and look straight at the camera.",
    INCONSISTENT_FACE: "Keep only your own face in view and hold still.",
    ENROLLED: "",
}


@dataclass
class IdentityRequest:
    purpose: str = LOGIN
    user_id: str | None = None        # login: claimed user (1:1); enroll: the user to register
    identify: bool = False            # login without user_id: 1:N search over all users
    display_name: str | None = None
    mode: str = "new"                 # enroll: new user | add a template to an existing user
    consent_version: str | None = None
    keep_photo: bool = False          # enroll "new": the person also agreed to keep a sample photo

    @property
    def needs_faces(self):
        return self.purpose == ENROLL or bool(self.user_id) or self.identify


class IdentityService:
    def __init__(self, cfg, store, embedder, refine_detector=None, clock=time.perf_counter, aligner=None,
                 photo_encoder=None):
        r, e = cfg["recognition"], cfg["enrollment"]
        self.store, self.embedder, self.clock = store, embedder, clock
        self.align = aligner or (lambda sample: aligned_crop(sample, refine_detector))
        self.encode_photo = photo_encoder or _jpeg
        self._last_crop = None
        self.keep_photos = bool(e.get("keep_photos", True))  # off: never store photos, whatever people agree
        self.model = r["model"]["name"]
        self.threshold = float(r["match_threshold"])
        self.margin = float(r.get("identify_margin", 0.0))
        self.k_login, self.min_login = int(r["samples"]), int(r.get("min_samples", 2))
        self.min_consistency = float(r["min_consistency"])
        self.k_enroll, self.min_enroll = int(e["samples"]), int(e["min_samples"])
        self.max_templates = int(e["max_templates_per_user"])
        self.consent_version = e["consent_version"]
        self.live_threshold = float(cfg["decision"]["threshold"])

    # --- before the camera starts ------------------------------------------------------------
    def check_request(self, req):
        """None if the request can run, else (http_status, message)."""
        if req.purpose == ENROLL:
            if not valid_user_id(req.user_id):
                return 400, "user_id: 3-32 letters, digits, '.', '_' or '-'"
            if req.mode not in ("new", "add"):
                return 400, "mode must be 'new' or 'add'"
            user = self.store.get_user(req.user_id)
            if req.mode == "new" and user is not None:
                return 409, f"'{req.user_id}' is already registered - use mode 'add' to add a sample"
            if req.mode == "add" and user is None:
                return 404, f"'{req.user_id}' is not registered"
            if req.mode == "add" and user["templates"] >= self.max_templates:
                return 409, f"'{req.user_id}' already has {user['templates']} templates (limit {self.max_templates})"
            return None
        if req.user_id is not None:
            if not valid_user_id(req.user_id):
                return 400, "invalid user_id"
            if self.store.get_user(req.user_id) is None:
                return 404, f"'{req.user_id}' is not registered"
        elif req.identify and self.store.count_users() == 0:
            return 409, "no registered users yet"
        return None

    # --- after the liveness decision ---------------------------------------------------------
    def finish(self, req, res, samples):
        """Add the identity step to an attempt result (dict from Attempt.result())."""
        res["purpose"] = req.purpose
        if req.purpose == ENROLL:
            return self._enroll(req, res, samples)
        if req.needs_faces:
            return self._login(req, res, samples)
        return res

    def _probe(self, samples, k, min_samples, ident):
        chosen = select_samples(samples, k, self.live_threshold)
        ident["samples"] = len(chosen)
        if len(chosen) < min_samples:
            return None, NOT_ENOUGH_SAMPLES
        t = self.clock()
        crops = [self.align(s) for s in chosen]
        emb = self.embedder.embed(crops)
        ident["embed_ms"] = round((self.clock() - t) * 1000, 1)
        self._last_crop = crops[0]  # sharpest live frame, aligned 112x112: the sample photo, if kept
        probe = make_probe(emb)
        ident["consistency"] = round(probe.consistency, 3)
        if probe.consistency < self.min_consistency:
            return probe, INCONSISTENT_FACE
        return probe, None

    @staticmethod
    def _set(res, decision, reason, predicted="bona_fide"):
        res.update(decision=decision, reason=reason, error_code=reason, hint=HINTS.get(reason, ""),
                   predicted_class=predicted)
        return res

    def _login(self, req, res, samples):
        ident = {"mode": "verify" if req.user_id else "identify", "claimed_user": req.user_id,
                 "user_id": None, "score": None, "threshold": self.threshold, "model": self.model}
        res["identity"] = ident
        if res["decision"] != D.PASS:  # not live (or retry / technical failure): never matched
            if req.user_id and res["decision"] in (D.SPOOF_SUSPECTED,):
                self.store.record_login(req.user_id, False, {"attempt_id": res["attempt_id"],
                                                             "decision": res["decision"]})
            return res
        probe, err = self._probe(samples, self.k_login, self.min_login, ident)
        if err:
            return self._set(res, D.RETRY, err, predicted=None)
        if req.user_id:
            score = best_score(probe.vector, self.store.templates(req.user_id, self.model))
            uid = req.user_id if score >= self.threshold else None
        else:
            uid, score, runner = identify(probe.vector, self.store.gallery(self.model), self.threshold, self.margin)
            ident["runner_up"] = round(runner, 4)
        ident.update(user_id=uid, score=round(score, 4))
        if req.user_id or uid:
            self.store.record_login(uid or req.user_id, uid is not None,
                                    {"attempt_id": res["attempt_id"], "mode": ident["mode"], "score": ident["score"]})
        if uid is None:
            return self._set(res, NO_MATCH, NO_MATCH)
        return res

    def _enroll(self, req, res, samples):
        ident = {"mode": req.mode, "user_id": req.user_id, "template_id": None, "threshold": self.threshold,
                 "model": self.model}
        res["identity"] = ident
        if res["decision"] != D.PASS:  # spoof / retry / failure: nothing is registered
            self.store.log_event("register_refused", req.user_id,
                                 {"attempt_id": res["attempt_id"], "decision": res["decision"]})
            return res
        probe, err = self._probe(samples, self.k_enroll, self.min_enroll, ident)
        if err:
            return self._set(res, D.RETRY, err, predicted=None)
        other, dup_score, _ = identify(probe.vector, self.store.gallery(self.model, exclude=req.user_id),
                                       self.threshold, 0.0)
        if other is not None:  # the other account's name is logged on the device, not returned
            self.store.log_event("register_duplicate", req.user_id,
                                 {"attempt_id": res["attempt_id"], "matches": other, "score": round(dup_score, 4)})
            return self._set(res, DUPLICATE, DUPLICATE)
        if req.mode == "add":
            own = best_score(probe.vector, self.store.templates(req.user_id, self.model))
            ident["score"] = round(own, 4)
            if own < self.threshold:
                self.store.log_event("add_refused", req.user_id, {"attempt_id": res["attempt_id"], "score": ident["score"]})
                return self._set(res, IDENTITY_MISMATCH, IDENTITY_MISMATCH)
        quality = {"samples": ident["samples"], "consistency": ident["consistency"], "score_live": res["score_live"],
                   "attempt_id": res["attempt_id"]}
        photo = None
        if self.keep_photos and (req.keep_photo or req.mode == "add"):  # "add": the store checks the consent
            try:
                photo = self.encode_photo(self._last_crop)
            except Exception:  # a photo is optional; the registration does not depend on it
                photo = None
        try:
            ident["template_id"] = self.store.add_template(
                req.user_id, probe.vector, self.model, quality, display_name=req.display_name,
                consent_version=req.consent_version or self.consent_version, create=req.mode == "new",
                photo=photo, photo_consent=req.keep_photo)
        except (sqlite3.IntegrityError, KeyError) as e:  # registered / deleted by someone else meanwhile
            res.update(decision=D.TECH_FAILURE, reason=f"user store: {e}", error_code="STORE_CONFLICT",
                       predicted_class=None, hint="")
            return res
        return self._set(res, ENROLLED, None)


def _jpeg(crop):
    """The aligned 112x112 face crop as JPEG bytes (quality 85, about 4 KB)."""
    import cv2

    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return buf.tobytes()


def create_service(cfg):
    """IdentityService with the SFace model, the encrypted user store and a full-resolution YuNet
    for landmark refinement. Raises if the model file is missing or wrong (the app then runs
    liveness-only and /register answers 503)."""
    from .recognition import SFaceEmbedder
    from .settings import ROOT
    from .users import open_store
    from .vision import YuNetDetector, check_model_file

    r, rt, pre = cfg["recognition"], cfg.get("runtime", {}), cfg["preprocessing"]
    path = check_model_file(ROOT / r["model"]["path"], r["model"].get("sha256"))
    embedder = SFaceEmbedder(path, int(rt.get("onnx_threads") or 2), rt.get("onnx_spinning", False))
    refine = YuNetDetector(ROOT / pre["detector_model"]["path"], input_width=640,
                           score_threshold=pre.get("detector_score", 0.7))
    return IdentityService(cfg, open_store(cfg), embedder, refine)
