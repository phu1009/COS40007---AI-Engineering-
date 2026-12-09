"""Login flow of the backend (Group Task 1 login sequence):

  1. password      the user name and password are checked (scrypt); wrong passwords lock the account
  2. face          the backend issues a nonce and asks the Pi for a 1:1 face check of this account's
                   registered face (POST /attempt with session_id + nonce + user_id)
  3. verify        the Pi's signed result is checked (security.check_result) and its nonce marked used
  4. decide        PASS -> signed in; SPOOF_SUSPECTED / NO_MATCH -> may try again, never the fallback;
                   RETRY / TECH_FAILURE / Pi unreachable -> try again, then the one-time-code fallback
  5. audit         every step is written to the audit table - without images

Registration (create account) uses the same steps: user name + password + consent, then the face is
registered on the Pi with its liveness check (POST /register, signed result "ENROLLED"), and only then is
the account created. The Pi keeps the face under a random face id (u-xxxxxxxxxx) with the person's display
name for its people list; the user name and password stay on the backend.
Signed-in users can add a face sample, change the password, or delete the account together with the
face data on the Pi.

The flow runs in memory (one Login per browser login); accounts, the pinned device, used nonces and the
audit trail are in BackendStore. HTTP lives in app.py; this module is tested without network or camera.
"""

import collections
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import security as S
from .pi_client import PiUnavailable

FACE_PENDING, RETRY, OTP_OFFERED, OTP_SENT, SIGNED_IN, FAILED = (
    "face_pending", "retry", "otp_offered", "otp_sent", "signed_in", "failed")
SECURITY_FAILS = ("SPOOF_SUSPECTED", "NO_MATCH")  # a face was shown and rejected: no fallback
LOGIN, ENROLL = "login", "enroll"
USERNAME = re.compile(r"^[a-z0-9][a-z0-9._-]{2,31}$")

# What a person can do about each outcome (shown under the message). RETRY hints come from the Pi.
HINTS = {
    "SPOOF_SUSPECTED": "If this was your own face: face the light (no bright window behind you), come a little "
                       "closer and hold still for 2 seconds. Photos, screens and videos are refused.",
    "CHALLENGE_FAILED": "Turn your head clearly to the side asked, then back to the centre.",
    "NO_MATCH": "Look straight at the camera as when you registered, without a cap or sunglasses. "
                "If your look has changed, ask an administrator.",
    "TECH": "Check that the Raspberry Pi and its camera are on, then try again.",
}


@dataclass
class Login:
    id: str
    username: str
    face_user_id: str | None
    ip: str
    created: float
    state: str = FACE_PENDING
    message: str = ""
    hint: str = ""
    nonce: str | None = None
    issued_at: float = 0.0
    attempt_id: str | None = None
    face_tries: int = 0
    security_fail: bool = False
    result: dict | None = None          # summary of the last verified result (no images)
    otp_digest: str | None = None
    otp_salt: str = ""
    otp_expires: float = 0.0
    otp_tries: int = 0
    session: str | None = None
    purpose: str = LOGIN                # login | enroll (create account, or add a face sample)
    mode: str = "new"                   # enroll: new account or "add" a sample to the signed-in account
    pending: dict | None = None         # enroll "new": the account to create once the face is registered
    locked_until: float = 0.0           # the Pi locked this face (rejected checks in a row): no new try before
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def summarize(signed):
    """What the page shows about a verified result."""
    ident = signed.get("identity") or {}
    ch = signed.get("challenge") or {}
    return {"decision": signed.get("decision"), "reason": signed.get("reason"),
            "score_live": signed.get("score_live"), "threshold": signed.get("threshold"),
            "match_score": ident.get("score"), "match_threshold": ident.get("threshold"),
            "challenge": ("+".join(ch.get("actions") or []) + (" passed" if ch.get("passed") else f" {ch.get('reason')}"))
                         if ch.get("run") else None,
            "duration_ms": signed.get("duration_ms"), "device_id": signed.get("device_id"),
            "key_id": signed.get("key_id"), "model_version": signed.get("model_version"),
            "attempt_id": signed.get("attempt_id"), "timestamp": signed.get("timestamp"),
            "hint": signed.get("hint") or ""}


class LoginService:
    def __init__(self, cfg, store, pi, clock=time.time, root=Path(".")):
        self.cfg, self.store, self.pi, self.clock = cfg, store, pi, clock
        self.L, self.O = cfg["login"], cfg["otp"]
        self.R = cfg.get("registration") or {"enabled": True}
        self.session_s = float(cfg["session"]["minutes"]) * 60
        self.outbox = Path(root) / self.O.get("outbox", "logs/backend/otp_outbox.log")
        self.logins, self.sessions = {}, {}
        self.ip_hits = collections.defaultdict(collections.deque)
        self.lock = threading.Lock()

    # --- 1. password ---------------------------------------------------------------------------
    def _ip_ok(self, ip):
        now, hits = self.clock(), self.ip_hits[ip]
        while hits and now - hits[0] > 900:
            hits.popleft()
        hits.append(now)
        return len(hits) <= int(self.L["ip_attempts_per_15min"])

    def password_step(self, username, password, ip="?"):
        """(http status, body). A wrong user name and a wrong password get the same answer."""
        username = (username or "").strip().lower()[:64]
        if not self._ip_ok(ip):
            self.store.audit("rate_limited", username, ip=ip)
            return 429, {"message": "Too many attempts from this address. Wait 15 minutes."}
        acc = self.store.account(username) if username else None
        if acc is None:
            S.check_password(password, S.DUMMY_HASH)
            self.store.audit("password_failed", username or None, ip=ip, reason="unknown user")
            return 401, {"message": "Wrong user name or password."}
        now = self.clock()
        if acc["locked_until"] > now:
            mins = int((acc["locked_until"] - now) // 60) + 1
            return 423, {"message": f"Account locked after failed attempts. Try again in {mins} min."}
        if not S.check_password(password, acc["password_hash"]):
            fails = acc["failed_passwords"] + 1
            lock = now + float(self.L["lock_minutes"]) * 60 if fails >= int(self.L["password_failures_lock"]) else 0
            self.store.update_account(username, failed_passwords=0 if lock else fails, locked_until=lock)
            self.store.audit("password_failed", username, ip=ip, failures=fails, locked=bool(lock))
            return 401, {"message": "Wrong user name or password."}
        self.store.update_account(username, failed_passwords=0, locked_until=0)
        login = Login(secrets.token_urlsafe(16), username, acc["face_user_id"], ip, now)
        with self.lock:
            self._expire()
            self.logins[login.id] = login
        self.store.audit("password_ok", username, ip=ip, login=login.id)
        with login.lock:
            if login.face_user_id:
                self._start_face(login)
            else:
                login.hint = "After signing in with the code, use Register my face on your account page."
                self._offer_otp(login, "No face is registered for this account.")
        return 200, self.public(login)

    # --- 2. face -------------------------------------------------------------------------------
    def _start_face(self, login):
        login.nonce, login.issued_at = secrets.token_urlsafe(24), self.clock()
        login.attempt_id, login.result, login.hint = None, None, ""
        login.face_tries += 1
        try:
            if login.purpose == ENROLL:
                pend = login.pending or {}
                name = (pend.get("display_name") or login.username) if login.mode == "new" else None
                status, body = self.pi.start_register(login.id, login.nonce, login.face_user_id, name, login.mode,
                                                      keep_photo=pend.get("keep_photo", False))
            else:
                status, body = self.pi.start_attempt(login.id, login.nonce, login.face_user_id)
        except PiUnavailable as e:
            self.store.audit("device_unavailable", login.username, error=str(e))
            return self._after_failure(login, "The face check device is not reachable.", tech=True)
        if status == 202:
            login.attempt_id, login.state = body["attempt_id"], FACE_PENDING
            login.message = ("Look straight at the camera and hold still." if login.purpose == ENROLL
                             else "Look at the camera.")
            self.store.audit("face_started", login.username, attempt=login.attempt_id, try_no=login.face_tries)
        elif status == 423:
            self._locked(login, float(body.get("locked_for_s") or 0))
        elif login.purpose == ENROLL:  # 401 admin token, 409 sample limit, 503 recognition off
            self.store.audit("device_refused", login.username, status=status, message=body.get("message"))
            login.face_tries = int(self.L["face_attempts"])
            self._fail(login, body.get("message") or f"The device refused the registration ({status}).")
        elif status == 404:
            self.store.audit("face_not_registered", login.username, face_user_id=login.face_user_id)
            login.face_tries = int(self.L["face_attempts"])
            self._after_failure(login, "This account's face is not registered on the device.", tech=True,
                                hint="Sign in with the one-time code, then use Register my face on your account "
                                     "page - or ask an administrator to link your face.")
        else:  # 409 busy, 503 recognition off, 400
            self.store.audit("device_refused", login.username, status=status, message=body.get("message"))
            self._after_failure(login, body.get("message") or f"The device answered {status}.", tech=True)

    def _locked(self, login, seconds):
        """The Pi locked this face: no more tries in this login, no fallback, and the page counts down."""
        login.face_tries = int(self.L["face_attempts"])
        login.security_fail = True
        login.locked_until = self.clock() + max(0.0, seconds)
        login.hint = ("Too many face checks were rejected in a row, so the face check is paused. "
                      "Wait, then start again - or ask an administrator to unlock it.")
        self._fail(login, "Face check paused on the device.")

    def _after_failure(self, login, message, tech=False, hint=""):
        """Another try, the one-time-code fallback, or the end of this login."""
        login.hint = hint
        if tech and not hint:
            login.hint = HINTS["TECH"]
        if login.face_tries < int(self.L["face_attempts"]):
            login.state, login.message = RETRY, message
        elif login.purpose == ENROLL:  # a face can only be registered with the live check
            self._fail(login, message)
        elif not login.security_fail and self.O.get("enabled", True):
            self._offer_otp(login, message)
        else:
            self._fail(login, message)

    def _fail(self, login, message):
        login.state, login.message = FAILED, message
        event = "register_failed" if login.purpose == ENROLL and login.mode == "new" else (
            "face_add_failed" if login.purpose == ENROLL else "login_failed")
        self.store.audit(event, login.username, message=message, tries=login.face_tries)

    def poll(self, login_id):
        login = self.logins.get(login_id)
        if login is None:
            return 404, {"message": "Unknown or expired login. Start again."}
        with login.lock:
            if login.state == FACE_PENDING:
                self._check_face(login)
            body = self.public(login)
            if login.state == FACE_PENDING:
                body["device"] = self._device_status()
            return 200, body

    def _device_status(self):
        try:
            s = self.pi.status()
        except PiUnavailable:
            return {"reachable": False}
        ch = s.get("challenge") or None
        return {"reachable": True, "hint": s.get("hint") or "", "valid": s.get("attempt_valid"),
                "needed": s.get("attempt_needed"), "camera_on": s.get("camera_on"),
                "challenge": {k: ch.get(k) for k in ("title", "prompt", "step", "steps", "phase", "action")} if ch else None}

    def _check_face(self, login):
        try:
            status, signed = self.pi.result(login.attempt_id)
        except PiUnavailable as e:
            self.store.audit("device_unavailable", login.username, error=str(e))
            return self._after_failure(login, "The face check device stopped answering.", tech=True)
        if status == 202:
            if self.clock() - login.issued_at > float(self.L["face_wait_s"]):
                self.store.audit("face_timeout", login.username, attempt=login.attempt_id)
                return self._after_failure(login, "The face check took too long.", tech=True)
            return None
        if status != 200:
            return self._after_failure(login, f"The device has no result ({status}).", tech=True)
        self._judge(login, signed)

    def _judge(self, login, signed):
        problems = S.check_result(signed, self.store.device(), login.id, login.nonce, login.issued_at,
                                  login.face_user_id, self.clock(), float(self.L["nonce_ttl_s"]),
                                  float(self.L["max_clock_skew_s"]), purpose=login.purpose)
        if not problems and not self.store.use_nonce(login.nonce):
            problems = ["nonce already used (replayed result)"]
        if problems:  # fail closed: an unverifiable result never signs anyone in, and no fallback
            self.store.audit("result_rejected", login.username, attempt=login.attempt_id, problems=problems)
            login.security_fail = True
            login.face_tries = int(self.L["face_attempts"])
            return self._fail(login, "The face check result could not be verified.")
        login.result = summarize(signed)
        decision = signed.get("decision")
        self.store.audit("face_result", login.username, purpose=login.purpose, **{k: login.result[k] for k in
                         ("decision", "reason", "score_live", "match_score", "attempt_id", "key_id")})
        if login.purpose == ENROLL:
            return self._judge_enroll(login, signed, decision)
        if decision == "PASS":
            return self._sign_in(login, "face")
        if decision in SECURITY_FAILS:
            login.security_fail = True
            msg = ("The camera saw a photo, screen or video, not a live face." if decision == "SPOOF_SUSPECTED"
                   else "The face does not match this account.")
            key = decision
            if signed.get("reason") == "CHALLENGE_FAILED":
                msg, key = "The requested head movement was not seen.", "CHALLENGE_FAILED"
            lock = signed.get("lockout") or {}
            if float(lock.get("locked_for_s") or 0) > 0:  # this rejection locked the face on the Pi
                return self._locked(login, float(lock["locked_for_s"]))
            hint = HINTS[key]
            left = int(lock.get("retry_limit") or 0) - int(lock.get("failures") or 0)
            if lock and left > 0:
                hint += (f" {left} more rejected check{'s' if left > 1 else ''} in a row will pause the face "
                         f"check for {int(lock.get('lockout_minutes') or 5)} minutes.")
            return self._after_failure(login, msg, hint=hint)
        if decision == "RETRY":
            return self._after_failure(login, "The face check could not decide.",
                                       hint=(signed.get("hint") or "Look straight at the camera and hold still.")
                                       + " This did not count as a failed check.")
        return self._after_failure(login, "The face check had a technical problem.", tech=True)

    def _judge_enroll(self, login, signed, decision):
        if decision == "ENROLLED":
            if login.mode == "add":
                login.state, login.message = SIGNED_IN, "Face sample added: the next logins can match it too."
                self.store.audit("face_added", login.username, face_user_id=login.face_user_id)
                return None
            acc = login.pending
            if acc.get("attach"):  # a signed-in account without a face on the device
                if not self.store.account(login.username):  # deleted meanwhile
                    self._delete_face(login.face_user_id)
                    return self._fail(login, "This account no longer exists.")
                self.store.update_account(login.username, face_user_id=login.face_user_id)
                self.store.audit("face_registered", login.username, face_user_id=login.face_user_id,
                                 replaced=acc.get("old_face"), consent=acc["consent"])
                login.pending = None
                login.state, login.message = SIGNED_IN, "Face registered: from now on you sign in with your face."
                return None
            if self.store.account(login.username):  # taken meanwhile: undo the face registration
                self._delete_face(login.face_user_id)
                return self._fail(login, "This user name was taken meanwhile. Start again.")
            self.store.add_account(login.username, acc["password_hash"], login.face_user_id, acc["display_name"])
            self.store.audit("account_created", login.username, face_user_id=login.face_user_id,
                             consent=acc["consent"], ip=login.ip)
            login.pending = None
            return self._sign_in(login, "face registration", "Account created. You are signed in.")
        if decision == "DUPLICATE":
            login.security_fail, login.face_tries = True, int(self.L["face_attempts"])
            return self._fail(login, "This face is already registered on the device, to another account or by an "
                                     "administrator. If it is yours, ask the administrator to link it or delete it.")
        if decision == "IDENTITY_MISMATCH":
            return self._after_failure(login, "The face does not match this account's registered face.")
        if decision == "SPOOF_SUSPECTED":
            login.security_fail = True
            msg = ("The requested head movement was not seen." if signed.get("reason") == "CHALLENGE_FAILED"
                   else "The camera saw a photo, screen or video, not a live face.")
            return self._after_failure(login, msg)
        if decision == "RETRY":
            return self._after_failure(login, "The face could not be registered yet.", hint=signed.get("hint") or "")
        return self._after_failure(login, "The face registration had a technical problem.", tech=True)

    # --- registration and account management ------------------------------------------------
    def register_step(self, username, password, display_name=None, consent=False, ip="?", keep_photo=False):
        """Create account: checks, then the face registration on the Pi; the account exists once it succeeds."""
        username = (username or "").strip().lower()
        display_name = (display_name or "").strip()[:64] or None
        if not self.R.get("enabled", True):
            return 403, {"message": "Registration is closed on this server."}
        if not self._ip_ok(ip):
            return 429, {"message": "Too many attempts from this address. Wait 15 minutes."}
        if not USERNAME.match(username):
            return 400, {"message": "User name: 3-32 characters, lowercase letters, digits, '.', '_' or '-'."}
        if not password or len(password) < 8 or password.lower() == username:
            return 400, {"message": "Password: at least 8 characters, and not your user name."}
        if consent is not True:
            return 400, {"message": "Registering your face needs your consent."}
        with self.lock:
            self._expire()
            taken = self.store.account(username) or any(
                v.username == username and v.purpose == ENROLL and v.pending and v.state != FAILED
                for v in self.logins.values())
            if taken:
                return 409, {"message": "This user name is taken."}
            login = Login(secrets.token_urlsafe(16), username, f"u-{secrets.token_hex(5)}", ip, self.clock(),
                          purpose=ENROLL, pending={"password_hash": S.hash_password(password),
                                                   "display_name": display_name, "consent": "v1",
                                                   "keep_photo": keep_photo is True})
            self.logins[login.id] = login
        self.store.audit("register_started", username, ip=ip, consent=True, photo_consent=keep_photo is True)
        with login.lock:
            self._start_face(login)
        return 200, self.public(login)

    def add_face(self, token):
        s = self.session(token)
        if s is None:
            return 401, {"message": "Sign in first."}
        if not s.get("face_user_id"):
            return 409, {"message": "This account has no registered face."}
        login = Login(secrets.token_urlsafe(16), s["username"], s["face_user_id"], s.get("ip", "?"), self.clock(),
                      purpose=ENROLL, mode="add", session=token)
        with self.lock:
            self.logins[login.id] = login
        with login.lock:
            self._start_face(login)
        return 200, self.public(login)

    def setup_face(self, token, consent=False, keep_photo=False):
        """Register a face for a signed-in account that has none on the device (made by an administrator,
        or its face was deleted on the Pi). Same live registration as Create account, under a new random
        face id; the account points to it only once the signed ENROLLED result verifies."""
        s = self.session(token)
        if s is None:
            return 401, {"message": "Sign in first."}
        if consent is not True:
            return 400, {"message": "Registering your face needs your consent."}
        if s.get("face_user_id"):
            try:
                status, _ = self.pi.user_detail(s["face_user_id"])
            except PiUnavailable:
                return 503, {"message": "The device is not reachable."}
            if status != 404:
                return 409, {"message": "This account already has a face: add a sample instead."}
        login = Login(secrets.token_urlsafe(16), s["username"], f"u-{secrets.token_hex(5)}", s.get("ip", "?"),
                      self.clock(), purpose=ENROLL, session=token,
                      pending={"attach": True, "display_name": s.get("display_name") or s["username"],
                               "consent": "v1", "keep_photo": keep_photo is True,
                               "old_face": s.get("face_user_id")})
        with self.lock:
            self.logins[login.id] = login
        self.store.audit("face_setup_started", s["username"], face_user_id=login.face_user_id)
        with login.lock:
            self._start_face(login)
        return 200, self.public(login)

    def my_face(self, token):
        """The signed-in person's own face data on the Pi: samples and, if kept, their photos."""
        s = self.session(token)
        if s is None:
            return 401, {"message": "Sign in first."}
        if not s.get("face_user_id"):
            return 200, {"face": None}
        try:
            status, body = self.pi.user_detail(s["face_user_id"])
        except PiUnavailable:
            return 503, {"message": "The device is not reachable."}
        if status != 200:
            return status, {"message": body.get("message") or f"device answered {status}"}
        u = body["user"]
        return 200, {"face": {"samples": body["samples"], "photo_consent": bool(u.get("photo_consent")),
                              "registered": u.get("created_at"), "last_login": u.get("last_login_at")}}

    def delete_my_photos(self, token):
        s = self.session(token)
        if s is None:
            return 401, {"message": "Sign in first."}
        if not s.get("face_user_id"):
            return 409, {"message": "This account has no registered face."}
        try:
            status, body = self.pi.set_photo_consent(s["face_user_id"], False)
        except PiUnavailable:
            return 503, {"message": "The device is not reachable. Nothing was deleted."}
        if status != 200:
            return status, {"message": body.get("message") or f"device answered {status}"}
        self.store.audit("photos_deleted", s["username"], by="self")
        return 200, {"message": "Your face photos were deleted. Your face templates stay, so you can still sign in."}

    def change_password(self, token, current, new):
        s = self.session(token)
        if s is None:
            return 401, {"message": "Sign in first."}
        acc = self.store.account(s["username"])
        if not S.check_password(current, acc["password_hash"]):
            self.store.audit("password_change_failed", s["username"])
            return 403, {"message": "The current password is wrong."}
        if not new or len(new) < 8 or new.lower() == s["username"]:
            return 400, {"message": "New password: at least 8 characters, and not your user name."}
        self.store.update_account(s["username"], password_hash=S.hash_password(new))
        self.store.audit("password_changed", s["username"])
        return 200, {"message": "Password changed."}

    def _delete_face(self, face_user_id):
        """True when the Pi no longer holds this face (deleted now, or not there)."""
        try:
            status, _ = self.pi.delete_user(face_user_id)
        except PiUnavailable:
            return False
        return status in (200, 404)

    def delete_account(self, token, password):
        """Right to erasure: the face data on the Pi first, then the account; both or nothing."""
        s = self.session(token)
        if s is None:
            return 401, {"message": "Sign in first."}
        acc = self.store.account(s["username"])
        if not S.check_password(password, acc["password_hash"]):
            self.store.audit("delete_refused", s["username"], reason="wrong password")
            return 403, {"message": "The password is wrong."}
        if acc["face_user_id"] and not self._delete_face(acc["face_user_id"]):
            return 503, {"message": "The face data on the device could not be deleted (device offline or refused). "
                                    "Nothing was deleted; try again later."}
        self.store.delete_account(s["username"])
        self.store.audit("account_deleted", s["username"], face_user_id=acc["face_user_id"])
        with self.lock:
            for k in [k for k, v in self.sessions.items() if v["username"] == s["username"]]:
                del self.sessions[k]
        return 200, {"message": "Your account and your face data were deleted."}

    def retry_face(self, login_id):
        login = self.logins.get(login_id)
        if login is None:
            return 404, {"message": "Unknown or expired login. Start again."}
        with login.lock:
            if login.state != RETRY:
                return 409, {"message": "Nothing to retry."}
            self._start_face(login)
            return 200, self.public(login)

    # --- 4. one-time-code fallback -------------------------------------------------------------
    def _offer_otp(self, login, message):
        if not self.O.get("enabled", True) or login.security_fail:
            return self._fail(login, message)
        login.state, login.message = OTP_OFFERED, message
        self.store.audit("otp_offered", login.username, reason=message)

    def send_otp(self, login_id):
        login = self.logins.get(login_id)
        if login is None:
            return 404, {"message": "Unknown or expired login. Start again."}
        with login.lock:
            if login.state not in (OTP_OFFERED, OTP_SENT):
                return 409, {"message": "A one-time code is not available for this login."}
            code, salt = S.new_otp(int(self.O["digits"])), secrets.token_hex(8)
            login.otp_digest, login.otp_salt = S.otp_digest(code, salt), salt
            login.otp_expires, login.otp_tries = self.clock() + float(self.O["ttl_s"]), 0
            login.state, login.message = OTP_SENT, "Enter the one-time code that was sent to you."
            self._deliver(login.username, code)
            self.store.audit("otp_sent", login.username)
            return 200, self.public(login)

    def _deliver(self, username, code):
        """Prototype delivery (no SMS / e-mail service): the backend console and an outbox file."""
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} one-time code for {username}: {code}"
        print(f"[otp] {line}", flush=True)
        self.outbox.parent.mkdir(parents=True, exist_ok=True)
        with open(self.outbox, "a", encoding="utf-8") as f:
            f.write(line + "\n")

    def verify_otp(self, login_id, code):
        login = self.logins.get(login_id)
        if login is None:
            return 404, {"message": "Unknown or expired login. Start again."}
        with login.lock:
            if login.state != OTP_SENT:
                return 409, {"message": "Request a one-time code first."}
            if self.clock() > login.otp_expires:
                login.state, login.message = OTP_OFFERED, "The code expired. Request a new one."
                return 200, self.public(login)
            login.otp_tries += 1
            if S.otp_digest(str(code or "").strip(), login.otp_salt) == login.otp_digest:
                self._sign_in(login, "one-time code")
                return 200, self.public(login)
            self.store.audit("otp_failed", login.username, tries=login.otp_tries)
            if login.otp_tries >= int(self.O["tries"]):
                self._fail(login, "Too many wrong codes. Start again.")
            else:
                login.message = f"Wrong code ({int(self.O['tries']) - login.otp_tries} tries left)."
            return 200, self.public(login)

    # --- 5. sessions ---------------------------------------------------------------------------
    def _sign_in(self, login, method, message=None):
        token = secrets.token_urlsafe(32)
        with self.lock:
            self.sessions[token] = {"username": login.username, "method": method, "created": self.clock(),
                                    "expires": self.clock() + self.session_s, "result": login.result,
                                    "ip": login.ip}
        login.state, login.session = SIGNED_IN, token
        login.message = message or f"Signed in with password + {method}."
        self.store.audit("signed_in", login.username, method=method, ip=login.ip)

    def session(self, token):
        s = self.sessions.get(token or "")
        if s and s["expires"] > self.clock():
            acc = self.store.account(s["username"]) or {}
            if not acc:  # deleted meanwhile (e.g. by an administrator)
                self.sessions.pop(token, None)
                return None
            return {**s, "display_name": acc.get("display_name") or s["username"],
                    "face_user_id": acc.get("face_user_id"), "role": acc.get("role") or "user"}
        self.sessions.pop(token or "", None)
        return None

    def logout(self, token):
        s = self.sessions.pop(token or "", None)
        if s:
            self.store.audit("signed_out", s["username"])

    def _expire(self):
        now = self.clock()
        for k in [k for k, v in self.logins.items() if now - v.created > 600]:
            del self.logins[k]
        for k in [k for k, v in self.sessions.items() if v["expires"] < now]:
            del self.sessions[k]

    def public(self, login):
        """The login as the page sees it (no nonce, code or session token)."""
        return {"login_id": login.id, "purpose": login.purpose, "mode": login.mode, "state": login.state,
                "message": login.message, "hint": login.hint,
                "face_tries": login.face_tries, "face_attempts": int(self.L["face_attempts"]),
                "can_retry": login.state == RETRY, "can_otp": login.state in (OTP_OFFERED, OTP_SENT),
                "result": login.result, "stream_url": self.pi.stream_url if login.face_user_id else None,
                "locked_for_s": round(max(0.0, login.locked_until - self.clock()), 1)}

    def camera(self):
        """For the sign-in page: the Pi's live view when the Pi runs in camera view (not --privacy)."""
        try:
            s = self.pi.status()
        except PiUnavailable:
            return {"reachable": False, "view": False, "stream_url": None}
        view = s.get("view_mode", "camera" if s.get("preview") else "privacy") == "camera"
        dev = self.store.device() or {}
        keys = ("fps", "detect_ms", "pad_ms", "cpu_temp_c", "throttled", "camera_on", "challenge_enabled",
                "model_version", "recognition", "recognition_model", "config_version", "camera_error")
        return {"reachable": True, "view": view, "stream_url": self.pi.stream_url if view else None,
                "device": {**{k: s.get(k) for k in keys}, "view_mode": "camera" if view else "privacy",
                           "device_id": dev.get("device_id"),
                           "trusted": bool(dev) and dev.get("key_id") == s.get("key_id")}}
