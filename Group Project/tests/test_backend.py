"""Backend login flow tests with a fake Pi that signs results with a real device key (no network)."""

import datetime as dt
from pathlib import Path

import pytest
import yaml

from src.backend import security as S
from src.backend import service as SV
from src.backend.pi_client import PiUnavailable
from src.backend.store import BackendStore
from src.edge.signing import DeviceSigner

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs" / "backend_config.yaml").read_text())


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        return self.t


class FakePi:
    """Answers like src/edge/app.py: start_attempt -> 202, result -> signed dict."""

    stream_url = "http://pi.test/stream.mjpg"
    url = "http://pi.test"

    def __init__(self, signer, clock, device_id="asl-pi"):
        self.signer, self.clock, self.device_id = signer, clock, device_id
        self.outcomes, self.requests, self.down, self.start_status = [], [], False, 202
        self.edit = None  # function(signed) -> signed, to simulate tampering
        self.faces, self.deleted, self.delete_status = set(), [], 200
        self.users = {}  # what the Pi stores: {face id: {display_name, templates, photo_consent, photos}}
        self.locks = {}  # face id -> seconds the device lockout still runs
        self.lockout = None  # dict added to the next signed login result, like src/edge/app.py
        self.view_mode = "camera"

    def start_attempt(self, session_id, nonce, user_id=None):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        if self.locks.get(user_id, 0) > 0:
            return 423, {"message": f"Too many failed attempts - locked for {int(self.locks[user_id])} s.",
                         "locked_for_s": self.locks[user_id]}
        self.requests.append({"session_id": session_id, "nonce": nonce, "user_id": user_id, "purpose": "login"})
        return self.start_status, {"attempt_id": f"a{len(self.requests)}", "message": "busy"}

    def start_register(self, session_id, nonce, user_id, display_name=None, mode="new", keep_photo=False):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        self.requests.append({"session_id": session_id, "nonce": nonce, "user_id": user_id, "purpose": "enroll",
                              "mode": mode, "display_name": display_name, "keep_photo": keep_photo})
        return self.start_status, {"attempt_id": f"a{len(self.requests)}", "message": "refused"}

    def delete_user(self, user_id):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        self.deleted.append(user_id)
        self.users.pop(user_id, None)
        return self.delete_status, {}

    def add_face(self, uid, name, n=1, photos=False):
        self.users[uid] = {"display_name": name, "templates": [f"t{uid}{i}" for i in range(n)],
                           "photo_consent": photos, "photos": {f"t{uid}{i}": "data:image/jpeg;base64,AA" for i in range(n)}
                           if photos else {}}

    def _up(self):
        if self.down:
            raise PiUnavailable("pi.test: no route")

    def list_users(self):
        self._up()
        return 200, {"users": [{"user_id": k, "display_name": u["display_name"], "templates": len(u["templates"]),
                                "photo_consent": int(u["photo_consent"]), "created_at": "t", "last_login_at": None,
                                "locked_for_s": self.locks.get(k, 0)}
                               for k, u in self.users.items()]}

    def user_detail(self, uid):
        self._up()
        u = self.users.get(uid)
        if u is None:
            return 404, {"message": "not registered"}
        return 200, {"user": {"user_id": uid, "display_name": u["display_name"], "photo_consent": int(u["photo_consent"]),
                              "templates": len(u["templates"])},
                     "samples": [{"template_id": t, "created_at": "t", "quality": {}, "photo": u["photos"].get(t)}
                                 for t in u["templates"]], "events": [],
                     "lock": {"locked_for_s": self.locks.get(uid, 0), "failures": 0, "retry_limit": 3}}

    def unlock_user(self, uid):
        self._up()
        if uid not in self.users:
            return 404, {"message": "not registered"}
        return 200, {"unlocked": uid, "was_locked": self.locks.pop(uid, 0) > 0}

    def delete_sample(self, uid, tid):
        self._up()
        u = self.users.get(uid)
        if u is None or tid not in u["templates"]:
            return 404, {"message": "no such sample"}
        if len(u["templates"]) == 1:
            return 409, {"message": "only sample"}
        u["templates"].remove(tid)
        u["photos"].pop(tid, None)
        return 200, {"deleted": tid}

    def set_photo_consent(self, uid, consent):
        self._up()
        if uid not in self.users:
            return 404, {"message": "not registered"}
        self.users[uid]["photo_consent"] = consent
        if not consent:
            self.users[uid]["photos"] = {}
        return 200, {"updated": uid}

    def rename_user(self, uid, name):
        self._up()
        if uid not in self.users:
            return 404, {"message": "not registered"}
        self.users[uid]["display_name"] = name
        return 200, {"updated": uid}

    def result(self, attempt_id):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        req = self.requests[int(attempt_id[1:]) - 1]
        default = ("ENROLLED", True) if req["purpose"] == "enroll" else ("PASS", True)
        decision, matched = self.outcomes.pop(0) if self.outcomes else default
        ts = dt.datetime.fromtimestamp(self.clock(), dt.timezone.utc).isoformat(timespec="seconds")
        res = {"attempt_id": attempt_id, "purpose": req["purpose"], "decision": decision, "score_live": 0.97,
               "threshold": 0.5, "reason": None, "hint": "", "duration_ms": 1200.0, "timestamp": ts,
               "device_id": self.device_id, "model_version": "minifasnet@0.1.0",
               "session_id": req["session_id"], "nonce": req["nonce"],
               "identity": {"mode": "verify", "claimed_user": req["user_id"],
                            "user_id": req["user_id"] if matched else None, "score": 0.71, "threshold": 0.363}}
        if req["purpose"] == "login" and self.lockout is not None:
            res["lockout"] = self.lockout
        if req["purpose"] == "enroll":
            res["identity"] = {"mode": req["mode"], "user_id": req["user_id"], "template_id": 1}
            if decision == "ENROLLED":
                self.faces.add(req["user_id"])
                uid = req["user_id"]
                if req["mode"] == "new":
                    self.add_face(uid, req["display_name"], 1, req.get("keep_photo", False))
                elif uid in self.users:
                    t = f"t{uid}{len(self.users[uid]['templates'])}"
                    self.users[uid]["templates"].append(t)
                    if self.users[uid]["photo_consent"]:
                        self.users[uid]["photos"][t] = "data:image/jpeg;base64,AA"
        signed = self.signer.sign(res)
        return 200, (self.edit(signed) if self.edit else signed)

    def status(self):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        return {"hint": "Hold still", "attempt_valid": 5, "attempt_needed": 12, "camera_on": True, "challenge": None,
                "view_mode": self.view_mode}


@pytest.fixture
def env(tmp_path):
    clock = Clock()
    signer = DeviceSigner(tmp_path / "keys")
    store = BackendStore(tmp_path / "b.db")
    store.trust_device("asl-pi", signer.key_id, signer.public_b64, "http://pi.test")
    store.add_account("phu", S.hash_password("correct horse"), face_user_id="s01", display_name="Phu")
    store.add_account("nofaceuser", S.hash_password("correct horse"))
    pi = FakePi(signer, clock)
    svc = SV.LoginService(CFG, store, pi, clock=clock, root=tmp_path)
    return svc, pi, store, clock, tmp_path


def login(svc, user="phu", pw="correct horse"):
    status, body = svc.password_step(user, pw, ip="10.0.0.2")
    return status, body


def test_password_hashing():
    h = S.hash_password("correct horse")
    assert h.startswith("scrypt$") and S.check_password("correct horse", h)
    assert not S.check_password("wrong horse", h) and not S.check_password("x", "garbage")
    with pytest.raises(ValueError):
        S.hash_password("short")


def test_password_then_face_signs_in(env):
    svc, pi, store, clock, _ = env
    status, body = login(svc)
    assert status == 200 and body["state"] == SV.FACE_PENDING and body["stream_url"]
    assert pi.requests[0]["user_id"] == "s01" and pi.requests[0]["session_id"] == body["login_id"]
    status, body = svc.poll(body["login_id"])
    assert body["state"] == SV.SIGNED_IN and body["result"]["decision"] == "PASS"
    token = svc.logins[body["login_id"]].session
    s = svc.session(token)
    assert s["username"] == "phu" and s["method"] == "face" and s["display_name"] == "Phu"
    assert "nonce" not in str(body) or pi.requests[0]["nonce"] not in str(body)  # never sent to the page
    events = [e["event"] for e in store.audit_log("phu")]
    assert {"password_ok", "face_started", "face_result", "signed_in"} <= set(events)


def test_wrong_password_and_lockout(env):
    svc, *_ = env
    for _ in range(4):
        assert login(svc, pw="nope nope")[0] == 401
    assert login(svc, user="ghost")[0] == 401  # same answer for an unknown user
    assert login(svc, pw="nope nope")[0] == 401  # 5th wrong -> locked
    assert login(svc)[0] == 423


def test_spoof_allows_retry_but_never_the_fallback(env):
    svc, pi, *_ = env
    pi.outcomes = [("SPOOF_SUSPECTED", False)] * 3
    _, body = login(svc)
    lid = body["login_id"]
    for i in range(3):
        _, body = svc.poll(lid)
        if i < 2:
            assert body["state"] == SV.RETRY and "photo" in body["message"]
            assert svc.retry_face(lid)[0] == 200
    assert body["state"] == SV.FAILED and not body["can_otp"]
    assert svc.send_otp(lid)[0] == 409


def test_no_match_fails(env):
    svc, pi, *_ = env
    pi.outcomes = [("PASS", False), ("PASS", False), ("PASS", False)]  # PASS but the matched face is not s01
    _, body = login(svc)
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.FAILED and "could not be verified" in body["message"]


def test_technical_failures_lead_to_the_one_time_code(env):
    svc, pi, store, clock, tmp = env
    pi.outcomes = [("TECH_FAILURE", False), ("RETRY", False), ("TECH_FAILURE", False)]
    _, body = login(svc)
    lid = body["login_id"]
    for _ in range(2):
        assert svc.poll(lid)[1]["state"] == SV.RETRY
        svc.retry_face(lid)
    _, body = svc.poll(lid)
    assert body["state"] == SV.OTP_OFFERED and body["can_otp"]
    assert svc.send_otp(lid)[1]["state"] == SV.OTP_SENT
    code = (tmp / CFG["otp"]["outbox"]).read_text().strip().split()[-1]
    assert svc.verify_otp(lid, "000000" if code != "000000" else "111111")[1]["state"] == SV.OTP_SENT
    _, body = svc.verify_otp(lid, code)
    assert body["state"] == SV.SIGNED_IN and "one-time code" in body["message"]


def test_device_down_goes_to_the_one_time_code(env):
    svc, pi, *_ = env
    pi.down = True
    _, body = login(svc)
    assert body["state"] == SV.RETRY and "not reachable" in body["message"]
    svc.retry_face(body["login_id"])
    _, body = svc.retry_face(body["login_id"])
    assert body["state"] == SV.OTP_OFFERED


def test_account_without_face_goes_straight_to_the_code(env):
    svc, *_ = env
    _, body = login(svc, user="nofaceuser")
    assert body["state"] == SV.OTP_OFFERED and body["stream_url"] is None


@pytest.mark.parametrize("edit, problem", [
    (lambda r: dict(r), None),  # untouched copy: still verifies
    (lambda r: {**r, "identity": {**r["identity"], "score": 0.99}}, "signature"),
    (lambda r: {**r, "score_live": 0.12}, "signature"),
    (lambda r: {**r, "nonce": "other"}, "signature"),
    (lambda r: {**r, "device_id": "evil-pi"}, "device"),
])
def test_edited_results_are_rejected(env, edit, problem):
    svc, pi, store, clock, _ = env
    pi.edit = edit
    _, body = login(svc)
    _, body = svc.poll(body["login_id"])
    if problem is None:
        assert body["state"] == SV.SIGNED_IN
    else:
        assert body["state"] == SV.FAILED and not body["can_otp"]
        rejected = [e for e in store.audit_log("phu") if e["event"] == "result_rejected"]
        assert rejected and problem in rejected[0]["detail"]


def test_replayed_result_is_rejected(env):
    svc, pi, store, clock, _ = env
    _, body = login(svc)
    lid = body["login_id"]
    status, signed = pi.result("a1")
    assert svc.poll(lid)[1]["state"] == SV.SIGNED_IN
    login2 = svc.logins[login(svc)[1]["login_id"]]  # a new login, then the old signed PASS is replayed
    problems = S.check_result(signed, store.device(), login2.id, login2.nonce, login2.issued_at, "s01", clock())
    assert any("session_id" in p for p in problems) and any("nonce" in p for p in problems)
    assert not store.use_nonce(signed["nonce"])  # and its nonce is already spent


def test_expired_nonce_and_clock_skew(env):
    svc, pi, store, clock, _ = env
    _, signed = (pi.requests.append({"session_id": "s", "nonce": "n", "user_id": "s01", "purpose": "login"}),
                 pi.result("a1"))[1]
    dev = store.device()
    assert S.check_result(signed, dev, "s", "n", clock() - 10, "s01", clock()) == []
    assert any("expired" in p for p in S.check_result(signed, dev, "s", "n", clock() - 500, "s01", clock()))
    assert any("timestamp" in p for p in S.check_result(signed, dev, "s", "n", clock(), "s01", clock() + 1000))


def test_slow_device_times_out(env):
    svc, pi, store, clock, _ = env
    pi.result = lambda aid: (202, {"message": "running"})
    _, body = login(svc)
    clock.t += CFG["login"]["face_wait_s"] + 1
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.RETRY and "too long" in body["message"]


def test_session_expiry_and_logout(env):
    svc, pi, store, clock, _ = env
    _, body = login(svc)
    svc.poll(body["login_id"])
    token = svc.logins[body["login_id"]].session
    assert svc.session(token)
    svc.logout(token)
    assert svc.session(token) is None
    _, body = login(svc)
    svc.poll(body["login_id"])
    token = svc.logins[body["login_id"]].session
    clock.t += CFG["session"]["minutes"] * 60 + 1
    assert svc.session(token) is None


# --- registration and account management -------------------------------------------------------
def register(svc, user="newbie", pw="good password", consent=True):
    return svc.register_step(user, pw, "New Person", consent, ip="10.0.0.3")


def test_register_creates_the_account_after_the_face_is_registered(env):
    svc, pi, store, clock, _ = env
    status, body = register(svc)
    assert status == 200 and body["purpose"] == "enroll" and body["state"] == SV.FACE_PENDING
    req = pi.requests[-1]
    assert req["purpose"] == "enroll" and req["user_id"].startswith("u-") and "newbie" not in req["user_id"]
    assert req["display_name"] == "New Person"  # shown in the Pi's people list
    assert store.account("newbie") is None  # not before the face is registered
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.SIGNED_IN
    acc = store.account("newbie")
    assert acc["face_user_id"] == req["user_id"] and acc["display_name"] == "New Person"
    assert S.check_password("good password", acc["password_hash"])
    # and the new account can log in with password + face
    _, body = login(svc, "newbie", "good password")
    assert svc.poll(body["login_id"])[1]["state"] == SV.SIGNED_IN


@pytest.mark.parametrize("kwargs, code", [
    ({"user": "Ab"}, 400), ({"user": "bad name!"}, 400), ({"pw": "short"}, 400), ({"pw": "newbie12", "user": "newbie12"}, 400),
    ({"consent": False}, 400), ({"user": "phu"}, 409)])
def test_register_rejects_bad_input(env, kwargs, code):
    svc, *_ = env
    assert register(svc, **kwargs)[0] == code


def test_register_spoof_and_duplicate_never_create_an_account(env):
    svc, pi, store, *_ = env
    pi.outcomes = [("SPOOF_SUSPECTED", False)] * 3
    _, body = register(svc)
    lid = body["login_id"]
    for _ in range(2):
        assert svc.poll(lid)[1]["state"] == SV.RETRY
        svc.retry_face(lid)
    _, body = svc.poll(lid)
    assert body["state"] == SV.FAILED and not body["can_otp"] and store.account("newbie") is None
    pi.outcomes = [("DUPLICATE", False)]
    _, body = register(svc, user="other")
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.FAILED and "already registered" in body["message"] and store.account("other") is None


def test_register_needs_the_device(env):
    svc, pi, store, *_ = env
    pi.down = True
    _, body = register(svc)
    for _ in range(2):
        body = svc.retry_face(body["login_id"])[1]
    assert body["state"] == SV.FAILED and not body["can_otp"]


def signed_in(svc, user="phu", pw="correct horse"):
    _, body = login(svc, user, pw)
    svc.poll(body["login_id"])
    return svc.logins[body["login_id"]].session


def test_add_face_sample_keeps_the_session(env):
    svc, pi, store, *_ = env
    token = signed_in(svc)
    status, body = svc.add_face(token)
    assert status == 200 and pi.requests[-1]["mode"] == "add" and pi.requests[-1]["user_id"] == "s01"
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.SIGNED_IN and "sample added" in body["message"]
    assert svc.logins[body["login_id"]].session == token and svc.session(token)
    assert svc.add_face("not-a-session")[0] == 401


def test_change_password(env):
    svc, pi, store, *_ = env
    token = signed_in(svc)
    assert svc.change_password(token, "wrong one", "brand new pw")[0] == 403
    assert svc.change_password(token, "correct horse", "short")[0] == 400
    assert svc.change_password(token, "correct horse", "brand new pw")[0] == 200
    assert login(svc, pw="correct horse")[0] == 401 and login(svc, pw="brand new pw")[0] == 200


def test_delete_account_deletes_the_face_first(env):
    svc, pi, store, *_ = env
    token = signed_in(svc)
    assert svc.delete_account(token, "wrong one")[0] == 403 and store.account("phu")
    pi.down = True  # device offline: nothing is deleted
    assert svc.delete_account(token, "correct horse")[0] == 503 and store.account("phu")
    pi.down = False
    assert svc.delete_account(token, "correct horse")[0] == 200
    assert pi.deleted == ["s01"] and store.account("phu") is None and svc.session(token) is None


def test_registration_result_must_be_for_the_requested_face(env):
    svc, pi, store, clock, _ = env
    pi.edit = None
    _, body = register(svc)
    login_obj = svc.logins[body["login_id"]]
    _, signed = pi.result(login_obj.attempt_id)
    problems = S.check_result(signed, store.device(), login_obj.id, login_obj.nonce, login_obj.issued_at,
                              "u-someoneelse", clock(), purpose="enroll")
    assert any("face id" in p for p in problems)
    problems = S.check_result(signed, store.device(), login_obj.id, login_obj.nonce, login_obj.issued_at,
                              login_obj.face_user_id, clock(), purpose="login")
    assert any("purpose" in p for p in problems)


# --- photos and the admin console ----------------------------------------------------------------
from src.backend.console import AdminConsole  # noqa: E402


def test_photo_consent_is_passed_to_the_pi_and_shown_to_the_owner(env):
    svc, pi, store, *_ = env
    _, body = svc.register_step("newbie", "good password", "New Person", True, ip="x", keep_photo=True)
    assert pi.requests[-1]["keep_photo"] is True
    svc.poll(body["login_id"])
    token = svc.logins[body["login_id"]].session
    status, mine = svc.my_face(token)
    assert status == 200 and mine["face"]["photo_consent"] and mine["face"]["samples"][0]["photo"]
    assert svc.delete_my_photos(token)[0] == 200
    face = svc.my_face(token)[1]["face"]
    assert not face["photo_consent"] and face["samples"][0]["photo"] is None and len(face["samples"]) == 1
    _, body = svc.register_step("other", "good password", None, True, ip="x")
    assert pi.requests[-1]["keep_photo"] is False


def admin_env(env):
    svc, pi, store, clock, _ = env
    store.update_account("phu", role="admin")
    pi.add_face("s01", "Phu", 2, photos=True)
    pi.add_face("orphan1", "Registered on the Pi", 1, photos=True)
    store.add_account("linh", S.hash_password("linh password"), "u-linh", "Linh")
    pi.add_face("u-linh", "Linh", 1)
    return AdminConsole(svc), signed_in(svc), svc, pi, store


def test_only_admins_open_the_console(env):
    console, token, svc, pi, store = admin_env(env)
    assert console.overview("no-session")[0] == 401
    _, body = login(svc, "linh", "linh password")
    pi_req = svc.logins[body["login_id"]]
    svc.poll(pi_req.id)
    assert console.overview(pi_req.session)[0] == 403
    status, ov = console.overview(token)
    assert status == 200 and ov["counts"] == {"accounts": 3, "admins": 1, "faces": 3, "unlinked": 1, "locked": 0,
                                               "face_locked": 0, "photos": 2}
    assert [f["user_id"] for f in ov["unlinked"]] == ["orphan1"]
    phu = next(a for a in ov["accounts"] if a["username"] == "phu")
    assert phu["face"]["templates"] == 2 and phu["last_sign_in"] and "password_hash" not in str(ov)


def test_admin_sees_photos_and_every_view_is_audited(env):
    console, token, svc, pi, store = admin_env(env)
    status, face = console.face(token, "s01")
    assert status == 200 and all(x["photo"] for x in face["samples"])
    viewed = [e for e in store.audit_log(None, 5) if e["event"] == "admin_viewed_face"]
    assert viewed and '"by": "phu"' in viewed[0]["detail"]


def test_admin_account_actions(env):
    console, token, svc, pi, store = admin_env(env)
    store.update_account("linh", locked_until=clock_far(), failed_passwords=5)
    assert console.unlock(token, "linh")[0] == 200 and store.account("linh")["locked_until"] == 0
    assert console.set_role(token, "phu", "user")[0] == 409  # not your own role
    assert console.set_role(token, "linh", "boss")[0] == 400
    assert console.set_role(token, "linh", "admin")[0] == 200 and store.account("linh")["role"] == "admin"
    assert console.reset_password(token, "linh", "short")[0] == 400
    assert console.reset_password(token, "linh", "temporary pw 1")[0] == 200
    assert login(svc, "linh", "temporary pw 1")[0] == 200
    assert console.delete_account(token, "phu")[0] == 409  # not yourself
    assert console.delete_account(token, "linh")[0] == 200
    assert store.account("linh") is None and "u-linh" not in pi.users


def clock_far():
    return 4_000_000_000.0


def test_admin_face_actions(env):
    console, token, svc, pi, store = admin_env(env)
    assert console.delete_sample(token, "s01", "ts011")[0] == 200 and pi.users["s01"]["templates"] == ["ts010"]
    assert console.delete_sample(token, "s01", "ts010")[0] == 409  # the only one left
    assert console.delete_photos(token, "s01")[0] == 200 and pi.users["s01"]["photos"] == {}
    assert console.delete_face(token, "s01")[0] == 409  # belongs to an account
    assert console.link_face(token, "orphan1", "phu", "some password")[0] == 409  # user name taken
    assert console.link_face(token, "orphan1", "ann", "short")[0] == 400
    assert console.link_face(token, "nope", "ann", "ann password")[0] == 404
    status, _ = console.link_face(token, "orphan1", "ann", "ann password", "Ann")
    assert status == 200 and store.account("ann")["face_user_id"] == "orphan1" and pi.users["orphan1"]["display_name"] == "Ann"
    assert console.link_face(token, "orphan1", "ann2", "ann password")[0] == 409  # already linked
    pi.add_face("orphan2", "X", 1)
    assert console.delete_face(token, "orphan2")[0] == 200 and "orphan2" not in pi.users
    events = {e["event"] for e in store.audit_log(None, 50)}
    assert {"admin_deleted_sample", "admin_deleted_photos", "admin_linked_face", "admin_deleted_face"} <= events


def test_admin_overview_when_the_device_is_offline(env):
    console, token, svc, pi, store = admin_env(env)
    pi.down = True
    status, ov = console.overview(token)
    assert status == 200 and ov["device"]["reachable"] is False and ov["device"]["faces_error"]
    assert ov["counts"]["accounts"] == 3 and ov["unlinked"] == []


def test_deleted_account_session_ends(env):
    console, token, svc, pi, store = admin_env(env)
    _, body = login(svc, "linh", "linh password")
    svc.poll(body["login_id"])
    linh_token = svc.logins[body["login_id"]].session
    assert svc.session(linh_token)
    console.delete_account(token, "linh")
    assert svc.session(linh_token) is None


# --- device lockout, hints and the live view on the sign-in page ------------------------------------
def test_device_lock_counts_down_and_has_no_fallback(env):
    svc, pi, store, clock, _ = env
    pi.locks["s01"] = 110.0
    _, body = login(svc)
    assert body["state"] == SV.FAILED and body["locked_for_s"] == 110 and not body["can_otp"]
    assert "administrator" in body["hint"]
    clock.t += 50
    assert svc.poll(body["login_id"])[1]["locked_for_s"] == 60
    assert svc.send_otp(body["login_id"])[0] == 409


def test_the_rejection_that_locks_ends_the_login_at_once(env):
    svc, pi, *_ = env
    pi.outcomes = [("SPOOF_SUSPECTED", False)]
    pi.lockout = {"failures": 0, "retry_limit": 3, "lockout_minutes": 5, "locked_for_s": 300.0}
    _, body = login(svc)
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.FAILED and body["locked_for_s"] == 300 and not body["can_retry"]


def test_failures_explain_what_to_do(env):
    svc, pi, *_ = env
    pi.outcomes = [("SPOOF_SUSPECTED", False), ("RETRY", False)]
    pi.lockout = {"failures": 1, "retry_limit": 3, "lockout_minutes": 5, "locked_for_s": 0}
    _, body = login(svc)
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.RETRY and "face the light" in body["hint"]
    assert "2 more rejected checks" in body["hint"] and body["result"]["score_live"] == 0.97
    svc.retry_face(body["login_id"])
    _, body = svc.poll(body["login_id"])
    assert body["state"] == SV.RETRY and "did not count" in body["hint"]


def test_admin_unlocks_a_face_on_the_device(env):
    console, token, svc, pi, store = admin_env(env)
    pi.locks["u-linh"] = 200.0
    _, ov = console.overview(token)
    linh = next(a for a in ov["accounts"] if a["username"] == "linh")
    assert ov["counts"]["face_locked"] == 1 and linh["face_locked"] and linh["face_locked_for_s"] == 200
    assert console.face(token, "u-linh")[1]["lock"]["locked_for_s"] == 200
    status, body = console.unlock_face(token, "u-linh")
    assert status == 200 and "unlocked" in body["message"] and "u-linh" not in pi.locks
    ev = next(e for e in store.audit_log(None, 5) if e["event"] == "admin_unlocked_face")
    assert ev["username"] == "linh" and '"by": "phu"' in ev["detail"]
    assert console.unlock_face(token, "nope")[0] == 404
    pi.down = True
    assert console.unlock_face(token, "u-linh")[0] == 503
    _, body = login(svc, "linh", "linh password")  # an ordinary user cannot
    assert console.unlock_face(svc.logins[body["login_id"]].session, "u-linh")[0] == 401


def test_sign_in_page_gets_the_live_view_only_in_camera_mode(env):
    svc, pi, *_ = env
    cam = svc.camera()
    assert cam["reachable"] and cam["view"] and cam["stream_url"] == pi.stream_url
    pi.view_mode = "privacy"
    assert svc.camera()["stream_url"] is None
    pi.down = True
    assert svc.camera()["reachable"] is False


# --- accounts without a face: register one when signed in, or an administrator links one ----------
def test_account_without_face_registers_one_after_the_code(env):
    svc, pi, store, clock, tmp = env
    _, body = login(svc, "nofaceuser")
    assert body["state"] == SV.OTP_OFFERED and "Register my face" in body["hint"]
    lid = body["login_id"]
    svc.send_otp(lid)
    _, body = svc.verify_otp(lid, (tmp / CFG["otp"]["outbox"]).read_text().strip().split()[-1])
    assert body["state"] == SV.SIGNED_IN
    token = svc.logins[lid].session
    assert svc.setup_face(token, consent=False)[0] == 400
    status, body = svc.setup_face(token, consent=True, keep_photo=True)
    assert status == 200 and pi.requests[-1]["mode"] == "new" and pi.requests[-1]["keep_photo"] is True
    _, body = svc.poll(body["login_id"])
    face = store.account("nofaceuser")["face_user_id"]
    assert body["state"] == SV.SIGNED_IN and face and face.startswith("u-") and face in pi.users
    assert svc.setup_face(token, consent=True)[0] == 409  # has a face now: add a sample instead
    assert "face_registered" in {e["event"] for e in store.audit_log("nofaceuser")}


def test_a_face_missing_on_the_device_can_be_registered_again(env):
    svc, pi, store, *_ = env
    token = signed_in(svc)
    pi.add_face("s01", "Phu")
    assert svc.setup_face(token, consent=True)[0] == 409  # the face is on the device
    del pi.users["s01"]  # gone from the device (deleted on the Pi)
    status, body = svc.setup_face(token, consent=True)
    assert status == 200
    svc.poll(body["login_id"])
    assert store.account("phu")["face_user_id"] != "s01"


def test_admin_links_a_pi_face_to_an_existing_account(env):
    console, token, svc, pi, store = admin_env(env)
    assert console.attach_face(token, "orphan1", "phu")[0] == 409  # phu has a face on the device
    assert console.attach_face(token, "orphan1", "ghost")[0] == 404
    assert console.attach_face(token, "s01", "nofaceuser")[0] == 409  # belongs to phu
    status, _ = console.attach_face(token, "orphan1", "nofaceuser")
    assert status == 200 and store.account("nofaceuser")["face_user_id"] == "orphan1"
    assert "admin_attached_face" in {e["event"] for e in store.audit_log(None, 10)}


def test_sign_in_page_gets_the_device_figures(env):
    svc, pi, *_ = env
    d = svc.camera()["device"]
    assert d["view_mode"] == "camera" and d["device_id"] == "asl-pi" and "fps" in d


def test_web_links_prefer_hostname_then_ip():
    from src.backend.app import web_links
    assert web_links("0.0.0.0", 8080, hostname="asl-pi", ip="172.20.10.2") == [
        "http://asl-pi.local:8080", "http://172.20.10.2:8080", "http://localhost:8080"]
    assert web_links("127.0.0.1", 9000) == ["http://127.0.0.1:9000"]


def test_admin_cli_renames_an_account(tmp_path):
    import yaml

    from src.backend import admin
    from src.backend.store import BackendStore
    cfg = yaml.safe_load(open(admin.DEFAULT_CONFIG))
    cfg["storage"]["db"] = str(tmp_path / "b.db")
    conf = tmp_path / "c.yaml"
    conf.write_text(yaml.safe_dump(cfg))
    store = BackendStore(tmp_path / "b.db")
    store.add_account("phu", "hash", "u-1", "Phu")
    store.update_account("phu", role="admin")
    store.audit("signed_in", "phu")
    store.add_account("other", "hash")
    assert admin.main(["--config", str(conf), "rename", "phu", "admin"]) == 0
    store = BackendStore(tmp_path / "b.db")
    acc = store.account("admin")
    assert store.account("phu") is None
    assert (acc["role"], acc["face_user_id"], acc["password_hash"]) == ("admin", "u-1", "hash")
    assert {e["event"] for e in store.audit_log("admin")} >= {"signed_in", "account_renamed"}
    for bad in (["admin", "other"], ["nobody", "x1y"], ["admin", "A!"]):
        with pytest.raises(SystemExit):
            admin.main(["--config", str(conf), "rename", *bad])
