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

    def __init__(self, signer, clock, device_id="asl-pi"):
        self.signer, self.clock, self.device_id = signer, clock, device_id
        self.outcomes, self.requests, self.down, self.start_status = [], [], False, 202
        self.edit = None  # function(signed) -> signed, to simulate tampering

    def start_attempt(self, session_id, nonce, user_id=None):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        self.requests.append({"session_id": session_id, "nonce": nonce, "user_id": user_id})
        return self.start_status, {"attempt_id": f"a{len(self.requests)}", "message": "busy"}

    def result(self, attempt_id):
        if self.down:
            raise PiUnavailable("pi.test: no route")
        req = self.requests[int(attempt_id[1:]) - 1]
        decision, matched = self.outcomes.pop(0) if self.outcomes else ("PASS", True)
        ts = dt.datetime.fromtimestamp(self.clock(), dt.timezone.utc).isoformat(timespec="seconds")
        res = {"attempt_id": attempt_id, "purpose": "login", "decision": decision, "score_live": 0.97,
               "threshold": 0.5, "reason": None, "hint": "", "duration_ms": 1200.0, "timestamp": ts,
               "device_id": self.device_id, "model_version": "minifasnet@0.1.0",
               "session_id": req["session_id"], "nonce": req["nonce"],
               "identity": {"mode": "verify", "claimed_user": req["user_id"],
                            "user_id": req["user_id"] if matched else None, "score": 0.71, "threshold": 0.363}}
        signed = self.signer.sign(res)
        return 200, (self.edit(signed) if self.edit else signed)

    def status(self):
        return {"hint": "Hold still", "attempt_valid": 5, "attempt_needed": 12, "camera_on": True, "challenge": None}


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
    _, signed = (pi.requests.append({"session_id": "s", "nonce": "n", "user_id": "s01"}), pi.result("a1"))[1]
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
