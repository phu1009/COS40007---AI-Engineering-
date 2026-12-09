"""Registration and face matching without camera or model files (fake embedder, temp user store)."""

import os
import stat

import numpy as np
import pytest

from src.edge import decision as D
from src.edge import identity as I
from src.edge.recognition import (TEMPLATE_112, FaceSample, best_score, head_pose, identify, make_probe, normalize,
                                  select_samples, similarity_transform)
from src.edge.users import UserStore, valid_user_id

CFG = {
    "decision": {"threshold": 0.5},
    "recognition": {"model": {"name": "fake-model"}, "match_threshold": 0.4, "identify_margin": 0.05,
                    "samples": 3, "min_samples": 2, "min_consistency": 0.5},
    "enrollment": {"samples": 5, "min_samples": 3, "max_templates_per_user": 2, "consent_version": "consent-test"},
}


def unit(seed, dim=128):
    return normalize(np.random.default_rng(seed).normal(size=dim))


def near(v, seed, noise=0.15):
    """Another 'photo' of the same person: v plus a little noise (cosine ~0.98)."""
    return normalize(v + noise * normalize(np.random.default_rng(seed).normal(size=v.shape)))


class FakeEmbedder:
    def __init__(self):
        self.queue, self.calls = [], 0

    def embed(self, crops):
        self.calls += 1
        out, self.queue = self.queue[:len(crops)], self.queue[len(crops):]
        assert len(out) == len(crops), "test did not queue enough embeddings"
        return normalize(np.stack(out))


def samples(n, p_live=0.9):
    roi = np.zeros((160, 160, 3), np.uint8)
    return [FaceSample(roi, TEMPLATE_112 + 20, sharpness=20 + i, p_live=p_live) for i in range(n)]


def live_result(decision=D.PASS):
    return {"attempt_id": "a1", "decision": decision, "score_live": 0.9, "reason": None, "error_code": None,
            "hint": "", "predicted_class": "bona_fide", "purpose": "login", "identity": None}


@pytest.fixture
def svc(tmp_path):
    store = UserStore(tmp_path / "userdata" / "users.db", tmp_path / "keys" / "template_key.bin")
    return I.IdentityService(CFG, store, FakeEmbedder(), aligner=lambda sample: sample.roi[:112, :112])


def enroll(svc, user_id, vec, mode="new", seed=0):
    svc.embedder.queue = [near(vec, seed + i) for i in range(5)]
    req = I.IdentityRequest(I.ENROLL, user_id=user_id, display_name=user_id.title(), mode=mode)
    assert svc.check_request(req) is None
    return svc.finish(req, live_result(), samples(6))


# --- recognition maths -------------------------------------------------------------------------
def test_similarity_transform_recovers_rotation_scale_shift():
    a = np.radians(12)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    src = (TEMPLATE_112 @ rot.T) * 2.5 + [300, 120]  # the same face, rotated, larger, elsewhere
    m = similarity_transform(src)
    back = src @ m[:, :2].T + m[:, 2]
    assert np.allclose(back, TEMPLATE_112, atol=1e-6)


def test_probe_consistency_and_identify_margin():
    alice, bob = unit(1), unit(2)
    p = make_probe([near(alice, 10), near(alice, 11), near(alice, 12)])
    assert p.consistency > 0.9 and p.samples == 3
    assert make_probe([alice, bob]).consistency < 0.3  # two people in one attempt
    assert make_probe([unit(4), unit(5), unit(6)]).consistency < 0.3  # three people: not ~0.58
    gallery = {"alice": alice[None], "bob": bob[None]}
    assert identify(p.vector, gallery, 0.4, 0.05)[0] == "alice"
    assert identify(unit(3), gallery, 0.4, 0.05)[0] is None  # a stranger
    twin = normalize(alice + bob)  # equally close to both users -> ambiguous, nobody is returned
    assert identify(twin, gallery, 0.4, 0.05)[0] is None
    assert best_score(alice, np.zeros((0, 0))) == -1.0


def test_select_samples_uses_only_frames_that_scored_live():
    s = samples(4)
    s[3].p_live = 0.1  # e.g. a photo held up for one frame; it is also the sharpest frame
    chosen = select_samples(s, 3, 0.5)
    assert len(chosen) == 3 and all(c.p_live >= 0.5 for c in chosen)
    assert [c.sharpness for c in chosen] == [22, 21, 20]


def test_head_pose_frontal_turned_and_tilted():
    lm = TEMPLATE_112.copy()
    yaw, roll = head_pose(lm)
    assert abs(yaw) < 0.05 and abs(roll) < 1
    turned = lm.copy()
    turned[2, 0] += 0.4 * (lm[1, 0] - lm[0, 0])  # nose moved sideways by 0.4 eye distances
    assert head_pose(turned)[0] > 0.3
    a = np.radians(25)
    tilted = lm @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T
    yaw_t, roll_t = head_pose(tilted)
    assert abs(roll_t - 25) < 1 and abs(yaw_t) < 0.05  # roll is removed before measuring yaw


def test_user_id_rules():
    assert valid_user_id("s105027282") and valid_user_id("phu.nguyen-1")
    for bad in ("ab", "-abc", "a b c", "x" * 33, "<script>", None, 5):
        assert not valid_user_id(bad)


# --- encrypted store ---------------------------------------------------------------------------
def test_store_encrypts_and_binds_templates_to_their_user(tmp_path):
    from cryptography.exceptions import InvalidTag

    key = tmp_path / "keys" / "template_key.bin"
    store = UserStore(tmp_path / "u" / "users.db", key)
    assert stat.S_IMODE(os.stat(key).st_mode) == 0o600
    v = unit(5)
    tid = store.add_template("alice", v, "m", {"samples": 5}, "Alice", "consent-test", create=True)
    store.add_template("bob", unit(6), "m", {}, "Bob", "consent-test", create=True)
    assert np.allclose(store.templates("alice", "m")[0], v)
    assert store.templates("alice", "other-model").shape[0] == 0  # templates of another model are ignored
    raw = (tmp_path / "u" / "users.db").read_bytes()
    assert v.astype("<f4").tobytes() not in raw  # never stored in the clear
    import sqlite3

    db = sqlite3.connect(tmp_path / "u" / "users.db")  # copy Alice's template onto Bob's row
    nonce, ct = db.execute("SELECT nonce, ciphertext FROM templates WHERE template_id=?", (tid,)).fetchone()
    db.execute("UPDATE templates SET nonce=?, ciphertext=? WHERE user_id='bob'", (nonce, ct))
    db.commit()
    db.close()
    with pytest.raises(InvalidTag):
        store.templates("bob", "m")


def test_store_refuses_a_different_key_and_consentless_users(tmp_path):
    UserStore(tmp_path / "users.db", tmp_path / "k1.bin")
    with pytest.raises(ValueError):
        UserStore(tmp_path / "users.db", tmp_path / "k2.bin")
    store = UserStore(tmp_path / "users.db", tmp_path / "k1.bin")
    with pytest.raises(ValueError):
        store.add_template("carol", unit(7), "m", {}, "Carol", consent_version=None, create=True)


def test_delete_removes_user_templates_and_counts(tmp_path):
    store = UserStore(tmp_path / "users.db", tmp_path / "k.bin")
    store.add_template("alice", unit(1), "m", {}, "Alice", "c1", create=True)
    store.add_template("alice", unit(2), "m", {}, create=False)
    assert store.count_users() == 1 and store.get_user("alice")["templates"] == 2
    ct = store._db().__enter__().execute("SELECT ciphertext FROM templates").fetchone()[0]
    assert store.delete_user("alice")
    assert store.count_users() == 0 and store.get_user("alice") is None
    assert store.templates("alice", "m").shape[0] == 0
    assert ct not in (tmp_path / "users.db").read_bytes()  # secure_delete overwrote it
    assert [e["event"] for e in store.events()][:1] == ["delete_user"]
    assert not store.delete_user("alice")


def test_rename_changes_only_the_shown_name(tmp_path):
    store = UserStore(tmp_path / "users.db", tmp_path / "k.bin")
    store.add_template("u-1a2b3c4d5e", unit(1), "m", {}, None, "c1", create=True)
    assert store.get_user("u-1a2b3c4d5e")["display_name"] == "u-1a2b3c4d5e"
    assert store.rename("u-1a2b3c4d5e", "  Linh Tran ")
    assert store.get_user("u-1a2b3c4d5e")["display_name"] == "Linh Tran"
    assert store.templates("u-1a2b3c4d5e", "m").shape[0] == 1
    assert not store.rename("nobody", "X")
    with pytest.raises(ValueError):
        store.rename("u-1a2b3c4d5e", "  ")


# --- registration ------------------------------------------------------------------------------
def test_register_then_login_1to1_and_1toN(svc):
    alice = unit(1)
    res = enroll(svc, "alice", alice)
    assert res["decision"] == I.ENROLLED and res["purpose"] == "enroll"
    assert res["identity"]["template_id"] and res["identity"]["samples"] == 5
    assert svc.store.get_user("alice")["consent_version"] == "consent-test"

    svc.embedder.queue = [near(alice, 50 + i) for i in range(3)]
    res = svc.finish(I.IdentityRequest(I.LOGIN, user_id="alice"), live_result(), samples(6))
    assert res["decision"] == D.PASS and res["identity"]["user_id"] == "alice" and res["identity"]["score"] > 0.9

    svc.embedder.queue = [near(alice, 60 + i) for i in range(3)]
    res = svc.finish(I.IdentityRequest(I.LOGIN, identify=True), live_result(), samples(6))
    assert res["decision"] == D.PASS and res["identity"]["user_id"] == "alice"
    assert svc.store.get_user("alice")["login_count"] == 2


def test_login_wrong_person_is_no_match(svc):
    enroll(svc, "alice", unit(1))
    stranger = unit(9)
    svc.embedder.queue = [near(stranger, 70 + i) for i in range(3)]
    res = svc.finish(I.IdentityRequest(I.LOGIN, user_id="alice"), live_result(), samples(6))
    assert res["decision"] == I.NO_MATCH and res["predicted_class"] == "bona_fide"
    assert res["identity"]["user_id"] is None and res["identity"]["claimed_user"] == "alice"


def test_spoof_is_never_matched_or_registered(svc):
    calls = svc.embedder.calls
    res = svc.finish(I.IdentityRequest(I.ENROLL, user_id="mallory", mode="new"),
                     live_result(D.SPOOF_SUSPECTED), samples(6))
    assert res["decision"] == D.SPOOF_SUSPECTED and svc.store.get_user("mallory") is None
    enroll(svc, "alice", unit(1))
    res = svc.finish(I.IdentityRequest(I.LOGIN, user_id="alice"), live_result(D.SPOOF_SUSPECTED), samples(6))
    assert res["decision"] == D.SPOOF_SUSPECTED and res["identity"]["score"] is None
    assert svc.embedder.calls == calls + 1  # only the real enrollment ran the model


def test_retry_when_too_few_live_frames_or_two_faces(svc):
    enroll(svc, "alice", unit(1))
    res = svc.finish(I.IdentityRequest(I.LOGIN, user_id="alice"), live_result(), samples(6, p_live=0.2))
    assert res["decision"] == D.RETRY and res["reason"] == I.NOT_ENOUGH_SAMPLES
    svc.embedder.queue = [unit(1), unit(2), unit(3)]  # three different faces in one attempt
    res = svc.finish(I.IdentityRequest(I.LOGIN, user_id="alice"), live_result(), samples(6))
    assert res["decision"] == D.RETRY and res["reason"] == I.INCONSISTENT_FACE


def test_same_face_cannot_register_twice(svc):
    alice = unit(1)
    enroll(svc, "alice", alice)
    res = enroll(svc, "alice2", alice, seed=100)
    assert res["decision"] == I.DUPLICATE and svc.store.get_user("alice2") is None
    assert "alice" not in res["hint"]  # the other account is not revealed
    assert svc.store.events(1)[0]["event"] == "register_duplicate"


def test_add_template_requires_the_same_person(svc):
    alice = unit(1)
    enroll(svc, "alice", alice)
    res = enroll(svc, "alice", unit(9), mode="add", seed=200)  # someone else trying to attach their face
    assert res["decision"] == I.IDENTITY_MISMATCH and svc.store.get_user("alice")["templates"] == 1
    res = enroll(svc, "alice", alice, mode="add", seed=300)  # Alice again, e.g. with glasses
    assert res["decision"] == I.ENROLLED and svc.store.get_user("alice")["templates"] == 2
    err = svc.check_request(I.IdentityRequest(I.ENROLL, user_id="alice", mode="add"))
    assert err[0] == 409  # max_templates_per_user = 2


def test_requests_are_checked_before_the_camera_starts(svc):
    assert svc.check_request(I.IdentityRequest(I.LOGIN, identify=True))[0] == 409  # nobody registered
    assert svc.check_request(I.IdentityRequest(I.LOGIN, user_id="nobody"))[0] == 404
    assert svc.check_request(I.IdentityRequest(I.ENROLL, user_id="x y"))[0] == 400
    assert svc.check_request(I.IdentityRequest(I.ENROLL, user_id="bob", mode="add"))[0] == 404
    enroll(svc, "alice", unit(1))
    assert svc.check_request(I.IdentityRequest(I.ENROLL, user_id="alice", mode="new"))[0] == 409
    assert svc.check_request(I.IdentityRequest(I.LOGIN)) is None  # liveness-only login still works


def test_lockout_is_per_user():
    now = [0.0]
    book = D.LockoutBook(3, 5, clock=lambda: now[0])
    for _ in range(3):
        book.register("alice", I.NO_MATCH)
    assert book.locked_for("alice") == 300
    assert book.locked_for("bob") == 0 and book.locked_for(None) == 0  # others can still log in
    now[0] = 301
    assert book.locked_for("alice") == 0


# --- sample photos (kept only with the separate photo consent) ----------------------------------
FAKE_JPEG = b"\xff\xd8\xff\xe0fake-face-photo\xff\xd9"


@pytest.fixture
def psvc(tmp_path):
    store = UserStore(tmp_path / "userdata" / "users.db", tmp_path / "keys" / "template_key.bin")
    return I.IdentityService(CFG, store, FakeEmbedder(), aligner=lambda sample: sample.roi[:112, :112],
                             photo_encoder=lambda crop: FAKE_JPEG)


def enroll_photo(svc, user_id, vec, keep, mode="new", seed=0):
    svc.embedder.queue = [near(vec, seed + i) for i in range(5)]
    req = I.IdentityRequest(I.ENROLL, user_id=user_id, display_name=user_id.title(), mode=mode, keep_photo=keep)
    return svc.finish(req, live_result(), samples(6))


def test_photo_is_kept_only_with_consent_and_encrypted(psvc, tmp_path):
    a, b = unit(1), unit(2)
    ta = enroll_photo(psvc, "alice", a, keep=True)["identity"]["template_id"]
    enroll_photo(psvc, "bob", b, keep=False)
    store = psvc.store
    assert store.photos("alice") == {ta: FAKE_JPEG} and store.photos("bob") == {}
    assert store.get_user("alice")["photo_consent"] == 1 and store.get_user("bob")["photo_consent"] == 0
    assert b"fake-face-photo" not in (tmp_path / "userdata" / "users.db").read_bytes()  # only ciphertext on disk
    # an added sample follows the consent given at registration
    t2 = enroll_photo(psvc, "alice", a, keep=False, mode="add", seed=20)["identity"]["template_id"]
    enroll_photo(psvc, "bob", b, keep=True, mode="add", seed=30)
    assert set(store.photos("alice")) == {ta, t2} and store.photos("bob") == {}


def test_deleting_samples_users_or_consent_deletes_photos(psvc):
    a = unit(1)
    t1 = enroll_photo(psvc, "alice", a, keep=True)["identity"]["template_id"]
    t2 = enroll_photo(psvc, "alice", a, keep=True, mode="add", seed=20)["identity"]["template_id"]
    store = psvc.store
    assert store.delete_template("alice", t2) and set(store.photos("alice")) == {t1}
    with pytest.raises(ValueError):
        store.delete_template("alice", t1)  # the last sample: delete the user instead
    assert not store.delete_template("alice", "nope")
    assert store.set_photo_consent("alice", False) and store.photos("alice") == {}
    assert store.get_user("alice")["templates"] == 1  # the template itself stays
    store.set_photo_consent("alice", True)
    enroll_photo(psvc, "alice", a, keep=False, mode="add", seed=40)
    assert len(store.photos("alice")) == 1
    store.delete_user("alice")
    with store._db() as db:
        assert db.execute("SELECT COUNT(*) FROM photos").fetchone()[0] == 0


def test_keep_photos_off_in_the_config_never_stores_one(tmp_path):
    cfg = {**CFG, "enrollment": {**CFG["enrollment"], "keep_photos": False}}
    store = UserStore(tmp_path / "u.db", tmp_path / "k.bin")
    svc = I.IdentityService(cfg, store, FakeEmbedder(), aligner=lambda s: s.roi[:112, :112],
                            photo_encoder=lambda crop: FAKE_JPEG)
    enroll_photo(svc, "alice", unit(1), keep=True)
    assert store.photos("alice") == {} and store.get_user("alice")["photo_consent"] == 1


def test_old_store_gets_the_photo_consent_column(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "old.db")
    db.executescript("CREATE TABLE users(user_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, created_at TEXT NOT NULL,"
                     " updated_at TEXT NOT NULL, consent_version TEXT NOT NULL, consent_at TEXT NOT NULL,"
                     " last_login_at TEXT, login_count INTEGER NOT NULL DEFAULT 0);"
                     "INSERT INTO users VALUES ('old1','Old','t','t','c1','t',NULL,0);")
    db.commit()
    db.close()
    store = UserStore(tmp_path / "old.db", tmp_path / "k.bin")
    assert store.get_user("old1")["photo_consent"] == 0
