"""Signed results (DD6): tampering, nonce binding, key handling."""

import stat

from src.edge.signing import DeviceSigner, canonical, verify

RESULT = {"attempt_id": "a1", "decision": "PASS", "score_live": 0.9987, "nonce": "n-123", "session_id": "s-1",
          "device_id": "asl-pi", "model_version": "minifasnet-baseline@0.1.0", "config_version": 6}


def test_signed_result_verifies_with_the_device_key(tmp_path):
    signer = DeviceSigner(tmp_path)
    signed = signer.sign(RESULT)
    assert signed["signature_alg"] == "Ed25519" and signed["key_id"] == signer.key_id
    assert verify(signed, signer.public_b64)


def test_any_change_breaks_the_signature(tmp_path):
    signer = DeviceSigner(tmp_path)
    signed = signer.sign(dict(RESULT, decision="SPOOF_SUSPECTED", score_live=0.01))
    assert not verify(dict(signed, decision="PASS"), signer.public_b64)      # attacker flips the decision
    assert not verify(dict(signed, nonce="old-nonce"), signer.public_b64)   # replay into another session
    assert not verify(dict(signed, extra="x"), signer.public_b64)           # added field


def test_other_device_key_is_rejected(tmp_path):
    signed = DeviceSigner(tmp_path / "pi").sign(RESULT)
    assert not verify(signed, DeviceSigner(tmp_path / "other").public_b64)


def test_key_is_created_once_private_and_reused(tmp_path):
    first = DeviceSigner(tmp_path)
    assert stat.S_IMODE((tmp_path / "device_ed25519.pem").stat().st_mode) == 0o600
    assert DeviceSigner(tmp_path).public_b64 == first.public_b64
    assert (tmp_path / "device_ed25519.pub.b64").read_text().strip() == first.public_b64


def test_canonical_form_ignores_key_order():
    assert canonical({"b": 1, "a": 2}) == canonical({"a": 2, "b": 1}) == b'{"a":2,"b":1}'
