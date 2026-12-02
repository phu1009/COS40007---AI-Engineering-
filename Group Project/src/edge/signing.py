"""Signed attempt results (design decision DD6): the Pi signs every result with its own Ed25519 key,
and the result carries the session nonce issued by the backend. The backend accepts a result only
if the signature verifies with the device's registered public key, the nonce is the one it issued,
unused and not expired. A replayed or edited "PASS" therefore fails.

The private key is created on the device on first use (keys/device_ed25519.pem, mode 600) and
never leaves it; keys/device_ed25519.pub.b64 is the public key to register with the backend.
"""

import base64
import hashlib
import json
import os
from pathlib import Path

ALG = "Ed25519"


def canonical(payload):
    """The exact bytes that are signed: sorted keys, no spaces, UTF-8."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def key_id(public_raw):
    return hashlib.sha256(public_raw).hexdigest()[:16]


def _crypto():
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
    except ImportError as e:  # pragma: no cover - message for the Pi
        raise RuntimeError("the 'cryptography' package is missing (sudo apt install -y python3-cryptography)") from e
    return serialization, Ed25519PrivateKey, Ed25519PublicKey


class DeviceSigner:
    def __init__(self, key_dir):
        serialization, Ed25519PrivateKey, _ = _crypto()
        key_dir = Path(key_dir)
        pem = key_dir / "device_ed25519.pem"
        if pem.exists():
            self.private = serialization.load_pem_private_key(pem.read_bytes(), password=None)
        else:
            key_dir.mkdir(parents=True, exist_ok=True)
            self.private = Ed25519PrivateKey.generate()
            data = self.private.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                              serialization.NoEncryption())
            fd = os.open(pem, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)  # owner read/write only
            with os.fdopen(fd, "wb") as f:
                f.write(data)
        raw = self.private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        self.public_b64 = base64.b64encode(raw).decode()
        self.key_id = key_id(raw)
        (key_dir / "device_ed25519.pub.b64").write_text(self.public_b64 + "\n")
        self.key_path = pem

    def sign(self, result):
        """Return a copy of `result` with key_id, signature_alg and signature added."""
        payload = {k: v for k, v in result.items() if k != "signature"}
        payload.update(key_id=self.key_id, signature_alg=ALG)
        sig = self.private.sign(canonical(payload))
        return {**payload, "signature": base64.b64encode(sig).decode()}


def verify(signed, public_b64):
    """True if `signed` (a dict from DeviceSigner.sign) was signed by the key `public_b64`."""
    _, _, Ed25519PublicKey = _crypto()
    try:
        raw = base64.b64decode(public_b64)
        if signed.get("key_id") != key_id(raw) or signed.get("signature_alg") != ALG:
            return False
        payload = {k: v for k, v in signed.items() if k != "signature"}
        Ed25519PublicKey.from_public_bytes(raw).verify(base64.b64decode(signed["signature"]), canonical(payload))
        return True
    except Exception:
        return False
