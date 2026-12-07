"""Password hashing, one-time codes and the check of a signed result from the Pi (design decision DD6).

A result is trusted only if ALL of these hold - otherwise the login fails closed:
  1. it comes from the pinned device (device_id) and its Ed25519 signature verifies with that
     device's pinned public key (so no field - decision, score, user - can be edited on the way);
  2. it carries the session_id and nonce this backend issued for this login (not another login's);
  3. the nonce is fresh (issued less than nonce_ttl_s ago) and is used only once (no replay);
  4. it is a result of the expected kind: a login whose face match is the account's own registered
     face, or a registration of exactly the face id the backend asked for;
  5. its timestamp is within max_clock_skew_s of the backend clock.
"""

import base64
import datetime as dt
import hashlib
import hmac
import secrets

from ..edge.signing import verify as verify_signature

SCRYPT = {"n": 2 ** 14, "r": 8, "p": 1, "dklen": 32}


# --- passwords -----------------------------------------------------------------------------------
def hash_password(password):
    """scrypt with a random salt, stored as 'scrypt$n$r$p$salt$hash' (base64)."""
    if not password or len(password) < 8:
        raise ValueError("password: at least 8 characters")
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, **SCRYPT)
    return "scrypt${n}${r}${p}${s}${h}".format(**SCRYPT, s=base64.b64encode(salt).decode(),
                                               h=base64.b64encode(h).decode())


def check_password(password, stored):
    try:
        alg, n, r, p, salt, h = stored.split("$")
        if alg != "scrypt":
            return False
        got = hashlib.scrypt((password or "").encode(), salt=base64.b64decode(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(base64.b64decode(h)))
        return hmac.compare_digest(got, base64.b64decode(h))
    except (ValueError, TypeError):
        return False


DUMMY_HASH = hash_password("not-a-real-password")  # same work for unknown user names (no timing hint)


# --- one-time codes ------------------------------------------------------------------------------
def new_otp(digits=6):
    return f"{secrets.randbelow(10 ** digits):0{digits}d}"


def otp_digest(code, salt):
    return hashlib.sha256(f"{salt}:{code}".encode()).hexdigest()


# --- signed results ------------------------------------------------------------------------------
def _parse_ts(value):
    try:
        ts = dt.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return ts.timestamp() if ts.tzinfo else None
    except ValueError:
        return None


def check_result(signed, device, session_id, nonce, issued_at, face_user_id, now, nonce_ttl_s=120,
                 max_clock_skew_s=300, purpose="login"):
    """Problems with a signed result from the Pi; an empty list means it can be trusted.
    The caller still has to mark the nonce as used (store.use_nonce) and read the decision."""
    problems = []
    if not isinstance(signed, dict):
        return ["not a result object"]
    if device is None:
        return ["no trusted device: run `python -m src.backend.admin trust-device`"]
    if signed.get("device_id") != device["device_id"]:
        problems.append(f"device {signed.get('device_id')!r} is not the trusted device {device['device_id']!r}")
    if not verify_signature(signed, device["public_key"]):
        problems.append("signature does not verify with the trusted device key")
    if not hmac.compare_digest(str(signed.get("session_id")), str(session_id)):
        problems.append("session_id does not belong to this login")
    if not hmac.compare_digest(str(signed.get("nonce")), str(nonce)):
        problems.append("nonce does not belong to this login")
    if now - issued_at > nonce_ttl_s:
        problems.append(f"nonce expired ({now - issued_at:.0f} s > {nonce_ttl_s} s)")
    if signed.get("purpose") != purpose:
        problems.append(f"purpose is {signed.get('purpose')!r}, not {purpose!r}")
    ts = _parse_ts(signed.get("timestamp"))
    if ts is None or abs(now - ts) > max_clock_skew_s:
        problems.append(f"timestamp {signed.get('timestamp')!r} is not within {max_clock_skew_s} s of the server clock")
    ident = signed.get("identity") or {}
    if purpose == "enroll":
        if ident.get("user_id") != face_user_id:
            problems.append("the registration is not for the face id this backend asked for")
        return problems
    if face_user_id and signed.get("decision") == "PASS":
        if ident.get("mode") != "verify" or ident.get("claimed_user") != face_user_id:
            problems.append("the face check was not a 1:1 check of this account's face")
        if ident.get("user_id") != face_user_id:
            problems.append("the matched face is not this account's face")
    return problems
