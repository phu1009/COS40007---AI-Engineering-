"""Registered users and their encrypted face templates (SQLite, one file on the Pi).

    python -m src.edge.users list
    python -m src.edge.users show USER_ID        # everything stored about one person (no template values)
    python -m src.edge.users delete USER_ID      # right to erasure: user, templates and consent record
    python -m src.edge.users events [-n 30]      # register / delete / login audit trail

What is stored (userdata/users.db, git-ignored):
  users      user_id, display name, consent version + time, created / last login
  templates  one row per registration: the 128-d SFace template, AES-256-GCM encrypted with the device
             key keys/template_key.bin (mode 600); user_id + template_id + model are bound in as
             associated data, so a template copied onto another user's row does not decrypt
  events     audit trail without any biometric data
No face image is ever stored. A template is not an image, but published template-inversion attacks
can rebuild a face that matches it, so templates are treated like the images themselves: encrypted
at rest, never logged, never sent off the device, deleted with the user (SQLite secure_delete on).
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import sqlite3
import sys
import threading
import uuid
from pathlib import Path

import numpy as np

USER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,31}$")
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS users(
  user_id TEXT PRIMARY KEY, display_name TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
  consent_version TEXT NOT NULL, consent_at TEXT NOT NULL, last_login_at TEXT, login_count INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS templates(
  template_id TEXT PRIMARY KEY,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  created_at TEXT NOT NULL, model TEXT NOT NULL, dim INTEGER NOT NULL, quality TEXT NOT NULL,
  nonce BLOB NOT NULL, ciphertext BLOB NOT NULL);
CREATE INDEX IF NOT EXISTS templates_user ON templates(user_id);
CREATE TABLE IF NOT EXISTS events(
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, event TEXT NOT NULL, user_id TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS photos(
  template_id TEXT PRIMARY KEY REFERENCES templates(template_id) ON DELETE CASCADE,
  user_id TEXT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
  created_at TEXT NOT NULL, nonce BLOB NOT NULL, ciphertext BLOB NOT NULL);
"""
# Sample photos (only with the person's separate photo consent): the 112x112 aligned face crop that the
# template was made from, JPEG, AES-256-GCM with the same device key; deleted with the template / user.
SCHEMA_VERSION = "1"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def valid_user_id(user_id):
    return isinstance(user_id, str) and bool(USER_ID_RE.match(user_id))


class TemplateCipher:
    """AES-256-GCM with a 32-byte device key created on first use (owner read/write only)."""

    def __init__(self, key_file):
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        key_file = Path(key_file)
        if not key_file.exists():
            key_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(AESGCM.generate_key(bit_length=256))
        key = key_file.read_bytes()
        if len(key) != 32:
            raise ValueError(f"{key_file} is not a 32-byte key")
        self.key_id = hashlib.sha256(key).hexdigest()[:16]
        self.aead = AESGCM(key)

    @staticmethod
    def aad(user_id, template_id, model):
        return f"asl-template-v1|{user_id}|{template_id}|{model}".encode()

    def encrypt(self, vector, user_id, template_id, model):
        nonce = os.urandom(12)
        data = np.asarray(vector, "<f4").tobytes()
        return nonce, self.aead.encrypt(nonce, data, self.aad(user_id, template_id, model))

    def decrypt(self, nonce, ciphertext, user_id, template_id, model):
        data = self.aead.decrypt(nonce, ciphertext, self.aad(user_id, template_id, model))
        return np.frombuffer(data, "<f4").copy()

    def seal_photo(self, jpeg, user_id, template_id):
        nonce = os.urandom(12)
        return nonce, self.aead.encrypt(nonce, bytes(jpeg), f"asl-photo-v1|{user_id}|{template_id}".encode())

    def open_photo(self, nonce, ciphertext, user_id, template_id):
        return self.aead.decrypt(nonce, ciphertext, f"asl-photo-v1|{user_id}|{template_id}".encode())


class UserStore:
    """Thread-safe: every call opens its own short SQLite connection; writes are serialised."""

    def __init__(self, db_path, key_file):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.db_path.parent, 0o700)
        except OSError:
            pass
        self.cipher = TemplateCipher(key_file)
        self.lock = threading.Lock()
        self._count = None  # cached number of users (the status page asks for it on every frame)
        with self._db() as db:
            db.executescript(SCHEMA)
            cols = {r[1] for r in db.execute("PRAGMA table_info(users)")}
            if "photo_consent" not in cols:  # stores made before sample photos existed
                db.execute("ALTER TABLE users ADD COLUMN photo_consent INTEGER NOT NULL DEFAULT 0")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (SCHEMA_VERSION,))
            db.execute("INSERT OR IGNORE INTO meta VALUES ('key_id', ?)", (self.cipher.key_id,))
            stored = db.execute("SELECT value FROM meta WHERE key='key_id'").fetchone()[0]
        if stored != self.cipher.key_id:
            raise ValueError(f"{key_file} is not the key these templates were encrypted with "
                             f"(store key_id {stored}, file key_id {self.cipher.key_id})")
        try:
            os.chmod(self.db_path, 0o600)
        except OSError:
            pass

    def _db(self):
        db = sqlite3.connect(self.db_path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("PRAGMA secure_delete = ON")  # deleted rows are overwritten, not just unlinked
        return _Closing(db)

    # --- users -------------------------------------------------------------------------------
    def get_user(self, user_id):
        with self._db() as db:
            row = db.execute("SELECT * FROM users WHERE user_id=?", (user_id,)).fetchone()
            if row is None:
                return None
            n = db.execute("SELECT COUNT(*) FROM templates WHERE user_id=?", (user_id,)).fetchone()[0]
        return {**dict(row), "templates": n}

    def list_users(self):
        with self._db() as db:
            rows = db.execute(
                "SELECT u.*, (SELECT COUNT(*) FROM templates t WHERE t.user_id=u.user_id) AS templates "
                "FROM users u ORDER BY u.created_at").fetchall()
        return [dict(r) for r in rows]

    def count_users(self):
        if self._count is None:
            with self._db() as db:
                self._count = db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        return self._count

    def add_template(self, user_id, vector, model, quality, display_name=None, consent_version=None,
                     create=False, photo=None, photo_consent=False):
        """Store one template. create=True registers a new user (consent_version required).
        photo (JPEG bytes) is kept only if the user agreed to it: photo_consent when created, or the
        consent recorded at registration when a sample is added."""
        if not valid_user_id(user_id):
            raise ValueError("invalid user_id")
        template_id = uuid.uuid4().hex[:16]
        nonce, ct = self.cipher.encrypt(vector, user_id, template_id, model)
        t = now()
        with self.lock, self._db() as db:
            if create:
                if not consent_version:
                    raise ValueError("consent is required to register a user")
                db.execute("INSERT INTO users(user_id, display_name, created_at, updated_at, consent_version, "
                           "consent_at, photo_consent) VALUES (?,?,?,?,?,?,?)",
                           (user_id, (display_name or user_id)[:64], t, t, consent_version, t, int(bool(photo_consent))))
                keep = bool(photo_consent)
            else:
                row = db.execute("SELECT photo_consent FROM users WHERE user_id=?", (user_id,)).fetchone()
                if row is None:
                    raise KeyError(user_id)
                keep = bool(row[0])
                db.execute("UPDATE users SET updated_at=? WHERE user_id=?", (t, user_id))
            db.execute("INSERT INTO templates VALUES (?,?,?,?,?,?,?,?)",
                       (template_id, user_id, t, model, len(vector), json.dumps(quality), nonce, ct))
            if photo is not None and keep:
                pn, pc = self.cipher.seal_photo(photo, user_id, template_id)
                db.execute("INSERT INTO photos VALUES (?,?,?,?,?)", (template_id, user_id, t, pn, pc))
            self._event(db, "register" if create else "add_template", user_id,
                        {"template_id": template_id, "model": model})
        self._count = None
        return template_id

    def rename(self, user_id, display_name, actor="api"):
        """Change the name shown in the people list (the template and its id stay the same)."""
        name = (display_name or "").strip()[:64]
        if not name:
            raise ValueError("display_name is empty")
        with self.lock, self._db() as db:
            n = db.execute("UPDATE users SET display_name=?, updated_at=? WHERE user_id=?",
                           (name, now(), user_id)).rowcount
            if n:
                self._event(db, "rename", user_id, {"actor": actor})
        return bool(n)

    def delete_template(self, user_id, template_id, actor="api"):
        """Delete one sample (and its photo). The last sample cannot go: delete the user instead.
        Returns True, False (no such sample) or raises ValueError for the last one."""
        with self.lock, self._db() as db:
            n = db.execute("SELECT COUNT(*) FROM templates WHERE user_id=?", (user_id,)).fetchone()[0]
            if not db.execute("SELECT 1 FROM templates WHERE user_id=? AND template_id=?",
                              (user_id, template_id)).fetchone():
                return False
            if n <= 1:
                raise ValueError("this is the user's only sample: delete the user instead")
            db.execute("DELETE FROM templates WHERE template_id=?", (template_id,))
            self._event(db, "delete_template", user_id, {"template_id": template_id, "actor": actor})
        return True

    def set_photo_consent(self, user_id, consent, actor="api"):
        """Withdrawing the photo consent deletes the user's photos at once."""
        with self.lock, self._db() as db:
            n = db.execute("UPDATE users SET photo_consent=? WHERE user_id=?", (int(bool(consent)), user_id)).rowcount
            if n and not consent:
                db.execute("DELETE FROM photos WHERE user_id=?", (user_id,))
            if n:
                self._event(db, "photo_consent", user_id, {"consent": bool(consent), "actor": actor})
        return bool(n)

    def photos(self, user_id):
        """{template_id: JPEG bytes}, decrypted in RAM for the admin view."""
        with self._db() as db:
            rows = db.execute("SELECT template_id, nonce, ciphertext FROM photos WHERE user_id=?", (user_id,)).fetchall()
        return {r["template_id"]: self.cipher.open_photo(r["nonce"], r["ciphertext"], user_id, r["template_id"])
                for r in rows}

    def delete_user(self, user_id, actor="api"):
        with self.lock, self._db() as db:
            n = db.execute("DELETE FROM users WHERE user_id=?", (user_id,)).rowcount
            if n:
                self._event(db, "delete_user", user_id, {"actor": actor})
        self._count = None
        return bool(n)

    # --- templates ---------------------------------------------------------------------------
    def templates(self, user_id, model):
        """(n, dim) decrypted templates of one user made with `model` (others are ignored)."""
        with self._db() as db:
            rows = db.execute("SELECT template_id, nonce, ciphertext FROM templates WHERE user_id=? AND model=?",
                              (user_id, model)).fetchall()
        vecs = [self.cipher.decrypt(r["nonce"], r["ciphertext"], user_id, r["template_id"], model) for r in rows]
        return np.stack(vecs) if vecs else np.zeros((0, 0), np.float32)

    def gallery(self, model, exclude=None):
        """{user_id: templates} for 1:N search / duplicate checks; decrypted only in RAM."""
        with self._db() as db:
            rows = db.execute("SELECT template_id, user_id, nonce, ciphertext FROM templates WHERE model=?",
                              (model,)).fetchall()
        out = {}
        for r in rows:
            if r["user_id"] == exclude:
                continue
            v = self.cipher.decrypt(r["nonce"], r["ciphertext"], r["user_id"], r["template_id"], model)
            out.setdefault(r["user_id"], []).append(v)
        return {k: np.stack(v) for k, v in out.items()}

    # --- audit -------------------------------------------------------------------------------
    def record_login(self, user_id, ok, detail=None):
        with self.lock, self._db() as db:
            if ok:
                db.execute("UPDATE users SET last_login_at=?, login_count=login_count+1 WHERE user_id=?",
                           (now(), user_id))
            self._event(db, "login_ok" if ok else "login_fail", user_id, detail or {})

    def log_event(self, event, user_id=None, detail=None):
        with self.lock, self._db() as db:
            self._event(db, event, user_id, detail or {})

    @staticmethod
    def _event(db, event, user_id, detail):
        db.execute("INSERT INTO events(ts, event, user_id, detail) VALUES (?,?,?,?)",
                   (now(), event, user_id, json.dumps(detail)))

    def events(self, limit=30, user_id=None):
        q, args = "SELECT * FROM events", []
        if user_id:
            q, args = q + " WHERE user_id=?", [user_id]
        with self._db() as db:
            rows = db.execute(q + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
        return [dict(r) for r in rows]

    def template_info(self, user_id):
        with self._db() as db:
            rows = db.execute("SELECT template_id, created_at, model, dim, quality FROM templates WHERE user_id=? "
                              "ORDER BY created_at", (user_id,)).fetchall()
        return [{**dict(r), "quality": json.loads(r["quality"])} for r in rows]


class _Closing:
    """sqlite3 connection as a context manager that commits/rolls back AND closes."""

    def __init__(self, db):
        self.db = db

    def __enter__(self):
        return self.db

    def __exit__(self, exc_type, *exc):
        try:
            if exc_type is None:
                self.db.commit()
            else:
                self.db.rollback()
        finally:
            self.db.close()


def open_store(cfg):
    from .settings import ROOT

    e = cfg["enrollment"]
    return UserStore(ROOT / e["store"], ROOT / e["key_file"])


def main(argv=None):
    from .settings import load_config

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("show").add_argument("user_id")
    sub.add_parser("delete").add_argument("user_id")
    ev = sub.add_parser("events")
    ev.add_argument("-n", type=int, default=30)
    ev.add_argument("--user", default=None)
    args = ap.parse_args(argv)
    store = open_store(load_config())
    if args.cmd == "list":
        users = store.list_users()
        print(f"{len(users)} registered user(s) in {store.db_path}")
        for u in users:
            print(f"  {u['user_id']:<20} {u['display_name']:<20} templates={u['templates']} "
                  f"registered={u['created_at']} last_login={u['last_login_at'] or '-'}")
    elif args.cmd == "show":
        u = store.get_user(args.user_id)
        if u is None:
            print(f"no user '{args.user_id}'")
            return 1
        print(json.dumps({"user": u, "templates": store.template_info(args.user_id),
                          "events": store.events(50, args.user_id)}, indent=2))
    elif args.cmd == "delete":
        ok = store.delete_user(args.user_id, actor="cli")
        print(f"deleted '{args.user_id}'" if ok else f"no user '{args.user_id}'")
        return 0 if ok else 1
    elif args.cmd == "events":
        for e in reversed(store.events(args.n, args.user)):
            print(f"{e['ts']} {e['event']:<13} {e['user_id'] or '-':<20} {e['detail']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
