"""Backend storage (SQLite, userdata/backend.db, git-ignored): accounts, the pinned edge device,
login sessions and an audit trail. No images, face templates or plain passwords are stored; the face
templates stay encrypted on the Pi, the backend only knows each account's face user id."""

import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    face_user_id TEXT,                 -- user id of the registered face on the Pi (None = password + OTP only)
    display_name TEXT,
    failed_passwords INTEGER NOT NULL DEFAULT 0,
    locked_until REAL NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    role TEXT NOT NULL DEFAULT 'user'  -- user | admin (admin opens /admin, after password + face like everyone)
);
CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    key_id TEXT NOT NULL,
    public_key TEXT NOT NULL,          -- Ed25519, base64; pinned when the device was trusted
    url TEXT NOT NULL,
    trusted_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS used_nonces (
    nonce TEXT PRIMARY KEY,
    used_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    username TEXT,
    event TEXT NOT NULL,
    detail TEXT
);
"""


class BackendStore:
    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(SCHEMA)
            cols = {r[1] for r in self.db.execute("PRAGMA table_info(accounts)")}
            if "role" not in cols:  # databases made before the admin page
                self.db.execute("ALTER TABLE accounts ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
            self.db.execute("PRAGMA secure_delete = ON")
            self.db.commit()

    def _exec(self, sql, args=()):
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    def _one(self, sql, args=()):
        with self.lock:
            row = self.db.execute(sql, args).fetchone()
        return dict(row) if row else None

    def _all(self, sql, args=()):
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    # --- accounts ----------------------------------------------------------------------------
    def add_account(self, username, password_hash, face_user_id=None, display_name=None):
        self._exec("INSERT INTO accounts (username, password_hash, face_user_id, display_name, created_at) "
                   "VALUES (?, ?, ?, ?, ?)", (username, password_hash, face_user_id, display_name, time.time()))

    def account(self, username):
        return self._one("SELECT * FROM accounts WHERE username = ?", (username,))

    def accounts(self):
        return self._all("SELECT username, face_user_id, display_name, failed_passwords, locked_until, created_at, role "
                         "FROM accounts ORDER BY username")

    def update_account(self, username, **fields):
        allowed = {"password_hash", "face_user_id", "display_name", "failed_passwords", "locked_until", "role"}
        if not fields or set(fields) - allowed:
            raise ValueError(f"can only update {sorted(allowed)}")
        sets = ", ".join(f"{k} = ?" for k in fields)
        self._exec(f"UPDATE accounts SET {sets} WHERE username = ?", (*fields.values(), username))

    def rename_account(self, old, new):
        """Change the user name; the audit trail follows the account. False if old is missing or new is taken."""
        with self.lock:
            try:
                cur = self.db.execute("UPDATE accounts SET username = ? WHERE username = ?", (new, old))
                if cur.rowcount == 0:
                    self.db.rollback()
                    return False
                self.db.execute("UPDATE audit SET username = ? WHERE username = ?", (new, old))
                self.db.commit()
                return True
            except sqlite3.IntegrityError:
                self.db.rollback()
                return False

    def delete_account(self, username):
        return self._exec("DELETE FROM accounts WHERE username = ?", (username,)).rowcount > 0

    # --- the edge device ---------------------------------------------------------------------
    def trust_device(self, device_id, key_id, public_key, url):
        self._exec("INSERT OR REPLACE INTO devices VALUES (?, ?, ?, ?, ?)",
                   (device_id, key_id, public_key, url, time.time()))

    def device(self, device_id=None):
        if device_id:
            return self._one("SELECT * FROM devices WHERE device_id = ?", (device_id,))
        return self._one("SELECT * FROM devices ORDER BY trusted_at DESC LIMIT 1")

    # --- nonces: each one is accepted once ---------------------------------------------------
    def use_nonce(self, nonce):
        """True the first time a nonce is used, False afterwards (replay)."""
        try:
            self._exec("INSERT INTO used_nonces VALUES (?, ?)", (nonce, time.time()))
            return True
        except sqlite3.IntegrityError:
            return False

    # --- audit -------------------------------------------------------------------------------
    def audit(self, event, username=None, **detail):
        self._exec("INSERT INTO audit (ts, username, event, detail) VALUES (?, ?, ?, ?)",
                   (time.time(), username, event, json.dumps(detail, default=str) if detail else None))

    def last_sign_ins(self):
        """{username: time of the last sign-in}."""
        rows = self._all("SELECT username, MAX(ts) AS ts FROM audit WHERE event = 'signed_in' GROUP BY username")
        return {r["username"]: r["ts"] for r in rows}

    def audit_log(self, username=None, limit=50):
        if username:
            return self._all("SELECT * FROM audit WHERE username = ? ORDER BY id DESC LIMIT ?", (username, limit))
        return self._all("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,))
