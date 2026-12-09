"""Backend administration (run on the machine that runs src.backend.app).

    python -m src.backend.admin trust-device http://asl-pi.local:8000   # pin the Pi's public key
    python -m src.backend.admin add-user phu --face-id s105027282 --name "Dinh Phu Nguyen"
    python -m src.backend.admin list | device | audit [USER] [-n 30]
    python -m src.backend.admin passwd USER | set-face USER FACE_ID | set-face USER --none
    python -m src.backend.admin unlock USER | delete USER
    python -m src.backend.admin rename OLD NEW    # change a user name (password, face, role and history stay)
    python -m src.backend.admin sync-names        # show each account's name in the Pi's people list
    python -m src.backend.admin set-role USER admin   # USER can open /admin (after signing in) - the first admin

--face-id is the user id the person registered with on the Pi page (Register tab). Passwords are typed
at a hidden prompt (or --password-stdin for scripts) and stored only as scrypt hashes.
"""

import argparse
import datetime as dt
import getpass
import json
import os
import sys

from . import security as S
from .service import USERNAME
from .app import DEFAULT_CONFIG, ROOT, load
from .pi_client import PiClient, PiUnavailable
from .store import BackendStore


def ask_password(args):
    if args.password_stdin:
        return sys.stdin.readline().rstrip("\n")
    pw = getpass.getpass("Password (8+ characters): ")
    if pw != getpass.getpass("Repeat: "):
        raise SystemExit("passwords differ")
    return pw


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trust-device", help="fetch and pin the Pi's public key")
    t.add_argument("url", nargs="?")
    t.add_argument("--yes", action="store_true", help="do not ask to compare the key id")
    a = sub.add_parser("add-user")
    a.add_argument("username")
    a.add_argument("--face-id", default=None)
    a.add_argument("--name", default=None)
    a.add_argument("--password-stdin", action="store_true")
    p = sub.add_parser("passwd")
    p.add_argument("username")
    p.add_argument("--password-stdin", action="store_true")
    f = sub.add_parser("set-face")
    f.add_argument("username")
    f.add_argument("face_id", nargs="?")
    f.add_argument("--none", action="store_true")
    for name in ("unlock", "delete"):
        sub.add_parser(name).add_argument("username")
    rn = sub.add_parser("rename", help="change a user name; password, face, role and history stay")
    rn.add_argument("old")
    rn.add_argument("new")
    sub.add_parser("sync-names", help="send each account's display name to the Pi (needs ASL_ADMIN_TOKEN)")
    r = sub.add_parser("set-role", help="admin: can open /admin after signing in; user: cannot")
    r.add_argument("username")
    r.add_argument("role", choices=("user", "admin"))
    sub.add_parser("list")
    sub.add_parser("device")
    au = sub.add_parser("audit")
    au.add_argument("username", nargs="?")
    au.add_argument("-n", type=int, default=30)
    args = ap.parse_args(argv)
    cfg = load(args.config)
    store = BackendStore(ROOT / cfg["storage"]["db"])

    if args.cmd == "trust-device":
        url = args.url or cfg["device"]["url"]
        try:
            key = PiClient(url, cfg["device"].get("timeout_s", 4)).device_key()
        except PiUnavailable as e:
            raise SystemExit(f"cannot reach the Pi: {e}") from e
        print(f"device_id {key['device_id']}\nkey_id    {key['key_id']}\npublic    {key['public_key']}")
        print("Compare key_id with the one the Pi prints at start (or in selftest) before trusting it.")
        if not args.yes and input("Trust this device? [y/N] ").strip().lower() != "y":
            raise SystemExit("not trusted")
        store.trust_device(key["device_id"], key["key_id"], key["public_key"], url)
        store.audit("device_trusted", None, device_id=key["device_id"], key_id=key["key_id"], url=url)
        print("trusted")
    elif args.cmd == "add-user":
        name = args.username.strip().lower()
        if store.account(name):
            raise SystemExit(f"{name} exists")
        store.add_account(name, S.hash_password(ask_password(args)), args.face_id, args.name)
        store.audit("account_added", name, face_user_id=args.face_id)
        print(f"added {name}" + (f" (face {args.face_id} on the Pi)" if args.face_id else " (no face: one-time code)"))
    elif args.cmd == "passwd":
        store.update_account(args.username, password_hash=S.hash_password(ask_password(args)))
        store.audit("password_changed", args.username)
    elif args.cmd == "set-face":
        store.update_account(args.username, face_user_id=None if args.none else args.face_id)
        store.audit("face_changed", args.username, face_user_id=None if args.none else args.face_id)
    elif args.cmd == "unlock":
        store.update_account(args.username, failed_passwords=0, locked_until=0)
        store.audit("unlocked", args.username)
    elif args.cmd == "delete":
        print("deleted" if store.delete_account(args.username) else "no such user")
        store.audit("account_deleted", args.username)
    elif args.cmd == "rename":
        old, new = args.old.strip().lower(), args.new.strip().lower()
        if not USERNAME.match(new):
            raise SystemExit("user name: 3-32 characters, a-z 0-9 . _ - (starting with a letter or digit)")
        if not store.account(old):
            raise SystemExit(f"no account {old}")
        if store.account(new):
            raise SystemExit(f"{new} exists")
        if not store.rename_account(old, new):
            raise SystemExit("rename failed")
        store.audit("account_renamed", new, old=old, by="cli")
        print(f"{old} is now {new}; restart the backend (python -m src.backend.app) and sign in as {new}")
    elif args.cmd == "sync-names":
        dev = store.device()
        url = dev["url"] if dev else cfg["device"]["url"]
        token = os.environ.get(cfg["device"].get("admin_token_env") or "ASL_ADMIN_TOKEN") or None
        pi = PiClient(url, cfg["device"].get("timeout_s", 4), admin_token=token)
        for a in store.accounts():
            if not a["face_user_id"]:
                continue
            name = a["display_name"] or a["username"]
            try:
                status, body = pi.rename_user(a["face_user_id"], name)
            except PiUnavailable as e:
                raise SystemExit(f"cannot reach the Pi: {e}") from e
            print(f"{a['username']:16s} {a['face_user_id']:16s} -> {name!r}: "
                  + ("ok" if status == 200 else f"{status} {body.get('message', '')}"))
    elif args.cmd == "set-role":
        if not store.account(args.username):
            raise SystemExit(f"no account {args.username}")
        store.update_account(args.username, role=args.role)
        store.audit("role_changed", args.username, role=args.role, by="cli")
        print(f"{args.username} is now {args.role}")
    elif args.cmd == "list":
        for a in store.accounts():
            print(f"{a['username']:16s} {a['role']:6s} face={a['face_user_id'] or '-':16s} {a['display_name'] or ''}"
                  + ("  LOCKED" if a["locked_until"] > dt.datetime.now().timestamp() else ""))
    elif args.cmd == "device":
        d = store.device()
        print(json.dumps(d, indent=2) if d else "no trusted device")
    elif args.cmd == "audit":
        for e in reversed(store.audit_log(args.username, args.n)):
            when = dt.datetime.fromtimestamp(e["ts"]).strftime("%Y-%m-%d %H:%M:%S")
            print(f"{when} {e['username'] or '-':12s} {e['event']:18s} {e['detail'] or ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
