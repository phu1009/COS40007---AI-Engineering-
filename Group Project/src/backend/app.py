"""Backend + web login page (Group Task 1: web login UI -> backend auth API -> Pi -> signed result).

    python -m src.backend.admin trust-device http://asl-pi.local:8000   # once: pin the Pi's public key
    python -m src.backend.app                                           # then open the link it prints

People create their account on the page itself (Create account: user name, password, consent, then the
face on the Pi camera). `python -m src.backend.admin add-user` is still there for administrators.

Runs on the laptop (or on the Pi, next to the edge service). Standard library + `cryptography`.

API (JSON; POST needs the header X-Requested-With: asl, so other sites cannot post here):
    POST /api/register             {"username", "password", "display_name", "consent": true} -> 200 | 400 | 409
    POST /api/login                {"username", "password"} -> 200 login | 401 | 423 locked | 429
    GET  /api/login/<id>           progress of the face check (the page polls this)
    POST /api/login/<id>/retry     another face check (after RETRY / technical problem / spoof)
    POST /api/login/<id>/otp       send the one-time code (fallback when the face check cannot run)
    POST /api/login/<id>/otp/verify {"code"}
    GET  /api/me                   {"signed_in": false} or the user, how they signed in, recent activity
    POST /api/account/face         add a face sample (signed in)
    POST /api/account/face/setup   {"consent": true, "keep_photo"}: register a face for an account without one
    POST /api/account/password     {"current", "new"}
    POST /api/account/delete       {"password"}: deletes the face data on the Pi, then the account
    GET  /api/me/face              own samples on the Pi, with photos if they were kept
    POST /api/account/photos/delete  withdraw the photo consent: the Pi deletes the photos
    POST /api/logout
    GET  /api/camera                 the Pi's live view (camera view mode only) and device figures for the page

Administration (/admin; accounts with role "admin", see `admin set-role`):
    GET  /api/admin/overview | /api/admin/account/<user> | /api/admin/face/<face id>
    POST /api/admin/account/<user>/unlock | role {"role"} | password {"password"} | delete
    POST /api/admin/face/<face id>/link {"username", "password", "display_name"} | attach {"username"}
         | delete | photos/delete | unlock
    POST /api/admin/face/<face id>/sample/<template id>/delete
The session cookie is HttpOnly, SameSite=Strict, random and kept only in memory.
"""

import argparse
import json
import os
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import yaml

from .console import AdminConsole
from .pi_client import PiClient
from .service import SIGNED_IN, LoginService
from .store import BackendStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "backend_config.yaml"
PAGE = ROOT / "web" / "index.html"
ADMIN_PAGE = ROOT / "web" / "admin.html"
STATIC = (ROOT / "src" / "edge" / "web" / "static").resolve()  # same fonts and logo as the Pi page
STATIC_TYPES = {".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
                ".webp": "image/webp"}
COOKIE = "asl_session"


def make_handler(svc, pi_origin, logo):
    console = AdminConsole(svc)
    csp = ("default-src 'self'; img-src 'self' data: " + pi_origin + "; style-src 'self' 'unsafe-inline'; "
           "script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype, extra=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", csp)
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code, obj, extra=()):
            self._send(code, json.dumps(obj).encode(), "application/json", extra)

        def _token(self):
            for part in self.headers.get("Cookie", "").split(";"):
                k, _, v = part.strip().partition("=")
                if k == COOKIE:
                    return v
            return None

        def _login_reply(self, code, body):
            """Set the session cookie the moment a login is signed in."""
            extra = []
            if code == 200 and body.get("state") == SIGNED_IN:
                login = svc.logins.get(body["login_id"])
                if login and login.session:
                    extra.append(("Set-Cookie", f"{COOKIE}={login.session}; HttpOnly; SameSite=Strict; Path=/; "
                                                f"Max-Age={int(svc.session_s)}"))
            self._json(code, body, extra)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if path in ("/admin", "/admin/"):
                return self._send(200, ADMIN_PAGE.read_bytes(), "text/html; charset=utf-8")
            if path == "/api/me/face":
                return self._json(*svc.my_face(self._token()))
            if path == "/api/admin/overview":
                return self._json(*console.overview(self._token()))
            if path.startswith("/api/admin/account/"):
                return self._json(*console.account(self._token(), unquote(path.split("/")[4])))
            if path.startswith("/api/admin/face/"):
                return self._json(*console.face(self._token(), unquote(path.split("/")[4])))
            if path.startswith("/static/"):
                f = (STATIC / path[len("/static/"):]).resolve()
                if not f.is_relative_to(STATIC) or f.suffix not in STATIC_TYPES or not f.is_file():
                    return self.send_error(404)
                return self._send(200, f.read_bytes(), STATIC_TYPES[f.suffix])
            if path == "/api/camera":
                return self._json(200, svc.camera())
            if path == "/api/config":
                return self._json(200, {"logo": logo, "registration": bool(svc.R.get("enabled", True))})
            if path == "/api/me":
                s = svc.session(self._token())
                if s is None:
                    return self._json(200, {"signed_in": False})
                events = [{"ts": e["ts"], "event": e["event"], "detail": json.loads(e["detail"] or "{}")}
                          for e in svc.store.audit_log(s["username"], 12)]
                return self._json(200, {"signed_in": True, "username": s["username"], "role": s["role"], "display_name": s["display_name"],
                                        "method": s["method"], "signed_in_at": s["created"],
                                        "expires": s["expires"], "result": s["result"],
                                        "face_user_id": s["face_user_id"], "activity": events})
            if path.startswith("/api/login/"):
                return self._login_reply(*svc.poll(path.split("/")[3]))
            self.send_error(404)

        def do_POST(self):
            path = urlparse(self.path).path
            if self.headers.get("X-Requested-With") != "asl":
                return self._json(403, {"message": "missing X-Requested-With header"})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(min(n, 4096)) or b"{}") if n else {}
                if not isinstance(body, dict):
                    raise ValueError
            except ValueError:
                return self._json(400, {"message": "body must be a JSON object"})
            parts = path.strip("/").split("/")
            if path == "/api/login":
                return self._login_reply(*svc.password_step(body.get("username"), body.get("password"),
                                                             self.client_address[0]))
            if path == "/api/register":
                return self._login_reply(*svc.register_step(body.get("username"), body.get("password"),
                                                            body.get("display_name"), body.get("consent"),
                                                            self.client_address[0], body.get("keep_photo") is True))
            if path == "/api/account/photos/delete":
                return self._json(*svc.delete_my_photos(self._token()))
            if len(parts) >= 5 and parts[:2] == ["api", "admin"]:
                return self._json(*self._admin_post(parts, body))
            if path == "/api/account/face":
                return self._login_reply(*svc.add_face(self._token()))
            if path == "/api/account/face/setup":
                return self._login_reply(*svc.setup_face(self._token(), body.get("consent"), body.get("keep_photo")))
            if path == "/api/account/password":
                return self._json(*svc.change_password(self._token(), body.get("current"), body.get("new")))
            if path == "/api/account/delete":
                code, reply = svc.delete_account(self._token(), body.get("password"))
                gone = [("Set-Cookie", f"{COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")] if code == 200 else []
                return self._json(code, reply, gone)
            if path == "/api/logout":
                svc.logout(self._token())
                return self._json(200, {"message": "signed out"},
                                  [("Set-Cookie", f"{COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0")])
            if len(parts) >= 4 and parts[:2] == ["api", "login"]:
                lid, action = parts[2], "/".join(parts[3:])
                if action == "retry":
                    return self._login_reply(*svc.retry_face(lid))
                if action == "otp":
                    return self._login_reply(*svc.send_otp(lid))
                if action == "otp/verify":
                    return self._login_reply(*svc.verify_otp(lid, body.get("code")))
            self.send_error(404)

        def _admin_post(self, parts, body):
            tok, kind, target, action = self._token(), parts[2], unquote(parts[3]), "/".join(parts[4:])
            if kind == "account":
                if action == "unlock":
                    return console.unlock(tok, target)
                if action == "role":
                    return console.set_role(tok, target, body.get("role"))
                if action == "password":
                    return console.reset_password(tok, target, body.get("password"))
                if action == "delete":
                    return console.delete_account(tok, target)
            if kind == "face":
                if action == "link":
                    return console.link_face(tok, target, body.get("username"), body.get("password"),
                                             body.get("display_name"))
                if action == "delete":
                    return console.delete_face(tok, target)
                if action == "photos/delete":
                    return console.delete_photos(tok, target)
                if action == "unlock":
                    return console.unlock_face(tok, target)
                if action == "attach":
                    return console.attach_face(tok, target, body.get("username"))
                if len(parts) == 7 and parts[4] == "sample" and parts[6] == "delete":
                    return console.delete_sample(tok, target, unquote(parts[5]))
            return 404, {"message": "unknown admin action"}

    return Handler


def load(config):
    return yaml.safe_load(Path(config).read_text())


def lan_ip():
    """IPv4 address of the network interface used to reach other machines (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET address: only picks the outgoing interface
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") else ip
    except OSError:
        return None


def web_links(host, port, hostname=None, ip=None):
    """Links people can click, best first. localhost only works in a browser on this same machine."""
    if host not in ("", "0.0.0.0", "::"):
        return [f"http://{host}:{port}"]
    name = (hostname if hostname is not None else socket.gethostname()).split(".")[0]
    links = [f"http://{name}.local:{port}"] if name and name != "localhost" else []
    ip = lan_ip() if ip is None else ip
    if ip:
        links.append(f"http://{ip}:{port}")
    return links + [f"http://localhost:{port}"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--pi", default=None, help="edge service URL (default: the trusted device, then the config)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    args = ap.parse_args(argv)
    cfg = load(args.config)
    store = BackendStore(ROOT / cfg["storage"]["db"])
    device = store.device()
    url = args.pi or (device["url"] if device else cfg["device"]["url"])
    token = os.environ.get(cfg["device"].get("admin_token_env") or "ASL_ADMIN_TOKEN") or None
    pi = PiClient(url, cfg["device"].get("timeout_s", 4), admin_token=token)
    svc = LoginService(cfg, store, pi, root=ROOT)
    if device is None:
        print("[backend] no trusted Pi yet: python -m src.backend.admin trust-device " + url)
    else:
        print(f"[backend] trusted Pi {device['device_id']} key_id {device['key_id']} at {url}")
    print(f"[backend] {len(store.accounts())} account(s); people can create one on the page"
          + ("" if token else " (no ASL_ADMIN_TOKEN: the Pi's own Register tab stays open to the network)"))
    logo = next((f"/static/brand/{p.name}" for p in sorted((STATIC / "brand").glob("logo.*"))
                 if p.suffix in STATIC_TYPES), None)
    origin = "{0.scheme}://{0.netloc}".format(urlparse(url))
    server = ThreadingHTTPServer((args.host, args.port), make_handler(svc, origin, logo))
    links = web_links(args.host, args.port)
    print(f"[backend] web login: open {links[0]}")
    for link in links[1:]:
        note = " (only in a browser on this machine)" if "localhost" in link else ""
        print(f"[backend]   or {link}{note}")
    print(f"[backend] Pi edge service: {url}; Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
