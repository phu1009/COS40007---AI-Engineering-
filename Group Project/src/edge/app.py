"""Edge liveness service for the Raspberry Pi (Group 3, Anti-Spoofing Login).

    python -m src.edge.app --camera usb          # USB webcam (/dev/video0)
    python -m src.edge.app --camera picam        # Pi Camera Module on the CSI port
    python -m src.edge.app --camera usb --privacy   # no camera image on the page

Camera view (default): the page shows the live camera (mirrored, with the face box and liveness score)
so people can place their face and see what is checked. The camera runs while a browser shows the view
or a check runs, and switches off `runtime.camera_idle_off_s` after the last viewer left. Frames go
only to browsers on the local network and are never stored or sent to a cloud service.
`--privacy` (Group Task 1 design DD1, DD7): the camera is on only during a check and no image leaves
the Pi - the page shows status, hints and the result only. `--preview` is the old name of the default.

Every result is signed with the device's Ed25519 key (src/edge/signing.py) and carries the
session_id / nonce sent by the backend with POST /attempt, so the backend can reject edited or
replayed results. Results are appended to logs/attempts.jsonl without any image data.

Registered users (src/edge/identity.py, src/edge/users.py): after the liveness check passes, the same
live frames are matched against the user's encrypted SFace templates (1:1 with "user_id", 1:N with
"identify"). Without either the attempt is a liveness-only check, as before.

Active challenge (src/edge/challenge.py, `challenge.enabled` in the config): after the passive check
passes, the person is asked for 2 random movements (turn left / turn right / smile) before the
identity step; the asked and seen movements are part of the signed result.

HTTP API (port 8000):
    GET  /                    status page (login, register, users)
    GET  /status              JSON status, last result
    POST /attempt             start a login attempt; optional JSON body
                              {"session_id", "nonce", "user_id" (1:1) | "identify": true (1:N)}
                              -> 202 {"attempt_id"} | 400 | 404 unknown user | 409 busy | 423 locked | 503
    POST /register *          {"user_id", "display_name", "consent": true, "mode": "new" | "add"}
                              -> 202 {"attempt_id"}; the result decision is ENROLLED or why not
    GET  /users *             registered users (no templates)
    GET    /users/<user_id> * one user: samples, their photos (if kept) and recent events
    PATCH  /users/<user_id> * {"display_name"} rename, {"photo_consent": false} withdraw + delete photos
    DELETE /users/<user_id> * delete a user, their templates, photos and consent record
    DELETE /users/<user_id>/templates/<template_id> * delete one sample (not the last one)
    GET  /result/<attempt_id> 200 signed result | 202 pending | 404 unknown
    GET  /device-key          device_id, key_id and public key to register with the backend
    GET  /stream.mjpg         live camera view (not in --privacy mode)
  * needs the header X-Admin-Token when the environment variable ASL_ADMIN_TOKEN is set.
"""

import argparse
import base64
import collections
import copy
import datetime as dt
import hmac
import json
import os
import socket
import statistics
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import cv2
import numpy as np

from . import challenge as C
from . import decision as D
from . import identity as I
from . import system_info
from .camera import CameraError, CameraPolicy, open_source
from .pipeline import DEFAULT_CONFIG, ROOT, EdgePipeline, load_config
from .recognition import make_sample
from .settings import add_override_args, apply_overrides
from .signing import DeviceSigner

COLORS = {D.PASS: (60, 180, 75), D.SPOOF_SUSPECTED: (40, 40, 220), D.RETRY: (0, 165, 255),
          D.TECH_FAILURE: (160, 160, 160), I.ENROLLED: (60, 180, 75), I.NO_MATCH: (40, 40, 220),
          I.DUPLICATE: (40, 40, 220), I.IDENTITY_MISMATCH: (40, 40, 220)}
GREEN = (D.PASS, I.ENROLLED)


class SharedState:
    def __init__(self, preview):
        self.cond = threading.Condition()
        self.jpeg, self.jpeg_seq, self.clients = None, 0, 0
        self.preview = preview
        self.status = {}
        self.pending = None      # queued attempt: attempt_id, session_id, nonce
        self.active_id = None    # attempt being run
        self.results = OrderedDict()  # attempt_id -> signed result (last 50)
        self.device = {}
        self.identity = None     # IdentityService, None when face recognition is off
        self.lockouts = None     # decision.LockoutBook
        self.admin_token = os.environ.get("ASL_ADMIN_TOKEN") or None

    def publish(self, jpeg):
        with self.cond:
            self.jpeg, self.jpeg_seq = jpeg, self.jpeg_seq + 1
            self.cond.notify_all()

    def request(self, session_id=None, nonce=None, ident=None):
        """Queue one attempt and return its id, or None if one is already queued or running."""
        with self.cond:
            if self.pending is not None or self.active_id is not None:
                return None
            self.pending = {"attempt_id": uuid.uuid4().hex[:12], "session_id": session_id, "nonce": nonce,
                            "ident": ident or I.IdentityRequest()}
            return self.pending["attempt_id"]

    def take(self):
        with self.cond:
            req, self.pending = self.pending, None
            if req is not None:
                self.active_id = req["attempt_id"]
            return req

    def finish(self, signed=None):
        with self.cond:
            if signed is not None:
                self.results[signed["attempt_id"]] = signed
                while len(self.results) > 50:
                    self.results.popitem(last=False)
            self.active_id = None


# The browser page (login, register, people, device status) lives in src/edge/web/index.html:
# one self-contained file, no external fonts or scripts, so it works on a phone hotspot without internet.
PAGE = (Path(__file__).with_name("web") / "index.html").read_text(encoding="utf-8")
STATIC = (Path(__file__).with_name("web") / "static").resolve()  # fonts, optional logo (static/brand/)
LOGO_URL = next((f"/static/brand/{n}" for n in ("logo.svg", "logo.png") if (STATIC / "brand" / n).is_file()), None)
STATIC_TYPES = {".woff2": "font/woff2", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg",
                ".webp": "image/webp", ".txt": "text/plain; charset=utf-8"}


def make_handler(state):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _json(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                body = PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/status":
                with state.cond:
                    self._json(200, state.status)
            elif self.path.startswith("/result/"):
                aid = self.path[len("/result/"):]
                with state.cond:
                    if aid in state.results:
                        return self._json(200, state.results[aid])
                    busy = aid in (state.active_id, (state.pending or {}).get("attempt_id"))
                self._json(202, {"status": "pending"}) if busy else self._json(404, {"message": "unknown attempt"})
            elif self.path == "/device-key":
                self._json(200, state.device)
            elif self.path == "/users":
                if self._admin_ok():
                    if state.identity is None:
                        return self._json(503, {"message": "face recognition is off"})
                    users = [{k: u.get(k) for k in ("user_id", "display_name", "templates", "created_at",
                                                    "last_login_at", "login_count", "consent_version", "photo_consent")}
                             | {"locked_for_s": round(state.lockouts.locked_for(u["user_id"]), 1)}
                             for u in state.identity.store.list_users()]
                    self._json(200, {"users": users})
            elif self.path.startswith("/users/"):
                if self._admin_ok():
                    self._user_detail(unquote(self.path[len("/users/"):]))
            elif self.path.startswith("/stream.mjpg") and state.preview:
                self._stream()
            elif self.path.startswith("/static/"):
                self._static(self.path[len("/static/"):].split("?")[0])
            else:
                self.send_error(404)

        def _user_detail(self, uid):
            """One user for the admin page: samples with their quality and, if kept, the photo (JPEG)."""
            if state.identity is None:
                return self._json(503, {"message": "face recognition is off"})
            store = state.identity.store
            user = store.get_user(uid)
            if user is None:
                return self._json(404, {"message": f"'{uid}' is not registered"})
            photos = store.photos(uid)
            samples = [{**t, "photo": ("data:image/jpeg;base64," + base64.b64encode(photos[t["template_id"]]).decode())
                        if t["template_id"] in photos else None} for t in store.template_info(uid)]
            events = [{k: e[k] for k in ("ts", "event", "detail")} for e in store.events(15, uid)]
            lock = {"locked_for_s": round(state.lockouts.locked_for(uid), 1), "failures": state.lockouts.failures(uid),
                    "retry_limit": state.lockouts.retry_limit}
            body = json.dumps({"user": user, "samples": samples, "events": events, "lock": lock}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")  # face photos: never cached anywhere
            self.end_headers()
            self.wfile.write(body)

        def _static(self, rel):
            """Files under src/edge/web/static only (no '..', no other types)."""
            f = (STATIC / rel).resolve()
            if not f.is_relative_to(STATIC) or f.suffix not in STATIC_TYPES or not f.is_file():
                return self.send_error(404)
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", STATIC_TYPES[f.suffix])
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "max-age=86400")
            self.end_headers()
            self.wfile.write(body)

        def _admin_ok(self):
            """User management needs X-Admin-Token when ASL_ADMIN_TOKEN is set (otherwise LAN-open demo)."""
            if state.admin_token is None:
                return True
            if hmac.compare_digest(self.headers.get("X-Admin-Token", ""), state.admin_token):
                return True
            self._json(401, {"message": "admin token required"})
            return False

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if not length:
                return {}
            body = json.loads(self.rfile.read(min(length, 4096)) or b"{}")
            if not isinstance(body, dict):
                raise ValueError("body must be a JSON object")
            return body

        def _start(self, ident, session_id=None, nonce=None):
            if ident.needs_faces:
                if state.identity is None:
                    return self._json(503, {"message": "face recognition is off on this device"})
                err = state.identity.check_request(ident)
                if err:
                    return self._json(err[0], {"message": err[1]})
            key = ident.user_id if ident.purpose == I.LOGIN else None
            locked = state.lockouts.locked_for(key)
            if locked > 0:
                return self._json(423, {"message": f"Too many failed attempts - locked for {int(locked)} s.",
                                        "locked_for_s": round(locked, 1)})
            aid = state.request(session_id, nonce, ident)
            if aid is None:
                return self._json(409, {"message": "An attempt is already running."})
            self._json(202, {"message": "Attempt started.", "attempt_id": aid})

        def do_POST(self):
            if self.path not in ("/attempt", "/register"):
                return self.send_error(404)
            try:
                body = self._body()
            except ValueError:
                return self._json(400, {"message": "body must be a JSON object"})
            session_id, nonce = body.get("session_id"), body.get("nonce")
            for v in (session_id, nonce, body.get("user_id"), body.get("display_name")):
                if v is not None and (not isinstance(v, str) or len(v) > 128):
                    return self._json(400, {"message": "text fields must be strings up to 128 chars"})
            if self.path == "/attempt":
                user_id = body.get("user_id") or None
                return self._start(I.IdentityRequest(I.LOGIN, user_id=user_id,
                                                     identify=bool(body.get("identify")) and user_id is None),
                                   session_id, nonce)
            if not self._admin_ok():
                return
            if body.get("consent") is not True:  # informed, express consent before any biometric is made
                return self._json(400, {"message": "consent is required to register a face"})
            name = (body.get("display_name") or "").strip()[:64] or None
            self._start(I.IdentityRequest(I.ENROLL, user_id=body.get("user_id"), display_name=name,
                                          mode=body.get("mode") or "new",
                                          consent_version=state.identity.consent_version if state.identity else None,
                                          keep_photo=body.get("keep_photo") is True),
                        session_id, nonce)

        def do_PATCH(self):
            """Admin token: {"display_name": "..."} renames a person; {"photo_consent": false} withdraws the
            photo consent and deletes their sample photos."""
            if not self.path.startswith("/users/"):
                return self.send_error(404)
            if not self._admin_ok():
                return
            if state.identity is None:
                return self._json(503, {"message": "face recognition is off"})
            uid = unquote(self.path[len("/users/"):])
            try:
                body = self._body()
            except ValueError:
                return self._json(400, {"message": "body must be a JSON object"})
            store, name, consent = state.identity.store, body.get("display_name"), body.get("photo_consent")
            if name is None and not isinstance(consent, bool):
                return self._json(400, {"message": "send display_name and/or photo_consent"})
            if name is not None and (not isinstance(name, str) or not name.strip()):
                return self._json(400, {"message": "display_name must be a non-empty string"})
            if store.get_user(uid) is None:
                return self._json(404, {"message": f"'{uid}' is not registered"})
            if name is not None:
                store.rename(uid, name, actor="api")
            if isinstance(consent, bool):
                store.set_photo_consent(uid, consent, actor="api")
            self._json(200, {"updated": uid})

        def do_DELETE(self):
            if not self.path.startswith("/users/"):
                return self.send_error(404)
            if not self._admin_ok():
                return
            if state.identity is None:
                return self._json(503, {"message": "face recognition is off"})
            rest = self.path[len("/users/"):].split("/")
            if len(rest) == 2 and rest[1] == "lock":  # DELETE /users/<id>/lock: administrator unlock
                uid = unquote(rest[0])
                if state.identity.store.get_user(uid) is None:
                    return self._json(404, {"message": f"'{uid}' is not registered"})
                was = state.lockouts.clear(uid)
                state.identity.store.log_event("unlocked", uid, {"actor": "api", "was_locked": was})
                return self._json(200, {"unlocked": uid, "was_locked": was})
            if len(rest) == 3 and rest[1] == "templates":  # DELETE /users/<id>/templates/<template_id>
                try:
                    ok = state.identity.store.delete_template(unquote(rest[0]), unquote(rest[2]), actor="api")
                except ValueError as e:
                    return self._json(409, {"message": str(e)})
                return self._json(200, {"deleted": rest[2]}) if ok else self._json(404, {"message": "no such sample"})
            uid = unquote(rest[0])
            if state.identity.store.delete_user(uid, actor="api"):
                return self._json(200, {"deleted": uid})
            self._json(404, {"message": f"'{uid}' is not registered"})

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            seen = 0
            with state.cond:
                state.clients += 1
            try:
                while True:
                    with state.cond:
                        state.cond.wait_for(lambda: state.jpeg_seq != seen, timeout=5)
                        jpeg, seen = state.jpeg, state.jpeg_seq
                    if jpeg is None:
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            finally:
                with state.cond:
                    state.clients -= 1

    return Handler


class Indicator:
    """Optional LEDs/button on the GPIO header (gpiozero): green = PASS, red = spoof/failure,
    red blinking = retry, green blinking = attempt running; the button starts an attempt."""

    def __init__(self, enabled, green=17, red=27, button=22, on_press=None):
        self.ok = False
        if not enabled:
            return
        try:
            from gpiozero import LED, Button

            self.green, self.red = LED(green), LED(red)
            self.button = Button(button)
            if on_press:
                self.button.when_pressed = on_press
            self.ok = True
        except Exception as e:
            print(f"[gpio] disabled: {e}")

    def busy(self):
        if self.ok:
            self.red.off()
            self.green.blink(0.1, 0.1)

    def show(self, status):
        if not self.ok:
            return
        self.green.off()
        self.red.off()
        if status == D.PASS:
            self.green.blink(3, 0, n=1)
        elif status == D.RETRY:
            self.red.blink(0.3, 0.3, n=4)
        else:
            self.red.blink(3, 0, n=1)


def draw(frame, face, obs, preview, attempt, last, info, chal=None, full=True, mirror=False):
    """Annotated frame. full=False (browser view): only the face box and its score - the page shows the
    messages under the camera; mirror=True: selfie view, so turning left moves the face to the left."""
    img = cv2.flip(frame, 1) if mirror else frame.copy()
    h, w = img.shape[:2]
    if face is not None:
        x, y, bw, bh = (int(v) for v in face.box)
        if mirror:
            x = w - x - bw
        if obs.reason == D.OK and preview is not None:
            live = preview >= info["threshold"]
            color, label = ((60, 180, 75) if live else (40, 40, 220)), f"{'live' if live else 'spoof?'} {preview:.2f}"
        elif obs.reason == D.OK:  # idle browser view with runtime.idle_score: false: no score
            color, label = (235, 235, 235), "face found"
        else:
            color, label = (0, 165, 255), obs.reason.lower().replace("_", " ")
        cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(img, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if not full:
        return img
    cv2.rectangle(img, (0, 0), (w, 24), (24, 24, 24), -1)
    cv2.putText(img, f"{info['fps']:.1f} FPS | det {info['detect_ms']:.0f} ms | pad {info['pad_ms']:.0f} ms"
                f" | {'-' if info['temp'] is None else info['temp']} C", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    banner = None
    if chal is not None:
        st = chal.status()
        banner = (f"Step {st['step']}/{st['steps']}: {st['title']}  ({st['seconds_left']:.0f} s)", (120, 60, 160))
    elif attempt is not None:
        banner = (f"Checking {attempt.valid_frames}/{attempt.frames_needed} - {attempt.last_hint()}", (200, 120, 40))
    elif last is not None and time.monotonic() < last["_show_until"]:
        txt = last["decision"] + (f"  {last['score_live']:.2f}" if last["score_live"] is not None else "")
        if last["hint"]:
            txt += f"  - {last['hint']}"
        banner = (txt, COLORS.get(last["decision"], (160, 160, 160)))
    if banner:
        cv2.rectangle(img, (0, h - 36), (w, h), banner[1], -1)
        cv2.putText(img, banner[0], (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def p95(values):
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]


def code_version():
    try:
        out = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, timeout=3)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="picam", help="picam | usb | usb:N | mock[:fail_after=N] | video/image path")
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--height", type=int, default=None)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--privacy", action="store_true",
                    help="no camera image on the page; camera on only during a check (Group Task 1 DD1, DD7)")
    ap.add_argument("--preview", action="store_true", help=argparse.SUPPRESS)  # old name of the default view
    ap.add_argument("--no-web", action="store_true", help="do not start the web page / API")
    ap.add_argument("--show", action="store_true", help="also show frames in a desktop window on the Pi")
    ap.add_argument("--gpio", action="store_true", help="use LEDs on GPIO17/27 and a button on GPIO22")
    ap.add_argument("--local-admin", action="store_true",
                    help="show the Register and People tabs on this page (normally managed on the backend's /admin)")
    ap.add_argument("--auto-attempt", type=float, default=0,
                    help="start an attempt every N seconds (unattended demos/tests)")
    ap.add_argument("--max-frames", type=int, default=0, help="stop after N processed frames (0 = until Ctrl+C)")
    add_override_args(ap)
    args = ap.parse_args(argv)

    cfg = apply_overrides(load_config(args.config), args.set, args.models)
    rt = cfg.get("runtime", {})
    width, height = args.width or rt.get("camera_width", 640), args.height or rt.get("camera_height", 480)
    pipe = EdgePipeline(cfg)
    lockouts = D.LockoutBook(cfg["decision"]["retry_limit"], cfg["decision"]["lockout_minutes"])
    cfg_enroll = copy.deepcopy(cfg)  # registration collects more frames, with a longer timeout
    for k in ("frames_per_attempt", "attempt_timeout_s"):
        if k in cfg.get("enrollment", {}):
            cfg_enroll["decision"][k] = cfg["enrollment"][k]
    chal_on = C.enabled(cfg)
    if chal_on:
        C.settings(cfg)  # unknown actions etc. stop the service here, not in the middle of an attempt
    log_path = ROOT / cfg["logging"].get("attempts_log", "logs/attempts.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    signer = DeviceSigner(ROOT / "keys")
    device_id, version = socket.gethostname(), code_version()
    view = not args.privacy
    policy = CameraPolicy(view, rt.get("camera_idle_off_s", 30))
    mirror = bool(rt.get("mirror_view", True))
    idle_score = bool(rt.get("idle_score", True))
    state = SharedState(view)
    state.device = {"device_id": device_id, "key_id": signer.key_id, "public_key": signer.public_b64,
                    "signature_alg": "Ed25519"}
    state.lockouts = lockouts
    recognition_error = "disabled in the config"
    if cfg.get("recognition", {}).get("enabled"):
        try:
            state.identity = I.create_service(cfg)
            recognition_error = None
            print(f"[users] face recognition on: {state.identity.model}, {state.identity.store.count_users()} "
                  f"registered user(s) in {state.identity.store.db_path.relative_to(ROOT)}")
            if state.admin_token is None:
                print("[users] note: /register, /users, PATCH and DELETE /users are open to the LAN; "
                      "set ASL_ADMIN_TOKEN to require a token")
        except Exception as e:  # model missing / wrong key: keep the liveness service running
            recognition_error = str(e)
            print(f"[users] face recognition OFF ({e}); run python -m src.edge.fetch_models")

    gpio = Indicator(args.gpio, on_press=lambda: state.request())
    src = open_source(args.camera, width, height, loop=not args.camera.startswith(("picam", "usb", "mock")),
                      realtime=True)
    camera_on = False

    def open_camera():
        t = time.perf_counter()
        src.open()
        frame, _ = src.read()
        return frame, (time.perf_counter() - t) * 1000

    pipe.warmup(np.zeros((height, width, 3), np.uint8))  # the camera starts when it is needed

    if not args.no_web:
        server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"[web] open http://{device_id}.local:{args.port} (or http://<pi-ip>:{args.port})")
    if sys.stdin and sys.stdin.isatty():
        def stdin_loop():
            for _ in sys.stdin:
                state.request()
        threading.Thread(target=stdin_loop, daemon=True).start()
        print("[app] press Enter here (or the web button) to start a login attempt; Ctrl+C to quit")

    print(f"[app] camera={args.camera} {width}x{height} mode={'camera view' if view else 'privacy'} "
          f"model={pipe.model_version} config=v{pipe.config_version} code={version} "
          f"threshold={cfg['decision']['threshold']} challenge={'on' if chal_on else 'off'} key_id={signer.key_id} "
          f"settings={pipe.settings}")
    attempt, meta, last, preview_score = None, {}, None, None
    # the score on the face box is the same rule as the decision: median p_live of the last
    # frames_per_attempt valid frames (one blurry frame of a phone screen cannot turn it green)
    recent = collections.deque(maxlen=int(cfg["decision"]["frames_per_attempt"]))
    chal, pending = None, None   # challenge in progress; passive result waiting for the challenge
    ident, profile, samples = I.IdentityRequest(), None, []
    fps, loop_ms, det_hist, pad_hist = 0.0, [], [], []
    health, health_t, next_auto = system_info.snapshot(), 0.0, time.monotonic() + args.auto_attempt
    camera_error, frames, next_reopen = None, 0, 0.0
    try:
        while True:
            t0 = time.perf_counter()
            now = time.monotonic()
            if args.auto_attempt and now >= next_auto and attempt is None:
                state.request()
                next_auto = now + args.auto_attempt
            frame, obs, face = None, D.FrameObservation(D.NO_FACE), None

            # 0. camera view: camera on while a browser shows it, off when nobody has for a while
            with state.cond:
                viewers = state.clients
            if attempt is None:
                wanted = policy.wanted(viewers, False)
                if camera_on and not wanted:
                    src.close()
                    camera_on = False
                    state.publish(None)  # a page opened later must not see the last face
                elif wanted and not camera_on and now >= next_reopen:
                    try:
                        frame, _ = open_camera()
                        camera_on, camera_error = True, None
                    except (CameraError, StopIteration) as e:
                        camera_error, next_reopen = str(e), now + 3
                        src.close()

            # 1. start a queued attempt (switching the camera on in privacy mode)
            if attempt is None:
                req = state.take()
                if req is not None and req["ident"].purpose == I.LOGIN and lockouts.locked_for(req["ident"].user_id) > 0:
                    state.finish()
                elif req is not None:
                    ident, samples = req["ident"], []
                    profile = "enroll" if ident.purpose == I.ENROLL else None
                    acfg = cfg_enroll if ident.purpose == I.ENROLL else cfg
                    attempt = D.Attempt(acfg, attempt_id=req["attempt_id"])
                    recent.clear()  # during a check the box shows this check's frames only
                    meta = {"session_id": req["session_id"], "nonce": req["nonce"], "camera_start_ms": 0.0}
                    gpio.busy()
                    if not camera_on:
                        with state.cond:  # the camera can take a while to deliver its first frame
                            state.status.update(attempt_running=True, camera_on=False, hint="Starting camera...")
                        try:
                            frame, start_ms = open_camera()
                            meta["camera_start_ms"] = round(start_ms, 1)
                            camera_on, camera_error = True, None
                            attempt = D.Attempt(acfg, attempt_id=req["attempt_id"])  # timed from the first frame
                        except (CameraError, StopIteration) as e:
                            camera_error = str(e)
                            attempt.fail(f"camera: {e}", D.CAMERA_UNAVAILABLE)
                            src.close()

            # 2. read and process one frame (only while the camera is on)
            if camera_on and frame is None:
                try:
                    frame, _ = src.read()
                    camera_error = None
                except StopIteration:
                    break
                except CameraError as e:
                    camera_error = str(e)
                    if attempt is not None:
                        attempt.fail(f"camera: {e}", D.CAMERA_ERROR)
                    if chal is not None:
                        chal.fail(f"camera: {e}")
                    if view and getattr(src, "failed", False) and time.monotonic() >= next_reopen:
                        next_reopen = time.monotonic() + 3  # camera gone: try to re-open it every 3 s
                        try:
                            src.close()
                            src.open()
                            print(f"[app] camera re-opened after: {e}")
                        except Exception as e2:
                            camera_error = f"{e} (re-open failed: {e2})"
            if frame is not None and chal is not None:  # challenge: landmarks only, no PAD
                try:
                    chal.add(pipe.pose(frame))
                except Exception as e:
                    chal.fail(f"pipeline: {e}")
            elif frame is not None:
                try:
                    obs, face, metrics = pipe.process(frame, profile if attempt is not None else None)
                    if attempt is not None and ident.needs_faces and obs.reason == D.OK and len(samples) < 40:
                        samples.append(make_sample(frame, face, obs.p_live, metrics.get("sharpness", 0.0)))
                except Exception as e:  # model/runtime error: fail closed
                    if attempt is not None:
                        attempt.fail(f"pipeline: {e}", D.PIPELINE_ERROR)
                    obs = D.FrameObservation(D.NO_FACE)
                if attempt is not None:
                    attempt.add(obs)
                if obs.p_live is not None:
                    recent.append(obs.p_live)
                elif obs.reason == D.NO_FACE:  # the person left: start over
                    recent.clear()
                preview_score = statistics.median(recent) if recent else None

            # 3. passive check done -> challenge (when on and the check passed) -> finish
            if attempt is not None and pending is None and attempt.done():
                pending = attempt.result()
                pending["challenge"] = None
                if chal_on and pending["decision"] == D.PASS:
                    chal = C.Challenge(cfg)  # the camera stays on; random actions from the OS random source
                elif chal_on:
                    pending["challenge"] = C.not_run(f"passive check: {pending['decision']}")
            if chal is not None and chal.done():
                pending, chal = chal.apply(pending), None

            # 4. finish: camera off (privacy mode), identity step, sign, log, remember
            if pending is not None and chal is None:
                res, pending = pending, None
                if camera_on and not view:
                    src.close()
                    camera_on = False
                if ident.needs_faces or ident.purpose == I.ENROLL:
                    with state.cond:
                        state.status.update(camera_on=camera_on, hint="Matching face..." if res["decision"] == D.PASS else "")
                    try:
                        if state.identity is None:
                            raise RuntimeError("face recognition is off")
                        res = state.identity.finish(ident, res, samples)
                    except Exception as e:  # fail closed: never PASS / ENROLLED on an error
                        res.update(decision=D.TECH_FAILURE, predicted_class=None, reason=f"identity: {e}",
                                   error_code="IDENTITY_ERROR", hint="")
                samples = []  # the face regions are dropped here; they never left RAM
                res.update({"timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                            "device_id": device_id, "model_version": pipe.model_version,
                            "config_version": pipe.config_version, "code_version": version,
                            "camera": args.camera, "pad_models": pipe.settings["pad_models"],
                            "overrides": pipe.settings["overrides"], **meta})
                if ident.purpose == I.LOGIN:  # counted before signing, so the result says where the user stands
                    lockouts.register(ident.user_id, res["decision"])
                    res["lockout"] = {"failures": lockouts.failures(ident.user_id),
                                      "retry_limit": lockouts.retry_limit,
                                      "lockout_minutes": lockouts.lockout_minutes,
                                      "locked_for_s": round(lockouts.locked_for(ident.user_id), 1)}
                signed = signer.sign(res)
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(signed) + "\n")
                who = signed.get("identity") or {}
                ch = signed.get("challenge") or {}
                print(f"[{ident.purpose}] {signed['decision']} score={signed['score_live']} valid={signed['frames_valid']}/"
                      f"{signed['frames_captured']} reason={signed['reason']} {signed['duration_ms']} ms "
                      f"(camera start {meta['camera_start_ms']:.0f} ms)"
                      + (" challenge=" + " ".join(f"{st['action']}:{'ok' if st['ok'] else st['reason']}"
                                                  + (f"({st['peak']:+.2f})" if st.get("peak") is not None else "")
                                                  for st in ch["steps"])
                         if ch.get("run") else "")
                      + (f" user={who.get('user_id') or who.get('claimed_user')} match={who.get('score')} "
                         f"embed={who.get('embed_ms')} ms" if who else ""))
                gpio.show(D.PASS if signed["decision"] in GREEN else signed["decision"])
                state.finish(signed)
                last, attempt, ident, profile = dict(signed, _show_until=time.monotonic() + 6), None, I.IdentityRequest(), None

            if now - health_t > 2:
                health, health_t = system_info.snapshot(), now
            if "detect" in obs.timings_ms:
                det_hist = (det_hist + [obs.timings_ms["detect"]])[-100:]
            if "pad" in obs.timings_ms:
                pad_hist = (pad_hist + [obs.timings_ms["pad"]])[-100:]
            info = {"fps": fps, "detect_ms": statistics.fmean(det_hist) if det_hist else 0.0,
                    "threshold": cfg["decision"]["threshold"],
                    "pad_ms": statistics.fmean(pad_hist) if pad_hist else 0.0, "temp": health["cpu_temp_c"]}
            with state.cond:
                want_jpeg = view and state.clients > 0
            if frame is not None and (want_jpeg or args.show):
                if want_jpeg:
                    scored = attempt is not None or chal is not None or idle_score
                    img = draw(frame, face, obs, preview_score if scored else None, attempt, last, info, chal,
                               full=False, mirror=mirror)
                    state.publish(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes())
                if args.show:  # local screen only - nothing leaves the device
                    img = draw(frame, face, obs, preview_score, attempt, last, info, chal)
                    cv2.imshow("Liveness check - press SPACE to start, Q to quit", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(" "):
                        state.request()
                    elif key in (ord("q"), 27):
                        break
            with state.cond:
                state.status = {
                    "preview": view, "view_mode": "camera" if view else "privacy", "camera_on": camera_on,
                    "fps": round(fps, 1), "detect_ms": round(info["detect_ms"], 1), "pad_ms": round(info["pad_ms"], 1),
                    "cpu_temp_c": health["cpu_temp_c"], "throttled": health["throttled"],
                    "model_version": pipe.model_version, "config_version": pipe.config_version,
                    "code_version": version, "key_id": signer.key_id,
                    "camera_error": camera_error, "attempt_running": attempt is not None,
                    "attempt_valid": attempt.valid_frames if attempt else 0,
                    "attempt_needed": attempt.frames_needed if attempt else 0,
                    "hint": chal.prompt() if chal else (attempt.last_hint() if attempt else ""),
                    "challenge": chal.status() if chal else None, "challenge_enabled": chal_on,
                    "locked_for_s": round(lockouts.locked_for(), 1),
                    "purpose": ident.purpose if attempt else None,
                    "recognition": state.identity is not None, "recognition_error": recognition_error,
                    "recognition_model": state.identity.model if state.identity else None,
                    "users": state.identity.store.count_users() if state.identity else 0,
                    "local_admin": args.local_admin,
                    "admin_token_required": state.admin_token is not None, "logo": LOGO_URL,
                    "last_result": {k: v for k, v in last.items() if not k.startswith("_")} if last else None,
                }
            if frame is None:
                time.sleep(0.5 if camera_error and camera_on else 0.05)  # idle (camera off) or camera trouble
                continue
            dt_ms = (time.perf_counter() - t0) * 1000
            loop_ms.append(dt_ms)
            fps = 1000 / dt_ms if fps == 0 else 0.9 * fps + 0.1 * (1000 / dt_ms)
            frames += 1
            if args.max_frames and frames >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if camera_on:
            src.close()
        if args.show:
            cv2.destroyAllWindows()
    if loop_ms:
        print(f"[app] {frames} frames, loop median {statistics.median(loop_ms):.1f} ms, "
              f"p95 {p95(loop_ms):.1f} ms, ~{1000 / statistics.median(loop_ms):.1f} FPS")


if __name__ == "__main__":
    main()
