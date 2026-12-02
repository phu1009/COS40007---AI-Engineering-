"""Edge liveness service for the Raspberry Pi (Group 3, Anti-Spoofing Login).

    python -m src.edge.app --camera usb          # USB webcam (/dev/video0)
    python -m src.edge.app --camera picam        # Pi Camera Module on the CSI port
    python -m src.edge.app --camera usb --preview   # development view with the camera image

Default (privacy) mode, as in the Task 1 design (DD1, DD7): the camera is switched on only when a
login attempt starts and off again when it ends, frames are processed only during the attempt and
no image ever leaves the device - the browser page shows status, hints and the result only.
`--preview` keeps the camera on and streams annotated video to the browser for development.

Every result is signed with the device's Ed25519 key (src/edge/signing.py) and carries the
session_id / nonce sent by the backend with POST /attempt, so the backend can reject edited or
replayed results. Results are appended to logs/attempts.jsonl without any image data.

Registered users (src/edge/identity.py, src/edge/users.py): after the liveness check passes, the same
live frames are matched against the user's encrypted SFace templates (1:1 with "user_id", 1:N with
"identify"). Without either the attempt is a liveness-only check, as before.

HTTP API (port 8000):
    GET  /                    status page (login, register, users)
    GET  /status              JSON status, last result
    POST /attempt             start a login attempt; optional JSON body
                              {"session_id", "nonce", "user_id" (1:1) | "identify": true (1:N)}
                              -> 202 {"attempt_id"} | 400 | 404 unknown user | 409 busy | 423 locked | 503
    POST /register *          {"user_id", "display_name", "consent": true, "mode": "new" | "add"}
                              -> 202 {"attempt_id"}; the result decision is ENROLLED or why not
    GET  /users *             registered users (no templates)
    DELETE /users/<user_id> * delete a user, their templates and consent record
    GET  /result/<attempt_id> 200 signed result | 202 pending | 404 unknown
    GET  /device-key          device_id, key_id and public key to register with the backend
    GET  /stream.mjpg         camera stream, only with --preview
  * needs the header X-Admin-Token when the environment variable ASL_ADMIN_TOKEN is set.
"""

import argparse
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

import cv2
import numpy as np

from . import decision as D
from . import identity as I
from . import system_info
from .camera import CameraError, open_source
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


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Liveness check - Group 3</title>
<style>
body{margin:0;font-family:system-ui,sans-serif;background:#101418;color:#e8eaed}
header{padding:12px 20px;background:#1b2128;font-weight:600}
main{display:flex;flex-wrap:wrap;gap:20px;padding:20px}
img{max-width:100%;width:640px;border-radius:8px;background:#000}
aside{flex:1;min-width:260px;max-width:400px}
button{width:100%;padding:12px;font-size:16px;border:0;border-radius:8px;background:#2f6fde;color:#fff;cursor:pointer;margin-top:6px}
button.alt{background:#3a4654}button:disabled{background:#555}button.del{width:auto;padding:4px 10px;font-size:13px;margin:0;background:#7a2f2f}
input,select{width:100%;box-sizing:border-box;padding:9px;margin-top:6px;border-radius:6px;border:1px solid #3a4654;background:#101418;color:#e8eaed;font-size:15px}
label.c{display:flex;gap:8px;align-items:flex-start;margin-top:8px;font-size:13px;line-height:1.4}label.c input{width:auto;margin-top:2px}
.card{background:#1b2128;border-radius:8px;padding:14px;margin-top:14px;font-size:14px;line-height:1.6}
h3{margin:0 0 4px;font-size:15px}.big{font-size:24px;font-weight:700}.muted{color:#9aa3ad;font-size:13px}
.PASS,.ENROLLED{color:#4cc36b}.SPOOF_SUSPECTED,.NO_MATCH,.DUPLICATE,.IDENTITY_MISMATCH{color:#ff5a5a}.RETRY{color:#ffa630}.TECH_FAILURE{color:#aaa}
td{padding:2px 8px 2px 0}
</style></head><body>
<header>Group 3 &middot; Anti-Spoofing Login &middot; Raspberry Pi edge node</header>
<main><div id="view"><img id="cam" alt="camera" style="display:none">
<div class="card" id="privacy" style="width:600px;max-width:100%;box-sizing:border-box;text-align:center;padding:60px 14px">
Camera is off until you start an attempt.<br>No image leaves this device.</div>
<div class="card" id="stats" style="width:600px;max-width:100%;box-sizing:border-box"></div></div>
<aside><div class="card" style="margin-top:0"><h3>Login</h3>
<input id="uid" placeholder="User ID (empty = liveness check only)" autocomplete="off">
<button id="go">Start login attempt</button><button id="who" class="alt">Identify me (1:N)</button></div>
<div class="card" id="result">No attempt yet.</div>
<div class="card"><h3>Register a face</h3>
<input id="ruid" placeholder="User ID, e.g. s105027282" autocomplete="off"><input id="rname" placeholder="Display name">
<select id="rmode"><option value="new">New user</option><option value="add">Add a sample to an existing user</option></select>
<label class="c"><input type="checkbox" id="rcons"><span id="ctext">I agree that this device creates a face template from
my live camera frames and stores it, encrypted, on this device only, to recognise me at login. No photo is kept.
I can have it deleted at any time.</span></label>
<input id="tok" type="password" placeholder="Admin token" style="display:none">
<button id="reg">Register face</button><div id="rmsg" class="muted"></div></div>
<div class="card"><h3>Registered users</h3><div id="users" class="muted">-</div></div></aside></main>
<script>
const $=id=>document.getElementById(id);
const esc=v=>String(v??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
let usersSeen=-1, lastId=null;
async function call(method,url,body){const r=await fetch(url,{method,headers:{'Content-Type':'application/json',
  'X-Admin-Token':$('tok').value},body:body?JSON.stringify(body):undefined});
  let j={};try{j=await r.json()}catch(e){} return [r,j];}
$('go').onclick=async()=>{const u=$('uid').value.trim();const [r,j]=await call('POST','/attempt',u?{user_id:u}:{});
  if(!r.ok) $('result').textContent=j.message;};
$('who').onclick=async()=>{const [r,j]=await call('POST','/attempt',{identify:true}); if(!r.ok) $('result').textContent=j.message;};
$('reg').onclick=async()=>{const [r,j]=await call('POST','/register',{user_id:$('ruid').value.trim(),
  display_name:$('rname').value.trim(),consent:$('rcons').checked,mode:$('rmode').value});
  $('rmsg').textContent=r.ok?'Look straight at the camera and hold still...':j.message;};
async function loadUsers(){const [r,j]=await call('GET','/users');
  if(!r.ok){$('users').textContent=j.message||'-';return;}
  $('users').innerHTML=j.users.length?'<table>'+j.users.map(u=>`<tr><td>${esc(u.user_id)}</td><td>${esc(u.display_name)}</td>
   <td>${u.templates} tpl</td><td><button class="del" data-u="${esc(u.user_id)}">delete</button></td></tr>`).join('')+'</table>':'No registered users.';
  document.querySelectorAll('.del').forEach(b=>b.onclick=async()=>{if(b.textContent!=='sure?'){b.textContent='sure?';return;}
   const [r2,j2]=await call('DELETE','/users/'+encodeURIComponent(b.dataset.u)); if(!r2.ok) $('users').textContent=j2.message; usersSeen=-1;});}
function row(k,v){return `<tr><td>${k}</td><td>${v??'-'}</td></tr>`}
function idRows(id){if(!id) return ''; return row('identity',esc(id.mode))+row('user',esc(id.user_id||id.claimed_user))+
  row('match score',id.score==null?null:`${id.score} (&ge; ${id.threshold})`)+row('samples',id.samples)+row('embed',id.embed_ms==null?null:id.embed_ms+' ms');}
async function poll(){try{const s=await (await fetch('/status')).json(); const r=s.last_result;
 if(s.preview&&!$('cam').src){$('cam').src='/stream.mjpg';$('cam').style.display='';$('privacy').style.display='none';}
 if(!s.preview) $('privacy').innerHTML=s.camera_on?'Camera on &ndash; checking your face.<br>No image leaves this device.':
   'Camera is off until you start an attempt.<br>No image leaves this device.';
 $('tok').style.display=s.admin_token_required?'':'none';
 const busy=s.attempt_running||s.locked_for_s>0;
 $('go').disabled=busy;$('who').disabled=busy||!s.recognition||!s.users;$('reg').disabled=busy||!s.recognition;
 $('go').textContent=s.locked_for_s>0?`Locked (${Math.ceil(s.locked_for_s)} s)`:
   (s.attempt_running?`${s.purpose==='enroll'?'Registering':'Checking'}... ${s.attempt_valid}/${s.attempt_needed}`:'Start login attempt');
 if(!s.recognition) $('rmsg').textContent='Face recognition is off: '+(s.recognition_error||'disabled in the config');
 if(s.attempt_running) $('result').innerHTML=`<div class="big">${s.purpose==='enroll'?'Registering':'Checking'}...</div>${esc(s.hint)}`;
 else if(r) $('result').innerHTML=`<div class="big ${r.decision}">${r.decision}</div><table>`+
   row('score (live)',r.score_live)+row('threshold',r.threshold)+row('valid frames',`${r.frames_valid}/${r.frames_captured}`)+
   idRows(r.identity)+row('reason',esc(r.reason))+row('hint',esc(r.hint))+row('attempt time',r.duration_ms+' ms')+row('attempt id',r.attempt_id)+
   row('signed',r.signature?'Ed25519 '+r.key_id:'-')+'</table>';
 if(r&&r.attempt_id!==lastId){lastId=r.attempt_id; if(r.purpose==='enroll') $('rmsg').textContent=r.decision==='ENROLLED'?
   `Registered ${r.identity.user_id}.`:(r.hint||r.reason||r.decision); usersSeen=-1;}
 if(s.users!==usersSeen){usersSeen=s.users; loadUsers();}
 $('stats').innerHTML='<table>'+row('FPS',s.fps)+row('detect ms',s.detect_ms)+row('PAD ms',s.pad_ms)+
   row('CPU temp',s.cpu_temp_c==null?'-':s.cpu_temp_c+' &deg;C')+row('throttled',s.throttled)+row('model',s.model_version)+
   row('face recognition',s.recognition?s.recognition_model+' &middot; '+s.users+' user(s)':'off')+
   row('config',s.config_version)+row('mode',s.preview?'preview (images streamed)':'privacy')+
   row('camera',esc(s.camera_error)||(s.camera_on?'on':'off'))+'</table>';
}catch(e){} setTimeout(poll,500)}
poll();
</script></body></html>"""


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
                    users = [{k: u[k] for k in ("user_id", "display_name", "templates", "created_at", "last_login_at",
                                                "consent_version")} for u in state.identity.store.list_users()]
                    self._json(200, {"users": users})
            elif self.path.startswith("/stream.mjpg") and state.preview:
                self._stream()
            else:
                self.send_error(404)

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
                return self._json(423, {"message": f"Too many failed attempts - locked for {int(locked)} s."})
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
                                          consent_version=state.identity.consent_version if state.identity else None),
                        session_id, nonce)

        def do_DELETE(self):
            if not self.path.startswith("/users/"):
                return self.send_error(404)
            if not self._admin_ok():
                return
            if state.identity is None:
                return self._json(503, {"message": "face recognition is off"})
            from urllib.parse import unquote

            uid = unquote(self.path[len("/users/"):])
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


def draw(frame, face, obs, preview, attempt, last, info):
    img = frame.copy()
    h, w = img.shape[:2]
    if face is not None:
        x, y, bw, bh = (int(v) for v in face.box)
        if obs.reason == D.OK and preview is not None:
            live = preview >= info["threshold"]
            color, label = ((60, 180, 75) if live else (40, 40, 220)), f"{'live' if live else 'spoof?'} {preview:.2f}"
        else:
            color, label = (0, 165, 255), obs.reason.lower()
        cv2.rectangle(img, (x, y), (x + bw, y + bh), color, 2)
        cv2.putText(img, label, (x, max(18, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.rectangle(img, (0, 0), (w, 24), (24, 24, 24), -1)
    cv2.putText(img, f"{info['fps']:.1f} FPS | det {info['detect_ms']:.0f} ms | pad {info['pad_ms']:.0f} ms"
                f" | {'-' if info['temp'] is None else info['temp']} C", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
    banner = None
    if attempt is not None:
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
    ap.add_argument("--preview", action="store_true",
                    help="development view: camera always on, annotated video streamed to the browser")
    ap.add_argument("--no-web", action="store_true", help="do not start the web page / API")
    ap.add_argument("--show", action="store_true", help="also show frames in a desktop window on the Pi")
    ap.add_argument("--gpio", action="store_true", help="use LEDs on GPIO17/27 and a button on GPIO22")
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
    log_path = ROOT / cfg["logging"].get("attempts_log", "logs/attempts.jsonl")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    signer = DeviceSigner(ROOT / "keys")
    device_id, version = socket.gethostname(), code_version()
    state = SharedState(args.preview)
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
                print("[users] note: /register, /users and DELETE /users are open to the LAN; "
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

    if args.preview:
        first, _ = open_camera()
        camera_on = True
        pipe.warmup(first)
    else:
        pipe.warmup(np.zeros((height, width, 3), np.uint8))  # camera stays off until an attempt starts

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

    print(f"[app] camera={args.camera} {width}x{height} mode={'preview' if args.preview else 'privacy'} "
          f"model={pipe.model_version} config=v{pipe.config_version} code={version} "
          f"threshold={cfg['decision']['threshold']} key_id={signer.key_id} settings={pipe.settings}")
    attempt, meta, last, preview_score = None, {}, None, None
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
                    if args.preview and getattr(src, "failed", False) and time.monotonic() >= next_reopen:
                        next_reopen = time.monotonic() + 3  # camera gone: try to re-open it every 3 s
                        try:
                            src.close()
                            src.open()
                            print(f"[app] camera re-opened after: {e}")
                        except Exception as e2:
                            camera_error = f"{e} (re-open failed: {e2})"
            if frame is not None:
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
                preview_score = (obs.p_live if preview_score is None or obs.p_live is None
                                 else 0.6 * preview_score + 0.4 * obs.p_live)

            # 3. finish: camera off (privacy mode), identity step, sign, log, remember
            if attempt is not None and attempt.done():
                res = attempt.result()
                if camera_on and not args.preview:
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
                signed = signer.sign(res)
                if ident.purpose == I.LOGIN:
                    lockouts.register(ident.user_id, signed["decision"])
                with open(log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(signed) + "\n")
                who = signed.get("identity") or {}
                print(f"[{ident.purpose}] {signed['decision']} score={signed['score_live']} valid={signed['frames_valid']}/"
                      f"{signed['frames_captured']} reason={signed['reason']} {signed['duration_ms']} ms "
                      f"(camera start {meta['camera_start_ms']:.0f} ms)"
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
                want_jpeg = args.preview and state.clients > 0
            if frame is not None and (want_jpeg or args.show):
                img = draw(frame, face, obs, preview_score, attempt, last, info)
                if want_jpeg:
                    state.publish(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes())
                if args.show:  # local screen only - nothing leaves the device
                    cv2.imshow("Liveness check - press SPACE to start, Q to quit", img)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord(" "):
                        state.request()
                    elif key in (ord("q"), 27):
                        break
            with state.cond:
                state.status = {
                    "preview": args.preview, "camera_on": camera_on,
                    "fps": round(fps, 1), "detect_ms": round(info["detect_ms"], 1), "pad_ms": round(info["pad_ms"], 1),
                    "cpu_temp_c": health["cpu_temp_c"], "throttled": health["throttled"],
                    "model_version": pipe.model_version, "config_version": pipe.config_version,
                    "code_version": version, "key_id": signer.key_id,
                    "camera_error": camera_error, "attempt_running": attempt is not None,
                    "attempt_valid": attempt.valid_frames if attempt else 0,
                    "attempt_needed": attempt.frames_needed if attempt else 0,
                    "hint": attempt.last_hint() if attempt else "", "locked_for_s": round(lockouts.locked_for(), 1),
                    "purpose": ident.purpose if attempt else None,
                    "recognition": state.identity is not None, "recognition_error": recognition_error,
                    "recognition_model": state.identity.model if state.identity else None,
                    "users": state.identity.store.count_users() if state.identity else 0,
                    "admin_token_required": state.admin_token is not None,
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
