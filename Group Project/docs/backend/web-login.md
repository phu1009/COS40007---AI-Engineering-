# Web login with the Raspberry Pi face check

The prototype the project brief asks for: one web page where people create an account, register their
face on the Pi camera, sign in with password + live face, and manage or delete their account - with a
backend API that checks every Pi result, as designed in Group Task 1 (login sequence, DD6, DD7).

```
browser ──password──▶ backend ──session_id + nonce + user──▶ Pi edge service
   ▲                    │  ◀──────── signed result (Ed25519) ───────┘
   └── signed in ◀──────┘  checks signature, nonce, device, user; audit log (no images)
```

## Run it

Two programs, in two terminals (both on the Pi, or the backend on a laptop with `pip install pyyaml
cryptography`). Use the same secret in both, so that only the backend can register or delete faces:

```bash
cd ~/asl/"Group Project" && source .venv/bin/activate
export ASL_ADMIN_TOKEN='choose-a-long-random-secret'

# terminal 1 - the Pi edge service (camera, liveness, face templates)
python -m src.edge.app --camera usb

# terminal 2 - the backend + web page; once: pin the Pi's key (compare the key_id with the Pi's)
python -m src.backend.admin trust-device http://asl-pi.local:8000
python -m src.backend.app                          # open http://asl-pi.local:8080
```

People then do everything on the page. `trust-device` prints the Pi's `key_id`; compare it with the key
id the Pi prints when it starts (and in `selftest`) before answering `y`: from then on only results
signed by that key are accepted. Administrators still have `python -m src.backend.admin list | audit |
unlock USER | delete USER | rename OLD NEW | add-user ... | sync-names`. `rename` changes a user
name and keeps the password, face, role and history (restart the backend afterwards). `sync-names` sends each account's display name
to the Pi (`PATCH /users/<face id>`), e.g. for accounts created before names were sent. A face registered
on the Pi's own Register tab has no web account until an administrator links it:
`python -m src.backend.admin add-user NAME --face-id ID`. Settings are in `configs/backend_config.yaml`.

## Administration (`/admin`)

One page for everything an administrator manages; the Pi's own page (port 8000) only shows the camera
and the device (its Register and People tabs come back with `--local-admin`, for a Pi without backend).

- **Who:** accounts with the role `admin`. The first one is set on the backend:
  `python -m src.backend.admin set-role phu admin`; after that, admins change roles on the page. An admin
  signs in like everyone else (password + face) and then opens *Admin console*. The Pi's admin token stays
  on the backend; the browser never sees it.
- **Overview:** accounts, administrators, faces on the device, faces without an account, locked accounts
  (by password, and face checks paused on the Pi), people who agreed to photos, and the device (online,
  model, config, challenge).
- **Accounts:** search; per account its face samples (photos if kept, otherwise "template only"), last
  sign-in, status and activity. Unlock the password, unlock the face check on the Pi (after 3 rejected
  checks in a row; `admin_unlocked_face` in the audit log), make administrator / user, set a temporary
  password, delete one sample, delete the photos (templates stay), delete the account with its face data.
  Not on yourself.
- **Faces without an account** (registered on the Pi directly): see their samples, give the face to an
  existing account that has none on the device (e.g. the first administrator, made with `add-user` and no
  face; `admin_attached_face`), create an account for the face (user name + temporary password), or delete
  the face from the device.
- **Audit log:** every sign-in step and every administrator action (`admin_*`, with who did it). Opening a
  person's face samples is logged too (`admin_viewed_face`), because photos are personal data.

## Sample photos (optional, separate consent)

Templates (128 numbers) are enough to sign in; photos are only for people to recognise which face belongs
to which account. A photo is kept only when the person ticks the optional box at *Create account*:

- what: the 112×112 aligned face crop of each sample (the image the template was made from), JPEG;
- where: on the Pi, AES-256-GCM encrypted with the template key, deleted with the sample or the account;
- who sees it: the person on their account page (*Your face data*) and administrators on `/admin`,
  served with `Cache-Control: no-store`;
- withdrawing: *Delete my photos* (or an administrator) deletes the photos at once and keeps the
  templates, so signing in still works. `enrollment.keep_photos: false` in the Pi config turns photos off
  for everyone.

This extends Group Task 1 DD7 ("no raw images"): logs and the backend still hold no images; the only
stored images are these consented, encrypted crops on the device. A stored face photo is exactly what a
printed-photo attack needs, which is one more reason to keep it optional, encrypted and admin-only.

## Create account

1. **Account** – user name (3–32 lowercase letters, digits, `.`, `_`, `-`), optional display name,
   password (8+ characters, not the user name) and a consent box that says what is stored and that it
   can be deleted.
2. **Face** – the backend asks the Pi to register a face under a **random face id** (`u-xxxxxxxxxx`)
   with the person's display name (shown in the Pi's People list) and the same liveness check as a login
   (`POST /register`). The user name and password stay on the backend. The Pi
   refuses photos and screens, a face that is already registered to another account (`DUPLICATE`), and
   asks again when the face is too small, turned or blurred.
3. **Done** – only when the Pi's signed `ENROLLED` result for exactly that face id verifies is the
   account created (password stored as scrypt hash) and the person signed in. A failed registration
   leaves nothing behind; there is no one-time-code shortcut for registering.

## Signed-in page

A full-width overview: the welcome line with *Add a face sample* and *Sign out*, one row of figures for
this sign-in (method, live score, face match, signature verified with the device key, device and model,
session end), then *Recent activity*, *Change password* and *Delete account* side by side (stacked on
phones).

- **Add a face sample** – another registration in "add" mode (other light, glasses); the Pi accepts it
  only if it matches the person's existing face (`IDENTITY_MISMATCH` otherwise), up to 5 samples.
- **Change password** – needs the current password.
- **Your face data** – the number of samples and, if kept, their photos; *Delete my photos* withdraws the
  photo consent. An account without a face on the device (made by an administrator, or its face was
  deleted on the Pi) signs in with the one-time code and gets *Register my face* here: consent, then the
  same live registration as *Create account* under a new face id; the account uses it once the signed
  `ENROLLED` result verifies.
- **Delete account** – needs the password; the name, face templates, photos and consent record are deleted
  on the Pi first (`DELETE /users/<face id>`), then the account. If the Pi cannot be reached nothing is deleted,
  so no face data is left behind without an account.

## What happens

1. **Password** – checked against a scrypt hash. A wrong user name and a wrong password get the same
   answer; 5 wrong passwords lock the account for 15 min, and one address may try 30 times per 15 min.
2. **Face** – the backend creates a random nonce and asks the Pi for a 1:1 check of the account's face
   (`POST /attempt` with `session_id`, `nonce`, `user_id`). The page shows the Pi's hints (or challenge
   requests) while the check runs.

   *Live view:* when the Pi runs in camera view, the camera window shows the Pi's live view from the
   moment the page opens (`GET /api/camera`), so people line up their face while typing the password. It
   is marked "Live, not recorded", stops while the tab is hidden and after signing in (the Pi switches the
   camera off 30 s later), and shows the face box with its liveness score (`runtime.idle_score`). In privacy mode, or with the
   Pi offline, the window says so instead of staying black.

   *This device:* a grey band under the camera shows the Pi's figures, as on its own page (frame rate,
   face detection and liveness ms, CPU temperature, power / throttling, camera, mode, challenge, models,
   config), plus the device id and whether its signing key is pinned. Refreshed every 2 s from
   `GET /api/camera` while the page is open; hidden after signing in.
3. **Verify** – the Pi's result is trusted only if all of these hold (`src/backend/security.py`):
   it comes from the pinned device and its Ed25519 signature verifies with the pinned key; it carries this
   login's `session_id` and `nonce`; the nonce is less than 120 s old and used for the first time; it is a
   1:1 login result whose matched face is this account's face; its timestamp is within 5 min of the
   backend clock. Anything else ends the login (fail closed) and is written to the audit log as
   `result_rejected`.
4. **Decide**

| Pi result | Backend |
|---|---|
| PASS | signed in (session cookie: random, HttpOnly, SameSite=Strict, 30 min) |
| SPOOF_SUSPECTED, NO_MATCH, failed challenge | may try again (3 face checks per login); **never** the one-time code |
| the 3rd rejection in a row (Pi lockout) | login ends; the page counts down the 5 min and *Start again* waits for it |
| RETRY (no face, too dark, ...) | try again with the Pi's hint; does not count towards the lockout; after 3, the one-time code |
| TECH_FAILURE, Pi not reachable, no result in 30 s | try again; after 3, the one-time code |
| unverifiable result | login ends, no fallback, `result_rejected` in the audit log |

   Each failure shows what to do (light, distance, look as when registered), the device's result with
   its scores, and how many rejected checks are left before the lockout.
5. **One-time code** – the fallback when the face check cannot run (accessibility, broken camera). A
   6-digit code, valid 5 min, 3 tries. *Prototype delivery:* the code is printed in the backend console
   (the terminal running `python -m src.backend.app`, as `[otp] ... one-time code for phu: 123456`) and written to
   `logs/backend/otp_outbox.log` (`tail -n 1 logs/backend/otp_outbox.log`) instead of a text message or
   e-mail.
6. **Audit** – every step (password, face started, face result with scores, sign-in method, rejected
   results, codes sent) is stored in `userdata/backend.db`; `admin audit` prints it and the signed-in page
   shows the person's recent activity. No images or templates reach the backend.

## Evidence for the report

The signed-in page shows the method (password + face / one-time code), the liveness and face-match scores
with their thresholds, "Result signature: Verified" with the device key id, and the recent activity.
The audit log (`python -m src.backend.admin audit`) records the rejected and failed attempts, for example
three `SPOOF_SUSPECTED` results for a phone photo followed by `login_failed` with no code offered.
`tests/test_backend.py` (46 tests) covers faces for accounts without one (Register my face, admin link), the device lockout (countdown, no fallback, administrator
unlock), the failure hints, the live view in camera / privacy mode, edited results (score, match, nonce, device), a replayed
result, an expired nonce, clock skew, wrong passwords and lockout, the fallback rules, session expiry,
registration (bad input, spoof, duplicate face, device offline, result for another face id), adding a
face sample, changing the password, deleting the account with its face data, the photo consent, and the
admin console (only admins, no self-demotion / self-deletion, unlock, roles, password reset, sample and
photo deletion, linking a face, device offline, audit of photo views).

## Limits of the prototype

- Plain HTTP on the local network: a deployment would serve the page and the Pi API over HTTPS.
- Sessions and logins in progress are kept in memory: restarting the backend signs everyone out.
- The one-time code is not sent by SMS or e-mail (see above).
- The backend trusts one Pi; more devices would need one `trust-device` each and a device choice per login.
- Without `ASL_ADMIN_TOKEN` the Pi's own page (port 8000) can still register and delete faces from the
  local network; set the token on both programs for anything beyond a demo.
