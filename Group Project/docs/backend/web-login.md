# Web login with the Raspberry Pi face check

The prototype the project brief asks for: a web login page and a backend API that combine the password
with the Pi's live-face check, as designed in Group Task 1 (login sequence, DD6, DD7).

```
browser ──password──▶ backend ──session_id + nonce + user──▶ Pi edge service
   ▲                    │  ◀──────── signed result (Ed25519) ───────┘
   └── signed in ◀──────┘  checks signature, nonce, device, user; audit log (no images)
```

## Run it

On the Pi, the edge service as usual (`python -m src.edge.app --camera usb`), with each person's face
registered on its *Register* tab. On the laptop (Python 3.11+; or on the Pi itself):

```bash
cd "Group Project"
pip install pyyaml cryptography                  # the Pi's .venv already has both
python -m src.backend.admin trust-device http://asl-pi.local:8000
python -m src.backend.admin add-user phu --face-id s105027282 --name "Dinh Phu Nguyen"
python -m src.backend.app                         # open http://localhost:8080
```

`trust-device` prints the Pi's `key_id`; compare it with the key id the Pi prints when it starts (and in
`selftest`) before answering `y`: from then on only results signed by that key are accepted.
`--face-id` is the user id the person registered with on the Pi. An account without `--face-id` signs in
with password + one-time code. Other commands: `list`, `device`, `audit [USER]`, `passwd USER`,
`set-face USER FACE_ID`, `unlock USER`, `delete USER`. Settings are in `configs/backend_config.yaml`.

## What happens

1. **Password** – checked against a scrypt hash. A wrong user name and a wrong password get the same
   answer; 5 wrong passwords lock the account for 15 min, and one address may try 30 times per 15 min.
2. **Face** – the backend creates a random nonce and asks the Pi for a 1:1 check of the account's face
   (`POST /attempt` with `session_id`, `nonce`, `user_id`). The page shows the Pi's live camera view and
   its hints (or challenge requests) while the check runs.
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
| RETRY (no face, too dark, ...) | try again with the Pi's hint; after 3, the one-time code |
| TECH_FAILURE, Pi not reachable, no result in 30 s | try again; after 3, the one-time code |
| unverifiable result | login ends, no fallback, `result_rejected` in the audit log |

5. **One-time code** – the fallback when the face check cannot run (accessibility, broken camera). A
   6-digit code, valid 5 min, 3 tries. *Prototype delivery:* the code is printed in the backend console
   and written to `logs/backend/otp_outbox.log` instead of a text message or e-mail.
6. **Audit** – every step (password, face started, face result with scores, sign-in method, rejected
   results, codes sent) is stored in `userdata/backend.db`; `admin audit` prints it and the signed-in page
   shows the person's recent activity. No images or templates reach the backend.

## Evidence for the report

The signed-in page shows the method (password + face / one-time code), the liveness and face-match scores
with their thresholds, "Result signature: Verified" with the device key id, and the recent activity.
The audit log (`python -m src.backend.admin audit`) records the rejected and failed attempts, for example
three `SPOOF_SUSPECTED` results for a phone photo followed by `login_failed` with no code offered.
`tests/test_backend.py` (17 tests) covers edited results (score, match, nonce, device), a replayed
result, an expired nonce, clock skew, wrong passwords and lockout, the fallback rules and session expiry.

## Limits of the prototype

- Plain HTTP on the local network: a deployment would serve the page and the Pi API over HTTPS.
- Sessions and logins in progress are kept in memory: restarting the backend signs everyone out.
- The one-time code is not sent by SMS or e-mail (see above).
- The backend trusts one Pi; more devices would need one `trust-device` each and a device choice per login.
