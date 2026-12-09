# Registered users on the edge node (face registration + recognition)

Up to config v6 the Pi answered one question: *is a live person in front of the camera?* (liveness /
presentation attack detection). It did not know **who** the person was, so any live face passed. Config v7
adds registration of many users and a second question, *is it the registered person?*, without weakening
the first: a face is only matched or registered after it has passed the liveness check.

```
camera ─► YuNet ─► quality (+ frontal pose at registration) ─► MiniFASNet p_live per frame
                                     │ valid frames: face region kept in RAM
attempt ends ─► liveness decision (median p_live ≥ 0.50)
                 │ not PASS → SPOOF_SUSPECTED / RETRY / TECH_FAILURE (no matching, nothing stored)
                 ▼ PASS
       pick 3 (login) or 5 (registration) frames that each scored live, sharpest first
       re-detect landmarks on the full-resolution face region ─► align 112×112 ─► SFace 128-d
       all pairs must agree (cosine ≥ 0.5)            else RETRY INCONSISTENT_FACE
                 ▼
   login 1:1 (user_id)   : cos(probe, user's templates) ≥ 0.363 ? PASS : NO_MATCH
   login 1:N (identify)  : best user ≥ 0.363 and ≥ 0.05 above the runner-up ? PASS : NO_MATCH
   registration          : consent → no other user matches (else DUPLICATE)
                           → 'add' mode must match the same user (else IDENTITY_MISMATCH)
                           → template = mean of 5 embeddings, AES-256-GCM encrypted → ENROLLED
```

## Model choice

| Option | Size / cost | Accuracy (LFW) | Licence | Verdict |
|---|---|---|---|---|
| **SFace** (OpenCV Zoo `face_recognition_sface_2021dec.onnx`) | 9.7 M params, 36.9 MB; 23 ms/face on the dev PC (2 threads), estimated ~0.2 s on the Pi 3 | 99.60 % (cosine threshold 0.363) | Apache-2.0 | **Used.** Same project family as YuNet, runs in ONNX Runtime, reference thresholds published |
| EdgeFace-XS (Idiap) | 1.77 M params, 154 MFLOPs | 99.73 % | CC BY-NC-SA 4.0 | Faster and smaller, but non-commercial licence; candidate for a later comparison |
| InsightFace `buffalo_s/l` (ArcFace) | 13–326 MB packs | 99.7–99.8 % | Pretrained models non-commercial research only | Not used |

SFace numbers on harder sets (OpenCV docs): CALFW 93.95 %, CPLFW 91.05 %, AgeDB-30 94.90 %, CFP-FP 94.80 %.
Our ONNX Runtime run gives the same embeddings as `cv2.FaceRecognizerSF` (max difference 3e-6) and our
alignment (`recognition.similarity_transform`) produces the same 112×112 crop as `FaceRecognizerSF.alignCrop`.

**Landmark refinement.** The live loop detects faces on a 240-px copy of the frame (needed for speed on the
Pi 3). Those landmarks are a few pixels off at full resolution; on the test images the embedding from them
had cosine 0.85 to the one from full-resolution landmarks. Re-detecting on the full-resolution face region
(2× the face box) brings this to 0.92–0.98 for ~7 ms per sample on the dev PC, so it is done only for the
3–5 frames that get embedded.

## Registration rules (why each one)

| Rule | Reason |
|---|---|
| Express consent (`"consent": true`, consent text version stored per user) | A face template is biometric, i.e. sensitive information under the Australian Privacy Act; consent must be informed, voluntary, current and specific (OAIC) |
| Liveness check must PASS before anything is stored | Otherwise someone could register another person's photo as "their" face |
| Only frames that individually scored live are embedded | A photo shown for a few frames of an otherwise live attempt cannot become the template |
| Stricter capture: face ≥ 100 px, yaw ≤ 0.25, roll ≤ 25° | Better templates; the reference is what every later login is compared to |
| 5 samples averaged, every pair cosine ≥ 0.5 | Averages out landmark and lighting noise; refuses an attempt where the face changed |
| Duplicate check against all other users | One person cannot hold several accounts; the other account's name is logged on the Pi, never returned |
| `mode: "add"` (up to 5 templates per user) only if the new face matches that user | Users can add glasses / other lighting, but nobody can attach their own face to someone else's account |
| Templates tagged with the model name | Embeddings of different models are not comparable; a model change means re-registration |

## Logging in: 1:1 or 1:N

- **1:1 (recommended for login)** – the user types a user ID (later: the backend sends it after the
  password step) and the face is compared with that user's templates only. The false match risk stays
  the same however many users are registered.
- **1:N (`identify`)** – the face is compared with every user. If each comparison has false match rate
  FMR, the chance of matching *someone* grows roughly as `1 − (1 − FMR)^N` (NIST's binomial model of FPIR),
  so 1:N is kept for small groups / kiosks and also requires a 0.05 margin over the second-best user.
- **Lockout per user** – 3 rejected attempts in a row (`SPOOF_SUSPECTED`, `NO_MATCH`, failed challenge)
  lock *that* user ID for 5 minutes (`decision.LockoutBook`); liveness-only and 1:N logins share a
  device-wide limiter. Before v7 one limiter locked everyone. Since v10, `RETRY` / `TECH_FAILURE` do not
  count (no decision was made), each login result says how many rejections are left, and an administrator
  can lift a lock early (`DELETE /users/<id>/lock`).

## What is stored, where

| File | Content | Protection |
|---|---|---|
| `userdata/users.db` (SQLite) | `users`: user ID, display name, consent version + time, created / last login, login count. `templates`: one row per registration, 128-d template **encrypted**, quality numbers (samples, consistency, live score). `events`: register / add / duplicate / login / delete audit trail | Folder 700, file 600, git-ignored; `secure_delete` overwrites deleted rows |
| `keys/template_key.bin` | 32-byte AES-256-GCM key, created on first start | Mode 600, git-ignored, never leaves the Pi. The user ID, template ID and model are bound in as associated data, so a template copied to another user's row does not decrypt |
| `logs/attempts.jsonl` | Every signed result, now with `purpose` (`login` / `enroll`) and `identity` (mode, user, match score) | No images, no templates |

No face image is ever written: the face regions of an attempt stay in RAM and are dropped when it ends.
Templates are still treated like images, because template-inversion attacks can rebuild a face that
matches a leaked embedding. **Back up `users.db` and `template_key.bin` together** (without the key the
database is useless) and keep the backup encrypted.

ISO/IEC 24745 asks templates to be irreversible, unlinkable and renewable. Renewable: yes (delete and
re-register, or add templates). Unlinkable across devices: partly (each Pi has its own key). Irreversible:
no – that needs cancelable biometrics or homomorphic matching, listed under next steps.

## Using it

```bash
python -m src.edge.fetch_models        # adds face_recognition_sface_2021dec.onnx (36.9 MB, sha256 checked)
python -m src.edge.app --camera usb    # page tabs: Log in (User ID / Identify me), Register, People
python -m src.edge.users list          # also: show USER_ID, delete USER_ID, events -n 30
ASL_ADMIN_TOKEN=some-secret python -m src.edge.app --camera usb   # /register, /users, DELETE need the token
```

API: `POST /register {"user_id", "display_name", "consent": true, "mode": "new"|"add"}`,
`POST /attempt {"user_id"}` (1:1) or `{"identify": true}` (1:N), `GET /users`, `DELETE /users/<id>`.
New decisions: `ENROLLED`, `DUPLICATE`, `IDENTITY_MISMATCH` (registration) and `NO_MATCH` (login);
new RETRY reasons `NOT_ENOUGH_SAMPLES`, `INCONSISTENT_FACE`, `FACE_NOT_FRONTAL`.

## Checked so far (dev PC, OpenCV 4.10, ONNX Runtime 1.32 – the Pi's versions)

Videos made from the Silent-Face sample images (`image_T1` real face, `image_F1` printed photo), app run
end-to-end through the HTTP API:

| Step | Result |
|---|---|
| Register `alice` from the live video | `ENROLLED`, 5 samples, consistency 0.95, embedding step 235 ms |
| Register without consent | HTTP 400, camera not started |
| Login as `alice` (1:1) / Identify (1:N) | `PASS`, match 0.998, 3 samples, ~150 ms identity step |
| Same face registers as `alice2` | `DUPLICATE` |
| `alice` adds a second template | `ENROLLED` (matched the first one) |
| Printed photo logs in as `alice` | `SPOOF_SUSPECTED`, identity never computed |
| Printed photo registers as `mallory` | `RETRY` `FACE_NOT_FRONTAL` (the photo is turned ~22°), nothing stored |
| Admin token set: `/users`, `/register`, `DELETE` without it | HTTP 401 |

The match score 0.998 is high because the login video is the same photo as the registration video; real
re-captures of a person will score lower. **To do on the Pi 3**: `python -m src.edge.selftest` now prints
the SFace time per face, and every result has `identity.embed_ms`; record both for the report.

## Next steps

1. **Calibrate the threshold on our own data** – each team member registers, then 20 logins each
   (genuine pairs) and logins under each other's user ID (impostor pairs); choose the threshold for
   FMR ≤ 0.1 % and report FNMR. 0.363 is the LFW operating point, not ours.
2. Backend integration: the backend sends `user_id` with the nonce after the password step (1:1), so the
   face confirms the account instead of replacing the password.
3. Many Pis: move the template store to the backend (encrypted, per-device keys) or keep templates on the
   device the user registered on; for thousands of users SQLite + a numpy dot product is enough
   (< 1 ms per 1,000 templates), an ANN index (e.g. FAISS) only matters at ~10^5 users.
4. Re-check fairness (FNMR / FMR per group) when the team test set exists; try EdgeFace or an INT8 SFace
   if the Pi 3 identity step is too slow; template protection (cancelable biometrics) for irreversibility.

Sources: OpenCV DNN face tutorial and OpenCV Zoo SFace page (accuracy, thresholds); EdgeFace (Idiap, IEEE
T-BIOM 2024); InsightFace README (model licence); OAIC guidance on biometrics and facial recognition;
ISO/IEC 24745; FIDO Biometrics Requirements (multiple templates, rate limits); NIST "Relating 1:1 and 1:N
false positive rates"; template-inversion papers (e.g. arXiv 2411.03960, NeurIPS 2023).
