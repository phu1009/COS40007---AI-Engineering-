# Privacy impact assessment – Anti-Spoofing Login (prototype)

COS40007 Group 3 · version 1 · December 2026 · living document (update when the design changes)

This follows the structure of the OAIC *Guide to undertaking privacy impact assessments* and its
facial recognition guidance (July 2026). It is a student assessment of a prototype, not legal advice.

## 1. What the system does

A person signs in with a user name and password, then a Raspberry Pi 3 with a USB camera checks that a
live face (not a photo, screen or video) is in front of it and that it is the account's registered face
(1:1). The Pi signs the result; the backend verifies it and opens a session. If the camera cannot decide
(technical problem), a one-time code is offered; after a rejected face (spoof, other person) it is not.

## 2. Personal information handled

| Information | Where | Form | Kept | Who can see it |
|---|---|---|---|---|
| User name, display name, role | backend `userdata/backend.db` | plain | until the account is deleted | the person, administrators |
| Password | backend | scrypt hash | until changed / deleted | nobody (hash only) |
| Face template (128 numbers per sample, up to 5) | Pi `userdata/users.db` | AES-256-GCM, key on the Pi | until the person or an admin deletes it | nobody directly; used for matching |
| Face photo, 112×112 per sample (optional, separate consent) | Pi | AES-256-GCM | until withdrawn, sample or account deleted | the person, administrators (each view logged) |
| Consent record (version, time) | Pi | plain | with the face | administrators |
| Live camera frames | Pi RAM; camera view streams them to browsers on the same network | JPEG stream | not stored | anyone on the hotspot while a page is open (privacy mode: nobody) |
| Attempt results (decision, scores, timings, signed) | Pi `logs/attempts.jsonl`, backend audit | no images | no limit set (see R10) | administrators |
| Audit log (sign-in steps, IP address, admin actions) | backend | plain | no limit set (see R10) | the person (own activity), administrators |
| One-time codes | backend console + `logs/backend/otp_outbox.log` (prototype delivery) | plain | 5 min validity, file not cleaned | whoever runs the backend |
| Evaluation attempts of team members (`src.edge.collect`) | `logs/eval/*.jsonl` | scores and labels, pseudonymous subject id, no images | until the report is final | the team |
| Training data (CelebA-Spoof, public research set) | GitHub Actions runner only, never in the repo | images | deleted with the runner | – |

## 3. Legal frame

- **Australia (Swinburne):** biometric templates and biometric information used for automated
  verification or identification are *sensitive information* under the Privacy Act 1988; collection needs
  consent (APP 3), a collection notice (APP 5), use only for the stated purpose (APP 6), accuracy and bias
  checks (APP 10) and security plus deletion when no longer needed (APP 11). The OAIC recommends a PIA
  before using facial recognition.
- **Vietnam (where the prototype runs):** the Law on Personal Data Protection (No. 91/2025/QH15) and
  Decree 356/2025/ND-CP apply from 1 January 2026; biometric data is *sensitive personal data*.

## 4. Privacy by design already in the prototype

1. **On-device biometrics:** faces are processed on the Pi; templates and photos never leave it. The backend
   holds no images or templates (DD1, DD7).
2. **Separate, specific consent:** registering a face needs a consent box that says what is stored; keeping
   photos needs a second, optional box. Without consent nothing is registered.
3. **1:1 verification by default**, no emotion or attribute inference (literature review decision).
4. **Encryption and integrity:** AES-256-GCM templates and photos bound to user and sample; Ed25519-signed,
   nonce-bound results; pinned device key; fail closed.
5. **Control for the person:** *Your face data* shows the samples; *Delete my photos* withdraws the photo
   consent; *Delete account* removes the face on the Pi first, then the account.
6. **Accountability:** every admin action and every view of someone's face photos is in the audit log.
7. **Fallback:** a one-time code when the camera cannot decide, so a technical problem does not lock a
   person out; rejected faces get no fallback (security).

## 5. Risks and what to do about them

| # | Risk | Now | Residual | Recommendation |
|---|---|---|---|---|
| R1 | Pi SD card stolen → templates / photos | encrypted, but the key file is on the same card | medium | key in a separate secure element or entered at boot; full-disk encryption |
| R2 | Live view seen by others on the network | team hotspot only; `--privacy` mode exists | low (prototype) / high (shared Wi-Fi) | HTTPS and sign-in for the view, or privacy mode, outside the lab |
| R3 | Stored face photos reused for a printed-photo attack | optional, encrypted, admin-only, views logged | low | keep photos off by default in a deployment (`enrollment.keep_photos: false`) |
| R4 | Live score on screen lets someone tune a spoof | hotspot only | low | `runtime.idle_score: false` on any open network |
| R5 | Function creep (1:N identification, tracking) | 1:N only on request, liveness first | low | keep 1:1; document any new purpose and ask for new consent |
| R6 | Unequal error rates (some people rejected more often) | team model on CelebA-Spoof: real faces marked *pale skin* rejected 15.9 % vs 5.4 % for the rest, eyeglasses 7.5 %, hats 8.4 % (`docs/training/team-model-results.md`); per subject and lighting on the team test set (`src.edge.evaluate`) still to record | medium | add more varied faces to training, re-check per group; fallback for technical failures; administrator help |
| R7 | Misuse of the admin console | role check, token stays server-side, audit | low | two administrators, review the audit log |
| R8 | Passwords and session cookies over plain HTTP | local network only | high outside the lab | HTTPS for the backend and the Pi API |
| R9 | Someone locks another person's face check | lock only after 3 rejected checks, per user, 5 min, admin unlock | low | – |
| R10 | Logs kept forever | not cleaned | medium | delete audit and attempt logs after 90 days; one-time-code file after each run |
| R11 | Team members' evaluation data | consent flag required, no images, pseudonymous ids | low | delete `logs/eval` after the final report |
| R12 | Training data licence (CelebA-Spoof: non-commercial research) | used for coursework only | low | a commercial use would need another dataset |

## 6. Rights of the person

| Right | How |
|---|---|
| Be told (APP 5) | consent text at *Create account*; this document |
| Access (APP 12) | *Your face data* (samples and photos), *Recent activity* |
| Correction (APP 13) | add a face sample; an administrator can delete a wrong sample |
| Withdraw consent / delete | *Delete my photos*, *Delete account* (face deleted on the Pi first) |
| Not use biometrics | an administrator can create an account without a face (one-time code) |

## 7. Conclusion

For a lab prototype on a private hotspot the remaining risks are acceptable. Before any real use, R1,
R2, R8 and R10 must be fixed, and R6 must be measured on the people who will actually use the system.

## Sources

- OAIC, *Facial recognition technology: a guide to assessing the privacy risks* (July 2026) and
  *Guide to undertaking privacy impact assessments*.
- OAIC, *APP Guidelines, Chapter 3 – APP 3* (v1.2, May 2026).
- Law No. 91/2025/QH15 on Personal Data Protection (Vietnam) and Decree 356/2025/ND-CP.
- Zhang et al., *CelebA-Spoof*, ECCV 2020 (dataset licence).
