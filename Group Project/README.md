# Anti-Spoofing Login – Edge Liveness Detection on Raspberry Pi 3

COS40007 Artificial Intelligence Engineering – Group 3

A camera-based login check that tells a live person apart from a printed photo, a photo on a screen or a replayed video. The anti-spoofing model runs on a Raspberry Pi 3 with a Pi camera (or USB webcam); a web login page and a backend API combine its result with the password check.

> **Hardware change (DD9, 29/11/2026):** Group Task 1 planned a Raspberry Pi 5. We could not afford one (Pi 5 prices rose several times in 2026), so the project runs on the Raspberry Pi 3 the team already owns. The latency targets are unchanged and the Pi 3 results are reported against them – see `docs/project-documentation.md` (DD9).

![System blueprint](docs/architecture/system_blueprint.png)

## Results (final report, 10/12/2026)

| What | Result |
|---|---|
| Speed on the Raspberry Pi 3 | PAD 29 ms per frame, about 1 s per login attempt (targets: 50 ms, 2 s) |
| Pre-trained MiniFASNetV2 (on the Pi, threshold 0.50) | accepts 41.0 % of attacks, rejects 13.1 % of real faces* |
| Team model v0.3.0 (threshold 0.949) | accepts 20.0 % of attacks, rejects 5.6 % of real faces* (phone screens 0.6 %) |
| Colour LBP + SVM baseline | accepts 5.0 % of attacks, but rejects 21.0 % of real faces* |
| Pi-camera test (120 attempts, one person) | pre-trained V2: 0/40 attacks accepted, 0/20 real faces rejected; team v0.3.0: 5/40 attacks accepted (5/10 replayed videos) → **V2 stays deployed** (DD15) |
| Security | Ed25519-signed results bound to a single-use nonce, AES-256-GCM face templates, scrypt passwords, lockout and OTP fallback |

\* CelebA-Spoof intra-test, 14,521 photos through the Pi's own face detection and crop – `docs/training/v0.3.0/team-model-results.md`.
Pi-camera reports: `docs/edge/results/`; the final model choice is decision DD15 in `docs/project-documentation.md`.

## Repository structure

```
.github/workflows/   (repo root) group-project-ci.yml (lint + tests), train.yml (Task 2), retrain.yml (Task 3)
configs/             Versioned edge configuration (model version, threshold, preprocessing, retry limit)
dvc.yaml, params.yaml  Task 3 DVC pipeline (preprocess → train → evaluate → monitor) and its parameters
data/                DVC pointers (raw.dvc, new.dvc) + data/specs – datasets and face images are never committed
docs/                Project documentation, architecture diagram, Jira import, task reports
  task1/             Group Task 1 – System Blueprint & Project Planning
src/preprocessing/   Shared preprocessing (used for training and on the Pi)
src/training/        Training and evaluation code
src/mlops/           Task 3 retraining & monitoring pipeline (drift, champion–challenger, dashboard)
artifacts/, monitoring/  Pipeline outputs: metrics, model card, metadata, reports, logs, alerts
src/edge/            Raspberry Pi service: capture, inference, decision engine
models/              Model cards and licences (weights come from GitHub Releases, not git)
scripts/             Raspberry Pi setup and autostart scripts
tools/               Model export tools (run on a PC)
src/backend/         Backend authentication API
web/                 Web login prototype
tests/               Automated tests
```

## Team

| Member | Roles |
|---|---|
| Dinh Phu Nguyen | Scrum Master, ML engineer, edge/embedded engineer, data, web/backend, QA, documentation, MLOps & DevOps lead |
| Phuc Lam Nguyen | Research and data support |

## Working rules

- `main` is protected: changes arrive through pull requests with one review and passing CI.
- Branch names and commit messages start with the Jira key, e.g. `feature/SCRUM-23-pi-capture`, `SCRUM-23: add picamera2 capture`.
- Releases are tagged `vMAJOR.MINOR.PATCH`.
- Never commit datasets, face images, model weights or secrets (see `.gitignore`). Data and weights are versioned with DVC.

## Links

- Jira board: https://group3-cos40007.atlassian.net/jira/software/projects/SCRUM/boards/1
- Project documentation: `docs/Project_Documentation.docx` (Markdown copy: `docs/project-documentation.md`)
- Group Task 1 report: `docs/task1/`
- Raspberry Pi edge service – setup and run guide: `docs/edge/raspberry-pi-3-setup.md`
- Liveness evaluation on the Pi (APCER / BPCER, thresholds, active challenge): `docs/edge/evaluation.md`
- Web login + backend (password, Pi face check, signed-result verification, one-time-code fallback): `docs/backend/web-login.md`
- Retraining & monitoring pipeline (Group Task 3): `docs/mlops/README.md`, dashboard `monitoring/reports/monitoring_dashboard.html`
- Team PAD model on CelebA-Spoof vs the pre-trained MiniFASNetV2 and LBP + SVM: `docs/training/README.md`, results `docs/training/v0.3.0/team-model-results.md` (v0.3.0) and `docs/training/team-model-results.md` (v0.2.0)
- Privacy impact assessment: `docs/privacy/privacy-impact-assessment.md`
