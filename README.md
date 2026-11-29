# COS40007 – Artificial Intelligence Engineering

[![Train ML Model](https://github.com/phu1009/COS40007---AI-Engineering-/actions/workflows/train.yml/badge.svg)](https://github.com/phu1009/COS40007---AI-Engineering-/actions/workflows/train.yml)
[![Retrain & Monitor PAD Model](https://github.com/phu1009/COS40007---AI-Engineering-/actions/workflows/retrain.yml/badge.svg)](https://github.com/phu1009/COS40007---AI-Engineering-/actions/workflows/retrain.yml)

## Group Project – Group 3: Anti-Spoofing Login (Edge Liveness Detection on Raspberry Pi 3)

> The edge node runs on a Raspberry Pi 3 instead of the Pi 5 planned in Group Task 1 – the team could not afford a Pi 5 (design decision DD9, see `Group Project/docs/project-documentation.md`).

### Group Task 2 – GitHub Actions ML pipeline

```
git push → GitHub Actions → ubuntu-latest runner
        → checkout → set up Python 3.11 → cache pip → install requirements.txt
        → python model.py  (trains the anti-spoofing model)
        → upload artefacts: model_results.png, metrics.txt, pad_model.keras
```

| File | Purpose |
|---|---|
| `.github/workflows/train.yml` | Pipeline definition. Triggers: push to `main`, pull request to `main`, manual run (`workflow_dispatch`). |
| `model.py` | Project training script: lightweight CNN that tells live faces from print and screen-replay attacks; reports APCER, BPCER, ACER and ROC-AUC. |
| `requirements.txt` | Python packages for the pipeline (TensorFlow, NumPy, Matplotlib). |

**Run it:** push to `main`, or open the **Actions** tab → **Train ML Model** → **Run workflow**.
**Get the results:** open the finished run → **Artifacts** → download **model-results**.

`model.py` uses a small synthetic stand-in dataset (live / print / replay) because the real datasets
(CelebA-Spoof, Replay-Attack) are licensed and too large to download inside CI.

### Group Task 3 – Automated retraining & monitoring (DVC + DagsHub + GitHub Actions)

```
new data batch → dvc add data/new → git push            (or: weekly schedule / Run workflow)
        → Retrain & Monitor PAD Model (.github/workflows/retrain.yml)
        → dvc pull from DagsHub → unit tests → dvc repro monitor
          (data validation, drift PSI + KS, APCER/BPCER on the new data)
        → retraining rules of Task 1 §3.2 → challenger → champion–challenger gate
        → dvc push → commit dvc.lock, metrics, reports, logs to main → GitHub issue
```

| File | Purpose |
|---|---|
| `.github/workflows/retrain.yml` | Triggers: push of new data / pipeline code to `main`, pull request (dry run), schedule (Monday 08:17 UTC+7), manual run with `force_retrain`. |
| `Group Project/dvc.yaml`, `params.yaml`, `dvc.lock` | DVC pipeline preprocess → train → evaluate → monitor, its parameters and the exact versions of the last run. |
| `Group Project/data/raw.dvc`, `data/new.dvc` | Data versions stored on the DagsHub DVC remote. |
| `Group Project/src/mlops/` | Data generator, preprocessing + validation, training, evaluation, monitoring, retraining / gate. |
| `Group Project/monitoring/` | Dashboard and performance report (HTML), drift / decision reports, logs, alerts. |
| `Group Project/artifacts/metadata/registry.json` | Model registry (champion – challenger). |
| `Group Project/docs/mlops/README.md` | How to run the pipeline locally and in CI. |
| `Group Project/docs/task3/` | Group Task 3 report (PDF). |

**Run it:** push a new batch (see `Group Project/docs/mlops/README.md`), or open **Actions** → **Retrain & Monitor PAD Model** → **Run workflow**.
The workflow needs the repository secrets `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN`; without them it runs in offline mode (data rebuilt from `data/specs`, no `dvc push`).

### Repository layout

| Folder | Content |
|---|---|
| `Group Project/` | Group project documents (Task 1 report, system blueprint, Jira backlog), edge code for the Raspberry Pi 3 and the Task 3 MLOps pipeline |
| `Portfolio Assessment 1–3/` | Individual portfolio assessments |
