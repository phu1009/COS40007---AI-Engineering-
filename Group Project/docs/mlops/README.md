# Retraining & monitoring pipeline (Group Task 3)

Automated retraining when new data is pushed, scheduled and manual monitoring runs, drift /
performance / data-quality monitoring, and one place for every output. It implements the MLOps
design of Group Task 1 (§3.2 retraining triggers, §3.3 monitoring, §3.4 versioning) on top of the
training pipeline of Group Task 2.

```
data/raw  (base set, frozen test)  ──┐                                   DagsHub (DVC remote)
data/new  (new batches, DVC)       ──┤ dvc pull ◄──────────────────────── data, model, artefacts
                                     ▼
 preprocess ──► train ──► evaluate ──► monitor ──► decide ──► challenger + gate ──► record ──► commit + dvc push + issue
 validate data   CNN, threshold   ISO/IEC 30107-3  PSI/KS drift,   Task 1 rules   champion vs challenger   dashboard, logs,
 build sets      on validation    test + audit     APCER/BPCER                    (rollback if worse)      alerts, metadata
```

## Files

| Path | Purpose |
|---|---|
| `dvc.yaml`, `params.yaml`, `dvc.lock` | DVC pipeline, its parameters (thresholds, epochs, included batches) and the exact versions of every input/output |
| `data/raw.dvc`, `data/new.dvc` | Versions of the base data set and of all new-data batches (data itself lives on the DVC remote) |
| `data/specs/*.yaml` | How each synthetic batch was generated (seed, subjects, lighting, attacks) – the CI can rebuild a batch exactly |
| `src/mlops/preprocess.py` | Data-quality validation (shape, labels, duplicates, subject leakage, frozen-test hash) and model-ready sets |
| `src/mlops/train.py` | Trains the Task 2 CNN, chooses the threshold on validation (BPCER ≤ 5 %), writes the model card |
| `src/mlops/evaluate.py` | APCER per attack, BPCER, ACER, precision/recall/F1, ROC-AUC, per lighting; HTML performance report |
| `src/mlops/monitor.py` | Data drift (PSI + KS on image-quality features), score drift, performance on the new labelled data, retraining decision |
| `src/mlops/retrain.py` | `decide`, `challenger` (train + champion–challenger gate + rollback), `record` (metadata, logs, alerts, dashboard) |
| `.github/workflows/retrain.yml` (repo root) | The automated workflow: push, pull request, weekly schedule, manual run |
| `artifacts/` | Central storage: `data/` and `models/model.keras` (DVC), `metrics/`, `preprocessing/`, `metadata/` (Git) |
| `monitoring/` | `reports/` (dashboard, performance report, drift report, decision, gate), `logs/`, `alerts/` |

## Retraining rules (from Group Task 1 §3.2)

A run retrains only when the new data passed validation **and** at least one trigger fires:

- **performance** – the current model on the new labelled data: APCER > 10 %, BPCER > 10 %, or ACER more than 3 points worse than the released model;
- **new attack type** – an attack instrument that is not in the training data;
- **volume** – new data ≥ 10 % of the training set;
- **manual / event-based** – `force_retrain` in a manual run (new camera, runtime upgrade …).

Data drift (PSI > 0.2 with a significant KS test) raises a warning and is shown on the dashboard;
it leads to retraining when the audit confirms a performance drop. New data that does not trigger
retraining stays pending and is checked again in the next run.

**Champion–challenger gate:** the challenger is trained on the base data + the pending batches
(new subjects go to training/validation, the rest becomes a fixed audit set). It is promoted only
if its APCER at BPCER ≤ 5 % on validation and its APCER on the audit set match or beat the
champion, and its audit BPCER stays ≤ 10 %. The frozen test set is reported, never used for the
decision. A rejected challenger is rolled back automatically.

## How to use it

### One-time: DVC remote on DagsHub
1. Sign in to <https://dagshub.com> with GitHub and connect this repository (*Create → Connect a repository*).
2. In DagsHub open *Remote → Data → DVC* and copy your user name and token.
3. In GitHub: *Settings → Secrets and variables → Actions* → add secrets `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN`
   (and a variable `DAGSHUB_REPO` if the DagsHub repo name differs from `COS40007---AI-Engineering-`).
4. Locally (keeps the token out of Git):
   ```bash
   cd "Group Project"
   dvc remote modify origin --local auth basic
   dvc remote modify origin --local user <dagshub-user>
   dvc remote modify origin --local password <dagshub-token>
   dvc push            # uploads data/raw, data/new, the model and the cached artefacts
   ```
Without the secrets the workflow still runs in **offline mode**: it rebuilds the datasets from
`data/specs` (bit-identical, checked against the `.dvc` pointers) and skips `dvc push`.

### Add new data → automatic retraining
```bash
cd "Group Project"
python -m src.mlops.make_dataset data/specs/batch_03_backlit.yaml   # or copy a real batch into data/new/<name>/
dvc add data/new
dvc push                                      # data to DagsHub
git add data/new.dvc data/specs/batch_03_backlit.yaml
git commit -m "feat(data): add batch_03_backlit (backlit window session)"
git push                                      # starts the workflow
```
A batch folder holds `images.npy` (uint8, N×64×64×3) and `manifest.csv`
(`idx, subject_id, label, attack_type, lighting, split, batch`).

### Other triggers
- **Manual:** *Actions → Retrain & Monitor PAD Model → Run workflow* (optionally tick *force_retrain*).
- **Scheduled:** every Monday 08:17 (Vietnam time) – weekly drift report.
- **Pull request:** dry run of the whole pipeline; nothing is committed or pushed.

### Run locally
```bash
pip install -r requirements-mlops.txt
dvc repro                      # whole pipeline
python -m src.mlops.retrain decide --trigger manual
python -m src.mlops.retrain challenger      # only if decide printed retrain=true
python -m src.mlops.retrain record --trigger manual
```
Open `monitoring/reports/monitoring_dashboard.html` in a browser.

## Limits

- The data is a synthetic stand-in (no real faces) because CelebA-Spoof / Replay-Attack are
  licensed and too large for CI and the consented Pi-camera captures must stay private. The
  pipeline only needs `images.npy` + `manifest.csv`, so real batches can replace them.
- Drift on very small batches is noisy; this is why a feature only counts as drifted when PSI and
  the KS test agree.
- Latency in `evaluation_metrics.json` is measured on the CI runner, not on the Raspberry Pi 3;
  the Pi latency check runs on the device (`src/edge/bench.py`) after a release.
