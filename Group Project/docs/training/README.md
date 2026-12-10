# Team PAD model (CelebA-Spoof)

Step 5 of the plan in the literature review: a model trained by the team, compared with the pre-trained
MiniFASNetV2 that the Pi runs today and with a classic LBP + SVM baseline, on the same data.

Results (generated, do not edit by hand): v0.3.0 [v0.3.0/team-model-results.md](v0.3.0/team-model-results.md),
v0.2.0 [team-model-results.md](team-model-results.md).

## v0.3.0: the Pi's own crop (run 6, 10 December 2026)

v0.2.0 won on the dataset but let a phone photo through on the Pi camera (10/12/2026). It was trained on
the dataset's tight 1.5× crops, which never show the phone's edges or the hand holding it. v0.3.0 changes
two things:

1. **Training data = what the Pi sees:** whole CelebA-Spoof photos (30 train files, 135,463 photos)
   go through the Pi's own YuNet, box mapping and `crop_patch` at 2.7× (`src/training/photos.py`), the crop
   the pre-trained V2 uses. Train, validation, test and the Pi now see the same kind of crop.
2. **Gentler fine-tuning:** learning rate 1e-4 (v0.2.0: 5e-4), the first layers (`conv1`, `conv2_dw`,
   `conv_23`, `conv_3`) frozen with their BatchNorm statistics, 5 epochs.

Results on 14,521 test photos through the Pi's pipeline (all three models on the same photos):

| Model | AUC | Threshold | APCER | BPCER | Phone screen | PC screen |
|---|---|---|---|---|---|---|
| Pre-trained V2 (on the Pi today) | 0.826 | 0.50 | 41.0 % | 13.1 % | 5.0 % | 34.8 % |
| Team v0.2.0 (1.5× crop) | 0.971 | 0.934 | 23.8 % | 2.3 % | 4.7 % | 55.6 % |
| Team v0.3.0 (2.7× crop) | 0.948 | 0.949 | 20.0 % | 5.6 % | 0.6 % | 49.5 % |

- v0.3.0 beats V2 on both errors at either threshold (at 0.50: APCER 34.8 %, BPCER 1.7 %). At the
  same BPCER (5 %) V2 accepts 61.7 % of attacks (PC screens 61.3 %, phone screens 9.6 %); at the Pi's 0.50
  it stops more PC screens (34.8 %) only by rejecting 13.1 % of real faces.
- Against v0.2.0 it accepts fewer attacks of every labelled type (phone screen 0.6 % vs 4.7 %, photo
  0.1 % vs 14.7 %, A4 print 12.3 % vs 24.7 %) but rejects more real faces (5.6 % vs 2.3 %), and its AUC
  is lower. v0.2.0 also looked good on phone screens here and still failed on the Pi, so only the team's
  Pi test set (`docs/edge/evaluation.md`, section 6) can decide between the models.
- PC screens remain the weak spot (49.5 %). 3,520 test attacks have no attack-type label in the label set
  used (shown as `?`, 30.9 % accepted); the training set only has the six labelled types.
- Bias check: real faces marked *pale skin* are rejected 14.6 % of the time against 5.1 %, *wearing hat*
  11.8 % against 5.3 %: the same pattern as v0.2.0 (risk R6).
- Validation is again too optimistic (0.2 % APCER on validation, 20.0 % on test).

## What the first run shows (v0.2.0, run 2, 9 December 2026)

- **Through the Pi's own pipeline** (14,570 whole test photos, YuNet, each model's own crop): the team
  model reaches AUC 0.971 against 0.826 for the pre-trained MiniFASNetV2 the Pi runs today. At its
  validation threshold it accepts 23.8 % of attacks and rejects 2.3 % of real faces; the pre-trained model
  at 0.50 accepts 41.0 % and rejects 13.1 %. Better on both errors at once.
- **On the dataset's own crops** the team model accepts 10.8 % of attacks at 5.8 % BPCER (AUC 0.975),
  ahead of LBP + SVM (AUC 0.910) and of the pre-trained model on the same crop (AUC 0.873).
- **Weak spot: PC screens** – 39.8 % accepted (worst attack type); phone and tablet screens are below 1 %.
  Most accepted attacks are indoor, under normal light.
- **Validation was too optimistic:** 0.4 % APCER on validation against 10.8 % on test, because the
  validation people come from the training capture sessions. The test numbers are the ones to quote.
- **Crop shift:** on YuNet crops the scores move up (APCER 23.8 % vs 10.8 % on the dataset's crops at the
  same threshold), so the threshold for the Pi has to be re-chosen on the team's own Pi data.
- **Bias check:** real faces marked *pale skin* are rejected 15.9 % of the time against 5.4 % for the
  others; eyeglasses (7.5 %) and hats (8.4 %) are also above average. Recorded as risk R6 in
  `docs/privacy/privacy-impact-assessment.md`.
- Same size and speed as the baseline (same network, 1.74 MB), so the Pi 3 latency should stay at about
  29 ms per frame; to be confirmed with `src.edge.bench --models team`.

## How it is built

| Step | Code | What it does |
|---|---|---|
| Data | `src/training/data.py`, `photos.py` | v0.3.0: whole CelebA-Spoof photos cropped by the Pi's YuNet at 2.7×, labels joined by file name (v0.2.0: the dataset's 1.5 × face crops); the 44 labels per image; validation = 10 % of the train *subjects*; test = the official intra-test split; 80 × 80 BGR, resized the way the Pi resizes |
| Team model | `src/training/train_team.py` | MiniFASNetV2 fine-tuned from the Minivision pre-trained weights (transfer learning; layers listed in `train.freeze` stay fixed) with flips, brightness / contrast, blur and small shifts; keeps the epoch that accepts the fewest validation attacks at validation BPCER 5 %; exports ONNX and checks it against PyTorch |
| Baseline | `src/training/lbp_svm.py` | colour LBP histograms (YCrCb + HSV) + RBF SVM |
| Deployment check | `src/training/full_images.py` | whole test photos → the Pi's YuNet → each model's own crop (2.7 × for the pre-trained model and v0.3.0, 1.5 × for v0.2.0) |
| Report | `src/training/metrics.py`, `report.py` | APCER per attack type, BPCER, ACER, AUC, EER with 95 % Wilson intervals; lighting / place; BPCER by face attribute (first bias check); latency |

Settings are in `configs/team_model.yaml`. The threshold is always chosen on validation (BPCER ≤ 5 %,
Task 1 DD5) and applied unchanged to test – test data never tunes anything.

## Running it

GitHub → Actions → **Team model (CelebA-Spoof)** → *Run workflow* (about 1.5 h on the free CPU runner).
Tick *release* to attach the ONNX file to release `pad-model-v<version>`. Pull requests that touch the
training code run the same pipeline on a small sample as a smoke test.

Locally (needs about 10 GB of disk and `torch`, `onnxruntime`, `opencv-python-headless`, `scikit-image`,
`scikit-learn`, `pandas`, `pyarrow`, `huggingface_hub`, `matplotlib`):

```bash
git clone --depth 1 https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git /tmp/sf
python -m src.edge.fetch_models
python -m src.training.data --work work/team
python -m src.training.train_team --work work/team --init /tmp/sf/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth
python -m src.training.lbp_svm --work work/team
python -m src.training.full_images --work work/team
python -m src.training.report --work work/team --out docs/training/v0.3.0
```

## Using it on the Pi

The team model has the same input and output as the baseline (80 × 80 BGR crop, softmax, class 1 =
live), so the Pi runs it with the existing code. Its entry in `configs/pad_config.yaml` is switched off;
try it for one run with `--models team` (v0.3.0; `--models team-v0.2` for the previous one), for example

```bash
python -m src.edge.fetch_models                       # downloads it from its release
python -m src.edge.app --camera usb --models team
python -m src.edge.collect --camera usb --models team ...   # same protocol as docs/edge/evaluation.md
python -m src.edge.bench --camera usb --models team         # Pi 3 latency
```

The final choice between the models is made on the team's own Pi test set (`docs/edge/evaluation.md`):
CelebA-Spoof photos come from other cameras, so a model can rank first there and still lose on the Pi.

## Data licence

CelebA-Spoof (Zhang et al., ECCV 2020) is for non-commercial research. The images stay on the CI runner
and are never committed; only counts and metrics are.
