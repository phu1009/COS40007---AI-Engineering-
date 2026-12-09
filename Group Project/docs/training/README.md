# Team PAD model (CelebA-Spoof)

Step 5 of the plan in the literature review: a model trained by the team, compared with the pre-trained
MiniFASNetV2 that the Pi runs today and with a classic LBP + SVM baseline, on the same data.

Results of the latest run: [team-model-results.md](team-model-results.md) (generated, do not edit by hand).

## What the first run shows (run 2, 9 December 2026)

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
| Data | `src/training/data.py` | CelebA-Spoof face crops (1.5 × the face box) and the 44 labels per image; validation = 10 % of the train *subjects*; test = the official intra-test split; 80 × 80 BGR, resized the way the Pi resizes |
| Team model | `src/training/train_team.py` | MiniFASNetV2 fine-tuned from the Minivision pre-trained weights (transfer learning) with flips, brightness / contrast, blur and small shifts; keeps the epoch that accepts the fewest validation attacks at validation BPCER 5 %; exports ONNX and checks it against PyTorch |
| Baseline | `src/training/lbp_svm.py` | colour LBP histograms (YCrCb + HSV) + RBF SVM |
| Deployment check | `src/training/full_images.py` | whole test photos → the Pi's YuNet → each model's own crop (2.7 × for the pre-trained model, 1.5 × for the team model) |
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
python -m src.training.report --work work/team --out docs/training
```

## Using it on the Pi

The team model has the same input and output as the baseline (80 × 80 BGR crop, softmax, class 1 =
live), so the Pi runs it with the existing code. Its entry in `configs/pad_config.yaml` is switched off;
try it for one run with `--models team`, for example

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
