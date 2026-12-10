<!-- Generated on the Raspberry Pi 3 on 10/12/2026 with `python -m src.edge.evaluate logs/eval/final.jsonl --model team --md`. -->

# Liveness evaluation report

Attempts: **60** from 1 subject(s) (s02), 0 discarded by the operator. Sessions: 4.

- 60 attempts: PAD model `team_minifasnet_v2_2.7_80x80.onnx`, config v12, device `asl-pi`

| Presentation | Passive only | Challenge on |
|---|---|---|
| Real face (bona fide) | 20 | 0 |
| Printed photo | 10 | 0 |
| Photo on a phone / tablet screen | 20 | 0 |
| Video replayed on a screen | 10 | 0 |

## Passive only (challenge off)

### At the device threshold 0.95

| Presentation | Metric | Attempts | With decision | Errors | Rate | 95 % CI | No decision |
|---|---|---|---|---|---|---|---|
| Real face (bona fide) | BPCER | 20 | 20 | 0 | 0.0 % | 0.0–16.1 % | 0 |
| Printed photo | APCER | 10 | 10 | 0 | 0.0 % | 0.0–27.8 % | 0 |
| Photo on a phone / tablet screen | APCER | 20 | 20 | 0 | 0.0 % | 0.0–16.1 % | 0 |
| Video replayed on a screen | APCER | 10 | 10 | 5 | 50.0 % | 23.7–76.3 % | 0 |

APCER (worst attack type): **50.0 %** (Video replayed on a screen), BPCER: **0.0 %**.

### Threshold for BPCER <= 5.0 %

Thresholds from 0.99 to 0.99 keep BPCER <= 5.0 % with the lowest APCER max (0.0 %). Suggested: **0.99**, the middle (BPCER 0.0 %). To use it, set `decision.threshold: 0.99` in configs/pad_config.yaml and raise `config_version`.

Chosen and reported on the same attempts: confirm on a new session with `--test`.

### Threshold sweep

| Threshold | BPCER | APCER print | APCER screen_photo | APCER screen_video | APCER max |
|---|---|---|---|---|---|
| 0.05 | 0.0 % | 70.0 % | 100.0 % | 100.0 % | 100.0 % |
| 0.10 | 0.0 % | 40.0 % | 100.0 % | 100.0 % | 100.0 % |
| 0.15 | 0.0 % | 10.0 % | 90.0 % | 100.0 % | 100.0 % |
| 0.20 | 0.0 % | 10.0 % | 85.0 % | 100.0 % | 100.0 % |
| 0.25 | 0.0 % | 10.0 % | 85.0 % | 100.0 % | 100.0 % |
| 0.30 | 0.0 % | 0.0 % | 80.0 % | 100.0 % | 100.0 % |
| 0.35 | 0.0 % | 0.0 % | 80.0 % | 100.0 % | 100.0 % |
| 0.40 | 0.0 % | 0.0 % | 80.0 % | 100.0 % | 100.0 % |
| 0.45 | 0.0 % | 0.0 % | 75.0 % | 100.0 % | 100.0 % |
| 0.50 | 0.0 % | 0.0 % | 70.0 % | 100.0 % | 100.0 % |
| 0.55 | 0.0 % | 0.0 % | 60.0 % | 100.0 % | 100.0 % |
| 0.60 | 0.0 % | 0.0 % | 55.0 % | 100.0 % | 100.0 % |
| 0.65 | 0.0 % | 0.0 % | 50.0 % | 100.0 % | 100.0 % |
| 0.70 | 0.0 % | 0.0 % | 45.0 % | 100.0 % | 100.0 % |
| 0.75 | 0.0 % | 0.0 % | 45.0 % | 100.0 % | 100.0 % |
| 0.80 | 0.0 % | 0.0 % | 40.0 % | 100.0 % | 100.0 % |
| 0.85 | 0.0 % | 0.0 % | 25.0 % | 90.0 % | 90.0 % |
| 0.90 | 0.0 % | 0.0 % | 5.0 % | 90.0 % | 90.0 % |
| 0.95 | 0.0 % | 0.0 % | 0.0 % | 50.0 % | 50.0 % |

### By subject and lighting (at 0.95)

| Subject | Real attempts | BPCER | No decision | Attacks accepted |
|---|---|---|---|---|
| s02 | 20 | 0.0 % (0/20) | 0 | 12.5 % (5/40) |

| Light | Real attempts | BPCER | No decision | Attacks accepted |
|---|---|---|---|---|
| indoor | 20 | 0.0 % (0/20) | 0 | 12.5 % (5/40) |

Attempt duration: median 0.92 s, max 3.54 s.
