## Group 3 – Retrain & Monitor (push)

**Outcome:** retrained → pad-cnn64@1.1.0 promoted

| Item | Value |
|---|---|
| Champion model | `pad-cnn64@1.1.0` (threshold 0.7085) |
| Data version | `raw:c6dac1cb new:91fcf7ff` |
| New data checked | batch_01_office, batch_02_lowlight_oled |
| Max feature PSI | 1.506 (drift: brightness, contrast, sharpness, colour_cast, saturation) |
| Current model on new data | APCER 98.9% · BPCER 1.0% |
| Frozen test set | ACER 4.6% |
| Retraining reasons | performance: APCER 98.9% > 10% (worst: replay_oled); ACER 49.9% vs released 2.5% (+3% limit); new attack type(s): replay_oled; new data = 75% of the training set (>= 10%) |

### Champion–challenger gate

| Check | Challenger | Champion | Limit | Result |
|---|---|---|---|---|
| validation: APCER at BPCER <= 5% matches or beats champion | 0.6% | 100.0% | 100.0% | ✅ pass |
| red-team audit set: APCER matches or beats champion | 4.2% | 97.9% | 97.9% | ✅ pass |
| red-team audit set: BPCER <= 10% | 0.0% | 0.0% | 10.0% | ✅ pass |

### Alerts

- **warning** (data_drift): data drift on brightness (PSI 1.51), contrast (PSI 0.85), sharpness (PSI 0.52), colour_cast (PSI 0.44), saturation (PSI 0.71)
- **critical** (performance): APCER 98.9% > 10% (worst: replay_oled); ACER 49.9% vs released 2.5% (+3% limit)
- **warning** (concept_drift): new attack instrument(s) in the audit data: replay_oled
- **info** (retraining): retrained → pad-cnn64@1.1.0 promoted

Run: https://github.com/phu1009/COS40007---AI-Engineering-/actions/runs/46287130661
