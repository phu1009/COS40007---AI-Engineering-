# Running the edge liveness service on a Raspberry Pi 3

This guide takes a bare Raspberry Pi 3 to a working liveness check that you open in a browser:
camera → YuNet face detection → quality checks → MiniFASNet anti-spoofing (ONNX Runtime) →
`PASS` / `SPOOF_SUSPECTED` / `RETRY` / `TECH_FAILURE`.

Time needed: about 1 hour, most of it waiting for downloads and updates.

```
camera (Pi Camera / USB) ─► YuNet face detector ─► quality check ─► crop 80×80 (×2 scales)
   640×480, newest frame      (on a 320-px copy)     size, light,      ─► MiniFASNet V2 + V1SE
                                                     blur, 1 face          (ONNX Runtime, 4 threads)
                                                                              │ p_live per frame
login attempt: 12 valid frames or 5 s ─► median p_live ≥ threshold ? PASS : SPOOF_SUSPECTED
        (too few valid frames → RETRY with a hint; any camera/model error → TECH_FAILURE, never PASS)
```

## 1. What you need

| Item | Notes |
|---|---|
| Raspberry Pi 3 Model B or B+ | 1 GB RAM is enough. The OS must be **64-bit** (ONNX Runtime has no 32-bit ARM build). |
| Power supply 5 V / 2.5 A, micro-USB | A phone charger often causes under-voltage and slows the Pi down. |
| microSD card, 16 GB or more (32 GB A1/A2 recommended) | Everything on it will be erased. |
| A camera | **Pi Camera Module** (v1.3, v2, v3 or HQ) on the ribbon-cable port, **or** any USB webcam (UVC). |
| Heatsink (recommended) | The benchmark runs the CPU at 100 %; a hot Pi 3 throttles at 80 °C. |
| Laptop on the same Wi-Fi | For SSH and for the browser view. A monitor and keyboard are optional. |
| Optional: 2 LEDs, 2 × 330 Ω resistors, 1 push button, jumper wires | Green/red result lights and a "start" button (section 9). |

> **Wi-Fi:** the Pi 3 Model **B** only has 2.4 GHz Wi-Fi; the 3 **B+** also has 5 GHz. If the Pi never
> appears on the network, check that your router has a 2.4 GHz network.

## 2. Flash the OS (on your laptop)

1. Install **Raspberry Pi Imager** from raspberrypi.com/software and open it.
2. **Device:** Raspberry Pi 3.
3. **OS:** *Raspberry Pi OS (other)* → **Raspberry Pi OS Lite (64-bit)**.
   Lite has no desktop, which leaves more of the 1 GB RAM for the model. Choose
   *Raspberry Pi OS (64-bit)* (with desktop) only if you will plug in a monitor.
   Do **not** pick a 32-bit image.
4. **Storage:** your microSD card.
5. In the customisation step set:
   - hostname: `asl-pi`
   - username and password (you will type them for SSH)
   - Wi-Fi name, password and country
   - time zone
   - **enable SSH** with password authentication
6. Write the card, then put it in the Pi.

## 3. Connect the camera (Pi switched off)

- **Pi Camera Module:** the camera connector is the long slot between the HDMI port and the audio jack.
  Lift its plastic latch gently, push the ribbon in with the **metal contacts facing the HDMI port**,
  press the latch down.
- **USB webcam:** plug it into any USB port.

Power the Pi on. The first boot takes 2–3 minutes.

## 4. Log in and update

From Windows PowerShell (or a macOS/Linux terminal):

```bash
ssh <your-user>@asl-pi.local
```

If `asl-pi.local` is not found, look up the Pi's IP address in your router's device list and use
`ssh <your-user>@<ip>`. Then update the system (10–20 minutes on a Pi 3) and reboot:

```bash
sudo apt update && sudo apt full-upgrade -y
sudo reboot
```

Check that the OS is 64-bit and that the camera is seen:

```bash
uname -m                        # must print aarch64
rpicam-hello --list-cameras     # Pi Camera: lists ov5647 (v1.3), imx219 (v2), imx708 (v3) ...
v4l2-ctl --list-devices         # USB webcam: shows /dev/video0 (sudo apt install -y v4l-utils)
```

If `rpicam-hello` is missing: `sudo apt install -y rpicam-apps-lite`.

## 5. Get the code and install

```bash
sudo apt install -y git
git clone --depth 1 https://github.com/phu1009/COS40007---AI-Engineering-.git ~/asl
cd ~/asl/"Group Project"
bash scripts/setup_pi.sh
```

`setup_pi.sh` installs OpenCV, NumPy and Picamera2 from apt, creates `.venv` with ONNX Runtime, downloads
the three model files (checked by sha256) and runs a self-test. The end of the output should look like:

```
[ OK ] 64-bit OS (aarch64): aarch64
[ OK ] Python >= 3.11: 3.13.x
[ OK ] OpenCV with YuNet (>= 4.8): 4.10.0
[ OK ] ONNX Runtime: 1.32.0
[ OK ] Config + model files (sha256): config v2, 3 files ok
[ OK ] Pipeline runs (detector + PAD): PAD .. ms/frame (2 models)
All checks passed.
```

Test the camera on its own:

```bash
source .venv/bin/activate
python -m src.edge.selftest --camera picam      # or: --camera usb
```

## 6. Run the liveness check

```bash
cd ~/asl/"Group Project" && source .venv/bin/activate
python -m src.edge.app --camera picam           # Pi Camera Module
python -m src.edge.app --camera usb             # USB webcam (usb:1 for /dev/video1)
```

On your laptop or phone (same Wi-Fi) open **http://asl-pi.local:8000**. Click **Start check**
(or press Enter in the SSH window) and look at the camera for about 2 seconds.

**Camera view (default).** The page shows the live camera like a mirror, with the face box and its
liveness score, so people can place their face, follow the challenge requests and see what is being
checked. The score on the box is the median of the last 12 valid frames - the same rule as the
decision - so one blurred frame of a phone screen cannot turn it green. It is shown all the time (`runtime.idle_score: true`), which is fine on the team's own
hotspot; on a network others can join, set it to `false` so the score appears only during a check - an
always-on score lets someone tune a photo or screen against it without a single counted attempt. The camera runs while a browser shows the view or a check runs, and switches off 30 s after
the last viewer left (`runtime.camera_idle_off_s`). Frames go only to browsers on the same network
(plain HTTP, no password: use the team's own hotspot, not a shared Wi-Fi), they are never stored, and no
image is sent to a cloud service.

**People and accounts** are managed on the backend's admin page (`docs/backend/web-login.md`,
*Administration*). This page shows the camera, the device and a test *Log in*; start it with
`--local-admin` to get the *Register* and *People* tabs back on a Pi used without the backend.

**Privacy mode (`--privacy`).** The Group Task 1 design (DD1, DD7): the camera switches on only when an
attempt starts and off again when it ends, and no image leaves the Pi – the page shows status, hints and
the result, not the camera. Use it where people must not be filmed or the network is shared.

**Signed results.** On first start the Pi creates its own Ed25519 key (`keys/device_ed25519.pem`, readable
only by its owner, never committed). Every result is signed with it and carries the `session_id` and
`nonce` the backend sent with the attempt, plus `device_id`, model, config and code version, so the backend
can reject edited or replayed results. The public key to register with the backend is in
`keys/device_ed25519.pub.b64` and at `GET /device-key`. API for the backend:

| Call | Answer |
|---|---|
| `POST /attempt` with JSON `{"session_id": "...", "nonce": "..."}` | `202 {"attempt_id": ...}`, `409` busy, `423` locked |
| `GET /result/<attempt_id>` | `200` signed result, `202` still running, `404` unknown |
| `GET /device-key` | `device_id`, `key_id`, `public_key` (base64), `signature_alg` |

Each result has `decision`, `predicted_class` (`bona_fide` / `attack` / none), `error_code` (`NO_FACE`,
`TOO_DARK`, ... for RETRY; `CAMERA_UNAVAILABLE`, `CAMERA_ERROR`, `PIPELINE_ERROR` for TECH_FAILURE),
`score_live`, `threshold`, frame counts, `duration_ms` (from the first frame), `camera_start_ms` and the
signature fields. `src/edge/signing.py` has `verify(result, public_key)` for the backend.

| Try this | Expected result |
|---|---|
| Your own face, good light, 40–80 cm away | `PASS` |
| A photo of a face on a phone screen held to the camera | `SPOOF_SUSPECTED` |
| A printed photo of a face | `SPOOF_SUSPECTED` |
| Nobody in front / hand over the lens | `RETRY` – "No face found" or "Too dark" |
| Two people in view | `RETRY` – "More than one face" |
| Unplug the USB camera during an attempt | `TECH_FAILURE` / `CAMERA_ERROR` (never `PASS`) |
| Start an attempt with the webcam unplugged | `TECH_FAILURE` / `CAMERA_UNAVAILABLE` |

After 3 rejected attempts in a row (`SPOOF_SUSPECTED`, `NO_MATCH`, a failed challenge) the check locks
for 5 minutes (`retry_limit`, `lockout_minutes` in `configs/pad_config.yaml`). `RETRY` and `TECH_FAILURE`
do not count: they are no-decision attempts (no face, too dark, camera trouble), so a person standing in
the wrong place is not locked out. An administrator can lift a lock early from the backend's admin page
(`DELETE /users/<id>/lock` with the admin token); restarting the service also clears it. Every attempt is appended to `logs/attempts.jsonl` – decision, score, frame
counts, timings, model and config version, no images. Stop the service with Ctrl+C.

Other options: `--privacy` (no camera image on the page, see above), `--set` / `--models` (try a setting for one run, section 7), `--gpio` (LEDs and button, section 9), `--show` (desktop window on the Pi's own screen; SPACE starts an attempt), `--port 8080`, `--camera path/to/video.mp4` (replay a recording).

**Registered users (config v7).** The page also has a *Register* tab and a *User ID* field for login, so
the Pi checks *who* is there as well as *whether* the face is live: `PASS` then needs both. Run
`python -m src.edge.fetch_models` once to get the SFace model, then see
[`user-registration.md`](user-registration.md) for the rules, the API, the data files and how to delete a
user (`python -m src.edge.users list | delete USER_ID`). An empty User ID keeps the liveness-only check.

**Active challenge (config v8, off by default).** With `--set challenge.enabled=true` the Pi asks for two
random movements (turn left / turn right / smile) after the passive check passes. Tune and measure it
first: [`evaluation.md`](evaluation.md), section 5.

## 7. Measure latency and resources (for the report)

```bash
python -m src.edge.bench --camera picam --frames 500 --tag pi3-fp32-t4
python -m src.edge.bench --pad-only --frames 1000 --threads 1 --tag pi3-pad-t1   # repeat with 2, 3, 4
```

Sit in front of the camera during the pipeline run. Each run saves `logs/bench_<time>_<tag>.csv` (every
frame) and a `.json` summary: median / p95 / mean per stage (capture, detect, quality, PAD, total),
throughput in FPS, CPU temperature, throttling flags, memory. `throttled_end` must be `0x0`; anything
else means under-voltage or overheating, and the numbers are not valid.

To compare speed settings in one go (about 5 minutes, sit still in front of the camera):

```bash
bash scripts/bench_matrix.sh usb            # or: picam
python -m src.edge.bench_report --last 7    # print the table again later
```

It benchmarks seven configurations (the last one is the committed config) and prints one table (also saved as `logs/bench_matrix.md`, ready for
the report): ONNX Runtime threads 4 vs 2, idle-thread spinning on/off, OpenCV threads, YuNet input
width 320 vs 240, and the two-model ensemble vs the V2 model alone. Any setting can also be tried in the
app or a single benchmark without editing the config, e.g.
`--set runtime.onnx_threads=2 --set preprocessing.detector_input_width=240 --models v2`.
Settings that change the model input or the ensemble can change accuracy: check live / phone / printed
photo results with the chosen setting before adopting it, then commit it in `configs/pad_config.yaml`
with a new `config_version`.

First Pi 3 measurements (01/12/2026, USB webcam, 5 V / 2 A charger with under-voltage flagged):

- PAD alone: 85 ms with 1 ONNX Runtime thread, 54 ms with 2, 122 ms with 4 → `onnx_threads: 2`.
- Matrix (median / p95 ms): 4 threads detect 172 / 272, PAD 132 / 194; 2 threads with spinning off
  detect 50 / 51, PAD 58 / 58 → `onnx_spinning: false`. OpenCV limited to 2 threads made YuNet slower
  (65 ms); 240-px detection saved 8 ms; the V2 model alone halves PAD (29 ms).
- The webcam delivers 12.9 fps (`v4l2-ctl ... --stream-mmap`), but the app read only 6.4 fps because the
  capture used a single V4L2 buffer; it now uses 4. `total` in the table = processing + waiting for the
  next frame, so with a 12.9-fps camera it cannot go below ~78 ms; compare configurations on `process`.
- Model choice (config v5): 3 live-face and 3 phone-photo attempts each, good light. V2 alone: PASS
  0.9997 / 0.9998 / 0.9989, SPOOF 0.0 / 0.0 / 0.0037, attempts ~1.2 s, app 9.9 FPS. Ensemble: PASS
  0.9989 / 0.9999 / 0.9992, SPOOF 0.0 / 0.0 / 0.0, attempts ~1.55 s, 7.8 FPS. Same decisions, and only V2
  alone meets PAD ≤ 50 ms per frame, so the Pi 3 runs V2 alone (`enabled: false` on V1SE). Use
  `--models all` to run the ensemble. Six attempts by one person is a smoke test, not an evaluation:
  re-check the choice on the team's Pi-camera test set.
- Second matrix (after the camera fix, process / total median / p95 ms): A 4 threads 267 / 383, 3.7 FPS;
  B 2 threads 128 / 135; C spinning off 113 / 117; D OpenCV 2 threads 126 / 127; E 240-px detection
  102 / 104; **F + V2 alone 72 / 73 (total 76 / 80), 12.9 FPS** = the webcam's own rate; G (config v5:
  320 px, OpenCV default, V2) 83 / 148 with under-voltage during the run. Config v6 = row F:
  `detector_input_width: 240`, `opencv_threads: 2`. The 5 V / 2 A charger showed under-voltage
  (`0x50005`) under this load, so re-measure with a 2.5 A supply before quoting final numbers.

## 8. Start automatically at boot (optional)

```bash
bash scripts/install_service.sh picam        # or: usb
journalctl -u asl-edge -f                    # live logs
sudo systemctl disable --now asl-edge        # turn it off again
```

## 9. LEDs and button (optional, with `--gpio`)

| Part | Pi 3 header pin | Wiring |
|---|---|---|
| Green LED (PASS) | pin 11 = GPIO17 | GPIO17 → 330 Ω → LED long leg; LED short leg → GND (pin 9) |
| Red LED (spoof / failure; blinking = retry) | pin 13 = GPIO27 | GPIO27 → 330 Ω → LED long leg; LED short leg → GND (pin 14) |
| Push button (start attempt) | pin 15 = GPIO22 | one side to GPIO22, other side to GND (pin 20) |

The green LED blinks quickly while an attempt is running.

## 10. Troubleshooting

| Problem | Fix |
|---|---|
| `setup_pi.sh` says the OS is not aarch64, or pip finds no `onnxruntime` | The card has a 32-bit OS. Re-flash with a **64-bit** image (section 2). |
| `Pi camera not available` | Check the ribbon direction and latch; run `rpicam-hello --list-cameras`; close any other program using the camera (only one can). |
| `USB camera /dev/video0 could not be opened` | `v4l2-ctl --list-devices`; try `--camera usb:1`. |
| `camera timeout: no frame for ... s` right after a reboot | Some USB webcams need a few seconds for the first frame; the first read now waits up to 10 s. If it still fails, check `v4l2-ctl -d /dev/video0 --stream-mmap --stream-count=30` and re-plug the webcam. |
| Webcam unplugged while the app runs | The attempt in progress ends as `TECH_FAILURE` (never `PASS`) and the app re-opens the camera every 3 s. Drill it without touching cables: `python -m src.edge.app --camera mock:fail_after=50`. |
| Browser cannot open `asl-pi.local:8000` | Use the IP address; laptop and Pi must be on the same network (some university/guest Wi-Fi blocks device-to-device traffic – use a phone hotspot). |
| Very low FPS, `throttled` not `0x0` | Better power supply, add a heatsink, see the speed settings in section 7. |
| Always `RETRY – Too dark` / `Image is blurry` | Add light in front of the face; for Camera Module v1/v2 check focus. Thresholds: `min_brightness`, `min_blur_variance` (12 for the team's USB webcam, which gives face sharpness 19–22 indoors; measure yours as in the next row). |
| Need the quality numbers your camera gives | Stop the app, sit in front of the camera: `python -m src.edge.selftest --camera usb --quality 30` prints face size, brightness and sharpness per frame next to the limits. |
| Real faces get `SPOOF_SUSPECTED` | Light from the front, face 40–80 cm away, look straight. The threshold 0.50 is a placeholder (see below). |
| `model file missing` / `sha256` error | `python -m src.edge.fetch_models`. Without internet, copy the three `.onnx` files into `models/`. |
| OpenCV older than 4.8 (Raspberry Pi OS Bookworm) | `setup_pi.sh` installs OpenCV 4.10 into `.venv` automatically; re-run it. |
| `[users] face recognition OFF (model file missing ...)` | `python -m src.edge.fetch_models` (downloads `face_recognition_sface_2021dec.onnx`, 36.9 MB). Login without a User ID still works. |
| Registration keeps saying `FACE_NOT_FRONTAL` / `FACE_TOO_SMALL` | Registration is stricter than login: face at least 100 px wide (about 50 cm away), look straight at the camera. |
| A registered person gets `NO_MATCH` | Register again with `mode: add` in the light where they log in (glasses on/off too); if it keeps happening, the 0.363 threshold needs calibrating (see `user-registration.md`). |
| `... is not the key these templates were encrypted with` | `keys/template_key.bin` was replaced or lost. Restore it from the backup made together with `userdata/users.db`, or delete `userdata/` and register everyone again. |

## 11. Current limits (state these in the report)

- The model is the **pre-trained MiniFASNet baseline** from Minivision (Apache-2.0), not yet a model trained
  on the project data (CelebA-Spoof / Replay-Attack). It is the Sprint 2 baseline the team model is compared to.
- `threshold: 0.50` is a placeholder. The final value must be chosen on validation data (BPCER ≤ 5 %):
  record the team's attempts and attacks with `src.edge.collect` and read `src.edge.evaluate`
  ([`evaluation.md`](evaluation.md)).
- The Pi 3 camera and lighting differ from the training data (domain gap): test with the team's own
  live and attack recordings and report the results separately.
- Done on the Pi: camera view (default) or privacy mode, and signed, nonce-bound results. The camera
  view is unencrypted on the local network; a deployment would serve the page over HTTPS with a login,
  or use `--privacy`. Not yet implemented (Sprint 3): the
  backend that issues nonces and verifies results, and HTTPS between Pi and backend. Anyone on the same
  network can start an attempt, but cannot forge a result; do not expose port 8000 to the internet.
- Face recognition (config v7) uses the pre-trained SFace model with its LFW threshold 0.363; it has not
  been calibrated on the team's own faces yet, and 1:N identification is meant for small groups only.
- Group Task 1 planned a Raspberry Pi 5; the team could not afford one, so the target is now the Pi 3
  (design decision DD9 in `docs/project-documentation.md`). The latency targets are unchanged: report the
  Pi 3 numbers from section 7 against them, including any speed settings you use.

## Files

| Path | Purpose |
|---|---|
| `src/edge/app.py` | The service: camera loop, login attempts, browser view, GPIO, attempt log |
| `src/edge/web/index.html` | The browser page: camera window, status line, Log in / Register / People tabs, last check, device status. Swinburne colours with Barlow and Open Sans |
| `src/edge/web/static/` | Files the Pi serves to the page: the fonts (SIL OFL 1.1, no internet needed) and an optional logo in `brand/` (see its README) |
| `src/edge/pipeline.py` | Per-frame pipeline: detect → quality → PAD |
| `src/edge/vision.py` | YuNet detector, quality checks, Silent-Face crop, MiniFASNet ONNX ensemble |
| `src/edge/decision.py` | Attempt aggregation, decision rules, retry limiter (fail closed) |
| `src/edge/challenge.py` | Active challenge: random head turns / smile from the face landmarks (config `challenge`) |
| `src/edge/collect.py`, `src/edge/evaluate.py` | Record labelled attempts on the Pi; APCER / BPCER / threshold report |
| `docs/edge/evaluation.md` | Evaluation protocol, how to read the report, how to tune the challenge |
| `src/edge/signing.py` | Device Ed25519 key, signed results, `verify()` for the backend |
| `src/edge/identity.py` | Registration and login by user (1:1 / 1:N) after the liveness decision |
| `src/edge/recognition.py` | Face alignment, SFace embeddings, matching, head pose |
| `src/edge/users.py` | Encrypted user store (SQLite + AES-256-GCM) and the `users` command line |
| `docs/edge/user-registration.md` | Registration design, data files, privacy, test results, next steps |
| `src/edge/camera.py` | Pi Camera / USB / video / image sources behind one interface |
| `src/edge/bench.py` | Latency and resource benchmark → CSV + JSON |
| `src/edge/bench_report.py`, `scripts/bench_matrix.sh` | Speed-settings comparison table for the report |
| `src/edge/settings.py` | Config loading and `--set` / `--models` overrides |
| `src/edge/selftest.py` | Installation and camera check |
| `src/edge/fetch_models.py` | Downloads and verifies the model files |
| `configs/pad_config.yaml` | Versioned settings: models + sha256, threshold, quality limits, retry limits |
| `models/README.md` | Model sources, licences, input/output contract, how to re-export |
| `tools/export_minifasnet_onnx.py` | PyTorch → ONNX export (run on a PC) |
| `scripts/setup_pi.sh`, `scripts/install_service.sh` | One-time install; autostart with systemd |
| `tests/test_edge_decision.py` | CI tests for the decision rules |
| `tests/test_edge_identity.py` | CI tests for registration, matching, the encrypted store and per-user lockout |
| `tests/test_edge_challenge.py`, `tests/test_edge_evaluate.py` | CI tests for the challenge rules and the report metrics |
