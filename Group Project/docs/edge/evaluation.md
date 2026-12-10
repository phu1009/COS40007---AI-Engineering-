# Evaluating the liveness check on the Pi, and the active challenge

Face-login products are compared by independent tests, not by feature lists: ISO/IEC 30107-3 asks for
the **APCER of every attack type** (how often each kind of fake gets in) and the **BPCER** (how often a
real person is turned away), and the iBeta and FIDO certifications use the same numbers. This page is
the team's procedure to measure them on the Raspberry Pi with the real camera, lighting and attacks,
choose the two thresholds that are still placeholders (`decision.threshold: 0.50`,
`recognition.match_threshold: 0.363`), and test the **active challenge** (random head turn / smile).

Tools: `python -m src.edge.collect` records labelled attempts, `python -m src.edge.evaluate` writes the
report. `python -m src.edge.selftest --camera usb --challenge-check` tests the challenge on the camera.

## 1. What is recorded

One JSON line per attempt in `logs/eval/<date>.jsonl` (git-ignored): subject id, attack type, lighting,
decision, the liveness score of every valid frame, the challenge steps, and the face-match score against
each registered user id. **No image, face crop or template is written.** Subject ids are pseudonyms
(`s01`, `s02`, ...); keep the list of who is who off the Pi. Every participant agrees beforehand
(`--consent` is required) and can ask for their lines to be deleted.

Because the per-frame scores are kept, thresholds can be changed later and re-evaluated without
recording again.

## 2. Before you start

1. Stop the service, which holds the camera: `sudo systemctl stop asl-edge` (or Ctrl+C).
2. Register every subject once on the device page (*Register* tab) with the subject id as user id
   (`s01`, ...). Without this there are no genuine / impostor face-match scores.
3. Prepare the attacks for each subject (their own face only, with their agreement):

| Type (`--type`) | Attack (PAI species) | How to make it |
|---|---|---|
| `print` | Printed photo | Frontal photo printed on A4 paper, face about real size |
| `screen_photo` | Photo on a screen | Same photo on a phone or tablet, full brightness |
| `screen_video` | Replayed video | 20–30 s video of the subject: look straight, turn left, back, turn right, back, smile, back. Played on a phone or tablet |
| `mask` (optional) | Paper mask / cut-out | The printed photo with the eyes cut out, held in front of another person's face |

4. Use one lighting label per session: `indoor` (normal room light), `dim`, `window` (side light),
   `backlit` (bright window behind the person).

## 3. Protocol

Minimum (gives rates with roughly ±10 % uncertainty). Each line is one `collect` session per subject:

| Session | Challenge | Attempts per subject | Lighting |
|---|---|---|---|
| Real face (`bona_fide`) | off | 20 | `indoor` |
| Real face (`bona_fide`) | off | 10 | `dim` or `backlit` |
| `print` | off | 20 | `indoor` |
| `screen_photo` | off | 20 | `indoor` |
| `screen_video` | off | 20 | `indoor` |
| Real face (`bona_fide`) | **on** | 10 | `indoor` |
| `screen_video` | **on** | 20 | `indoor` |

Present every attack seriously (steady hand, face filling the oval, try to keep paper and screen edges
out of view): APCER measured with careless attacks means nothing. Note the phone or printer with `--note`.
With N attacks of one type and no errors, the report can only say APCER is below about 3/N
(60 attacks → below 5 %); collecting more attacks narrows the range.

```bash
cd ~/asl/"Group Project" && source .venv/bin/activate
python -m src.edge.collect --camera usb --subject s01 --type bona_fide --light indoor --n 20 --consent
python -m src.edge.collect --camera usb --subject s01 --type bona_fide --light dim --n 10 --consent
python -m src.edge.collect --camera usb --subject s01 --type print --n 20 --consent --note "A4 laser"
python -m src.edge.collect --camera usb --subject s01 --type screen_photo --n 20 --consent --note "iPhone 12"
python -m src.edge.collect --camera usb --subject s01 --type screen_video --n 20 --consent --note "iPhone 12"
python -m src.edge.collect --camera usb --subject s01 --type bona_fide --n 10 --consent --challenge on
python -m src.edge.collect --camera usb --subject s01 --type screen_video --n 20 --consent --challenge on
```

Between attempts press Enter for the next one, `x` to discard the previous attempt if the operator made a
mistake (it stays in the file, marked as discarded, and the report counts discards), `q` to stop.
`--auto 3` starts the next attempt 3 seconds after the last one. Each attempt prints one line, for
example `#4 print s01: SPOOF_SUSPECTED  live 0.03  match s01 0.58, s02 0.07  1.2 s`.

Record a second, smaller session on another day (for example 10 real + 10 per attack type) to check
the chosen threshold on attempts that were not used to choose it.

## 4. The report

```bash
python -m src.edge.evaluate logs/eval/20261210.jsonl                       # print the report
python -m src.edge.evaluate logs/eval/20261210.jsonl --test logs/eval/20261212.jsonl \
    --md docs/edge/results/eval-2026-12.md --csv logs/eval/sweep.csv            # for the final report
```

The files contain scores only, so they can be copied to a laptop (`scp`) and evaluated there; the
report needs Python only. It has, separately for *passive only* and *challenge on*:

- **At the device threshold:** BPCER, APCER for each attack type and the worst one, each with a 95 %
  confidence range, and the attempts with no decision (RETRY: no face, too dark, ...), which are left
  out of the rates and listed with their reasons.
- **Threshold for BPCER ≤ 5 %:** the range of thresholds that keeps BPCER at or below 5 % with the lowest
  APCER, and its middle as the suggested value. If an attack type still gets in at every such threshold,
  the report says so: that is a limit of the pre-trained model in this setting, to be stated, not hidden.
- **Threshold sweep** from 0.05 to 0.95 (the CSV has 0.01 steps for a DET-style plot).
- **By subject and lighting:** BPCER for each person and lighting condition, the bias check that FIDO's
  face verification certification also asks for.
- **Face match:** genuine and impostor scores, FNMR and FMR at 0.363, a suggested match threshold, and how
  many attacks would have passed face recognition alone (the case for the liveness check).

To adopt a threshold, change `decision.threshold` (and, if the face-match section suggests it,
`recognition.match_threshold`) in `configs/pad_config.yaml`, raise `config_version`, commit, and record
the reason (report file and date) in the commit message.

## 5. Active challenge

After the passive check passes, the device asks for 2 movements in random order, each after the person
looks straight again. The config ships with turn left and turn right only: on the Pi webcam a broad smile
moved the mouth landmarks by just +2–6 %, too close to the noise; `smile` can be added back to
`challenge.actions` (then 2 of 3 movements, 6 orders). The page shows the request under the camera
and an arrow or smile in the camera window (beside the face in the camera view). The asked and seen
movements are part of the signed result. It is off by default; turn it on for one run with
`python -m src.edge.app --camera usb --set challenge.enabled=true`, or permanently with
`challenge.enabled: true` in the config.

How it decides (`src/edge/challenge.py`): from YuNet's 5 landmarks, re-detected on a crop around the face
because the 240-px detection jitters too much, it measures
- **yaw**: sideways offset of the nose tip from the eye midpoint, in eye distances. A real head turn of
  about 30° changes it by 0.25 (`turn_yaw`). A flat photo that is turned or tilted cannot change it,
  because the nose offset and the eye distance shrink together.
- **mouth width / eye distance**: on test photos a broad smile adds 6–12 %; `smile_gain` is 8 %.

Both are compared with the person's own values just before the first request, smoothed over 3 frames,
and must hold for 2 frames. Turning the wrong way, turning when asked to smile, a second face, or a face
that jumps between frames ends the challenge at once; no movement within 4 s ends it too. The attempt is
then `SPOOF_SUSPECTED` with reason `CHALLENGE_FAILED` and a one-line explanation.

**Tune it on the Pi first.** Put the camera right above the screen you read from (a straight look must
face the lens) and run `python -m src.edge.selftest --camera usb --challenge-check`. It asks, 2–3 s
each: look straight, turn left, look back, turn right, look back, smile; then it prints what it
measured against the config and what to change, for example `set challenge.mirrored_camera: true`
when left and right are swapped, a lower `turn_yaw` or `smile_gain` when the movements fall short, or a
warning when the face was not facing the camera at the start. Nothing is saved. Repeat it with every
team member. `--pose 80` prints the raw numbers frame by frame (80 frames ≈ 5 s on the Pi). In the app
log, each attempt with the challenge shows the peak of every step, e.g. `turn_left:ok(+0.31)
smile:TIMEOUT(+0.05)`.

What it adds and costs, measured with the protocol above (challenge on vs off):
- Photos (print, screen): they cannot turn a head, so they fail every time the passive check misses them.
- Replayed video of the person: it passes only if the video happens to show the requested movements in
  the requested order at the right time: 1 in 2 with the two turns, 1 in 6 when smile is added.
- Cost: 3–5 s more per login, and some real attempts fail (the report's BPCER with challenge on).

Not covered: a live deepfake or a puppeteered 3-D model that follows the requests, and video injected
into the camera stream (CEN/TS 18099). The camera is wired directly to the Pi, which limits injection to
someone with physical access.

## 6. Comparing PAD models (pre-trained V2 vs the team model)

Record each attack type once per model, with the same people, phone and prints, by adding `--models`:

```bash
python -m src.edge.collect --camera usb --models v2   --subject s01 --type screen_photo --n 20 --consent
python -m src.edge.collect --camera usb --models team --subject s01 --type screen_photo --n 20 --consent
```

`--models team` also switches to the team model's own validation threshold (v0.3.0: 0.949, `configs/pad_config.yaml`);
`--models team-v0.2` runs the previous team model (1.5× crop, 0.934).
Each record keeps the PAD model it used; report them one at a time:

```bash
python -m src.edge.evaluate logs/eval/*.jsonl --model v2   --md docs/edge/results/v2.md
python -m src.edge.evaluate logs/eval/*.jsonl --model team --md docs/edge/results/team.md
```
 On CelebA-Spoof the
team model wins clearly (`docs/training/v0.3.0/team-model-results.md`); this set decides whether that holds for
the Pi's camera.

## 7. Results

Put the generated reports in `docs/edge/results/` and quote in the project report: number of subjects
and attempts, BPCER and APCER per attack type with their 95 % ranges at the chosen threshold, the
no-decision rate, BPCER by lighting, the face-match FNMR / FMR, and the challenge on/off comparison for
replayed video.

**Final-report session (10/12/2026)** – one consented team member (`s02`), indoor light, USB webcam,
config v12, passive only, `--no-match`; reports: [`results/v2.md`](results/v2.md), [`results/team.md`](results/team.md).

| Model (threshold) | Real attempts rejected | Phone photo | Printed photo | Replayed video | Attempt time (median) |
|---|---|---|---|---|---|
| Pre-trained V2 (0.50) | 0/20 | 0/20 | 0/10 | 0/10 | 0.93 s |
| Team v0.3.0 (0.949) | 0/20 | 0/20 | not recorded | **5/10 accepted** | 0.92 s |

V2 makes no error at any threshold from 0.20 to 0.95; the team model stops phone photos only near its
high threshold (5 % pass at 0.90, 70 % at 0.50) and lets half of the replayed videos through. The device
therefore keeps the pre-trained V2 at 0.50 (DD15). One person and 10–20 attempts per type: the 95 %
upper bounds are 16–28 %, so a second session with more people is still needed.
