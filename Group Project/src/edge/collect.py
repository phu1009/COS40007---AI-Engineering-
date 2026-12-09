"""Record labelled attempts on the Pi for the evaluation report (src/edge/evaluate.py).

Stop the edge service first (it holds the camera): sudo systemctl stop asl-edge

    # real face of subject s01, 20 attempts, ordinary room light
    python -m src.edge.collect --camera usb --subject s01 --type bona_fide --light indoor --n 20 --consent
    # attacks with s01's face: printed photo, photo on a phone screen, replayed video
    python -m src.edge.collect --camera usb --subject s01 --type print --n 20 --consent
    python -m src.edge.collect --camera usb --subject s01 --type screen_photo --n 20 --consent
    python -m src.edge.collect --camera usb --subject s01 --type screen_video --n 20 --consent
    # the same with the active challenge, to compare
    python -m src.edge.collect --camera usb --subject s01 --type screen_video --n 20 --consent --challenge on

Each attempt runs exactly as on the device (same pipeline, config and decision), with two additions
for evaluation: the challenge, when on, also runs after a failed passive check, and the face is matched
against every registered person whatever the liveness score. That way thresholds can be changed later
without recording again.

Saved per attempt, one JSON line in logs/eval/<date>.jsonl: labels (subject, attack type, lighting),
the decision, the liveness score of every valid frame, the challenge steps and the face-match scores
against registered user ids. No image, face crop or template is saved; subject ids are pseudonyms
(s01, s02, ...). Register each subject on the device page first, with the subject id as user id,
so genuine / impostor scores can be computed.

Between attempts: Enter = next attempt, x = discard the previous attempt (operator mistake, e.g.
the photo was not in view), q = quit. --auto N starts the next attempt N seconds after the last one.
"""

import argparse
import datetime as dt
import json
import re
import socket
import sys
import time
import uuid

from . import challenge as C
from . import decision as D
from .app import code_version
from .camera import CameraError, open_source
from .evaluate import ATTACK_TYPES, BONA_FIDE
from .pipeline import DEFAULT_CONFIG, ROOT, EdgePipeline, load_config
from .settings import add_override_args, apply_overrides
from .users import valid_user_id

TOKEN = re.compile(r"^[a-z0-9_]{2,24}$")
HOW = {
    BONA_FIDE: "The subject looks into the camera at a normal distance, as for a login.",
    "print": "Hold the printed photo of the subject so the face fills the oval like a real face; keep the edges "
             "out of view if you can.",
    "screen_photo": "Show the subject's photo on a phone or tablet, full brightness, face about real size.",
    "screen_video": "Play the subject's video (looking straight, turning left and right, smiling) on a phone or "
                    "tablet in front of the camera.",
    "mask": "Hold the paper mask / cut-out in front of a person's face.",
}


def one_attempt(pipe, src, cfg, challenge_on, out=print):
    """Run one attempt; return (result dict, live frame scores, face samples)."""
    from .recognition import make_sample

    att = D.Attempt(cfg)
    p_frames, samples, last_hint = [], [], None
    while not att.done():
        try:
            frame, _ = src.read()
            obs, face, metrics = pipe.process(frame)
        except CameraError as e:
            att.fail(f"camera: {e}", D.CAMERA_ERROR)
            break
        except StopIteration:
            att.fail("end of the video", D.CAMERA_ERROR)
            break
        att.add(obs)
        if obs.reason == D.OK:
            p_frames.append(round(obs.p_live, 4))
            if len(samples) < 40:
                samples.append(make_sample(frame, face, obs.p_live, metrics.get("sharpness", 0.0)))
        hint = att.last_hint()
        if hint != last_hint:
            out(f"   {att.valid_frames:2d}/{att.frames_needed} {hint}")
            last_hint = hint
    res = att.result()
    res["passive_decision"], res["challenge"] = res["decision"], None
    if not challenge_on:
        return res, p_frames, samples
    if res["score_live"] is None or res["decision"] == D.TECH_FAILURE:
        res["challenge"] = C.not_run(f"passive check: {res['decision']}")
        return res, p_frames, samples
    ch, shown = C.Challenge(cfg), None
    while not ch.done():
        st = ch.status()
        key = (st["phase"], st["step"])
        if key != shown:
            out(f"   >>> {st['title'].upper()}  ({st['prompt']})" + (f"  request {st['step']}/{st['steps']}"
                                                                     if st["phase"] == "action" else ""))
            shown = key
        try:
            ch.add(pipe.pose(src.read()[0]))
        except (CameraError, StopIteration) as e:
            ch.fail(f"camera: {e or 'end of the video'}")
    return ch.apply(res), p_frames, samples


def match(svc, samples):
    """Cosine scores of this attempt's face vs every registered user (whatever the liveness score)."""
    from .recognition import best_score, make_probe, select_samples

    chosen = select_samples(samples, svc.k_login, -1.0)
    if len(chosen) < svc.min_login:
        return {"threshold": svc.threshold, "model": svc.model, "samples": len(chosen), "scores": {}}
    t = time.perf_counter()
    probe = make_probe(svc.embedder.embed([svc.align(s) for s in chosen]))
    return {"threshold": svc.threshold, "model": svc.model, "samples": len(chosen),
            "consistency": round(probe.consistency, 3), "embed_ms": round((time.perf_counter() - t) * 1000, 1),
            "scores": {uid: round(best_score(probe.vector, tpl), 4)
                       for uid, tpl in svc.store.gallery(svc.model).items()}}


def summary_line(n, rec):
    ch = rec.get("challenge") or {}
    m = (rec.get("match") or {}).get("scores") or {}
    best = sorted(m.items(), key=lambda kv: -kv[1])[:2]
    return (f"#{n} {rec['pai']} {rec['subject']}: {rec['decision']}"
            + (f"  live {rec['score_live']:.2f}" if rec["score_live"] is not None else f"  ({rec['passive_reason']})")
            + (f"  challenge {'+'.join(ch['actions'])} {'passed' if ch['passed'] else ch['reason']}"
               if ch.get("run") else "")
            + ("  match " + ", ".join(f"{u} {s:.2f}" for u, s in best) if best else "")
            + f"  {rec['duration_ms'] / 1000:.1f} s")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default="picam", help="picam | usb | usb:N | a video file (for testing)")
    ap.add_argument("--subject", required=True, help="pseudonymous subject id, e.g. s01 (whose face is shown)")
    ap.add_argument("--type", required=True, help=f"{BONA_FIDE} | {' | '.join(ATTACK_TYPES)} (or your own name)")
    ap.add_argument("--light", default="indoor", help="lighting label: indoor | dim | window | backlit | ...")
    ap.add_argument("--n", type=int, default=10, help="attempts in this session")
    ap.add_argument("--challenge", choices=("config", "on", "off"), default="config")
    ap.add_argument("--auto", type=float, default=0, metavar="S", help="start the next attempt after S seconds")
    ap.add_argument("--consent", action="store_true",
                    help="the subject agreed to take part (scores only are saved, no images)")
    ap.add_argument("--note", default="", help="free text stored with every attempt, e.g. 'phone: Pixel 6'")
    ap.add_argument("--no-match", action="store_true", help="skip the face-match scores")
    ap.add_argument("--out", default=None, help="output .jsonl (default logs/eval/<date>.jsonl)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    add_override_args(ap)
    args = ap.parse_args(argv)

    if not args.consent:
        ap.error("--consent: confirm that the subject agreed to take part (only scores are saved, no images)")
    if not valid_user_id(args.subject):
        ap.error("--subject: 3-32 letters, digits, '.', '_' or '-' (use a pseudonym such as s01)")
    for name, value in (("--type", args.type), ("--light", args.light)):
        if not TOKEN.match(value):
            ap.error(f"{name}: 2-24 lowercase letters, digits or '_'")
    if args.type != BONA_FIDE and args.type not in ATTACK_TYPES:
        print(f"[collect] note: '{args.type}' is not one of the standard attack types {list(ATTACK_TYPES)}")

    sets = list(args.set) + ([f"challenge.enabled={args.challenge == 'on'}"] if args.challenge != "config" else [])
    cfg = apply_overrides(load_config(args.config), sets, args.models)
    challenge_on = C.enabled(cfg)
    if challenge_on:
        C.settings(cfg)
    pipe = EdgePipeline(cfg)
    svc = None
    if not args.no_match and cfg.get("recognition", {}).get("enabled"):
        try:
            from .identity import create_service

            svc = create_service(cfg)
            users = svc.store.count_users()
            print(f"[collect] face match on: {users} registered user(s)"
                  + ("" if svc.store.get_user(args.subject) else
                     f" - '{args.subject}' is not registered, so no genuine score for this session"))
        except Exception as e:
            print(f"[collect] face match off ({e})")

    out_path = ROOT / (args.out or f"logs/eval/{dt.date.today():%Y%m%d}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    shown = out_path.relative_to(ROOT) if out_path.is_relative_to(ROOT) else out_path
    rt = cfg.get("runtime", {})
    src = open_source(args.camera, rt.get("camera_width", 640), rt.get("camera_height", 480),
                      loop=not args.camera.startswith(("picam", "usb", "mock")), realtime=True)
    try:
        src.open()
        first, _ = src.read()
    except CameraError as e:
        print(f"[collect] camera: {e}\n          (is the edge service still running? sudo systemctl stop asl-edge)")
        return 1
    pipe.warmup(first)
    session = f"{dt.datetime.now():%Y%m%d-%H%M%S}-{args.subject}-{args.type}"
    base = {"kind": "attempt", "session": session, "subject": args.subject, "pai": args.type,
            "label": BONA_FIDE if args.type == BONA_FIDE else "attack", "light": args.light, "note": args.note,
            "consent": True, "device_id": socket.gethostname(), "camera": args.camera,
            "model_version": pipe.model_version, "config_version": pipe.config_version,
            "code_version": code_version(), "overrides": pipe.settings["overrides"],
            "pad_models": pipe.settings["pad_models"],
            "threshold": float(cfg["decision"]["threshold"]), "aggregation": cfg["decision"].get("aggregation"),
            "frames_per_attempt": int(cfg["decision"]["frames_per_attempt"]), "challenge_enabled": challenge_on}
    print(f"[collect] session {session}: {args.n} x {args.type}, subject {args.subject}, light {args.light}, "
          f"challenge {'on' if challenge_on else 'off'}\n[collect] saving to {shown}\n"
          f"[collect] {HOW.get(args.type, 'Present the attack the same way every time.')}")
    tty = sys.stdin is not None and sys.stdin.isatty()
    done, last_uid, last_decision, tally = 0, None, None, {}
    try:
        while done < args.n:
            if args.auto or not tty:
                for s in range(int(round(args.auto)), 0, -1):
                    print(f"   next attempt in {s} s", end="\r", flush=True)
                    time.sleep(1)
                if args.auto:
                    print(" " * 30, end="\r")
            else:
                cmd = input(f"[{done + 1}/{args.n}] Enter = start, x = discard the last attempt, q = quit: ")
                cmd = cmd.strip().lower()
                if cmd == "q":
                    break
                if cmd == "x":
                    if last_uid:
                        with open(out_path, "a", encoding="utf-8") as f:
                            f.write(json.dumps({"kind": "discard", "attempt_uid": last_uid,
                                                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat()}) + "\n")
                        print(f"   discarded {last_uid}")
                        tally[last_decision] -= 1
                        done, last_uid = done - 1, None
                    continue
            res, p_frames, samples = one_attempt(pipe, src, cfg, challenge_on)
            rec = {**base, "uid": f"{session}-{uuid.uuid4().hex[:6]}", "n": done + 1,
                   "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                   "decision": res["decision"], "passive_decision": res["passive_decision"],
                   "passive_reason": res["error_code"] if res["passive_decision"] in ("RETRY", "TECH_FAILURE") else None,
                   "reason": res["reason"], "score_live": res["score_live"], "p_live_frames": p_frames,
                   "frames_valid": res["frames_valid"], "frames_captured": res["frames_captured"],
                   "frame_reasons": res["frame_reasons"], "duration_ms": res["duration_ms"],
                   "median_stage_ms": res["median_stage_ms"], "challenge": res["challenge"], "match": None}
            if svc is not None and samples:
                try:
                    rec["match"] = match(svc, samples)
                except Exception as e:
                    print(f"   face match failed: {e}")
            samples.clear()  # face crops stay in RAM only
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            done, last_uid, last_decision = done + 1, rec["uid"], rec["decision"]
            tally[rec["decision"]] = tally.get(rec["decision"], 0) + 1
            print(summary_line(done, rec))
    except KeyboardInterrupt:
        print()
    finally:
        src.close()
    print(f"[collect] {done} attempt(s) saved: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    print(f"[collect] report: python -m src.edge.evaluate {shown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
