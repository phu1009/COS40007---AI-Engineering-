"""Check that the Pi is ready: OS, Python packages, model files, models running, camera.

    python -m src.edge.selftest                    # software + models
    python -m src.edge.selftest --camera picam     # ... and grab frames from the camera
    python -m src.edge.selftest --image a.jpg b.jpg  # score photos (prints p_live per image)
    python -m src.edge.selftest --camera usb --quality 30   # face size / brightness / sharpness per frame
    python -m src.edge.selftest --camera usb --challenge-check   # guided 16 s test of the head-turn / smile challenge
    python -m src.edge.selftest --camera usb --pose 80      # raw head turn / smile numbers, frame by frame
"""

import argparse
import platform
import sys
import time

CHECKS = []


def check(name):
    def wrap(fn):
        CHECKS.append((name, fn))
        return fn
    return wrap


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", default=None, help="picam | usb | usb:N")
    ap.add_argument("--image", nargs="*", default=[])
    ap.add_argument("--quality", type=int, default=0, metavar="N",
                    help="with --camera: print the quality numbers of N frames (to tune the thresholds)")
    ap.add_argument("--pose", type=int, default=0, metavar="N",
                    help="with --camera: print yaw and mouth width of N frames (to tune the challenge)")
    ap.add_argument("--challenge-check", action="store_true",
                    help="with --camera: guided test - look straight, turn left, turn right, smile - and a verdict")
    args = ap.parse_args(argv)
    ctx = {}

    @check("64-bit OS (aarch64)")
    def _arch():
        m = platform.machine()
        assert m in ("aarch64", "x86_64", "AMD64"), f"{m}: install Raspberry Pi OS (64-bit)"
        return m

    @check("Python >= 3.11")
    def _py():
        assert sys.version_info >= (3, 11), sys.version
        return platform.python_version()

    @check("OpenCV with YuNet (>= 4.8)")
    def _cv():
        import cv2
        version = tuple(int(v) for v in cv2.__version__.split(".")[:2])
        assert hasattr(cv2, "FaceDetectorYN") and version >= (4, 8), \
            f"OpenCV {cv2.__version__} is too old for YuNet 2023mar (rerun scripts/setup_pi.sh)"
        return cv2.__version__

    @check("ONNX Runtime")
    def _ort():
        import onnxruntime
        return onnxruntime.__version__

    @check("Config + model files (sha256)")
    def _cfg():
        from .pipeline import ROOT, load_config
        from .vision import check_model_file
        cfg = load_config()
        files = [cfg["preprocessing"]["detector_model"]] + list(cfg["model"]["files"])
        if cfg.get("recognition", {}).get("enabled"):
            files.append(cfg["recognition"]["model"])
        for f in files:
            check_model_file(ROOT / f["path"], f.get("sha256"))
        ctx["cfg"] = cfg
        return f"config v{cfg['config_version']}, {len(files)} files ok"

    @check("Pipeline runs (detector + PAD)")
    def _pipe():
        import numpy as np
        from .pipeline import EdgePipeline
        pipe = EdgePipeline(ctx["cfg"])
        frame = np.full((480, 640, 3), 128, np.uint8)
        pipe.warmup(frame)
        t = time.perf_counter()
        for _ in range(10):
            pipe.pad.predict(frame, (220, 140, 200, 200))
        ctx["pipe"] = pipe
        return (f"PAD {(time.perf_counter() - t) * 100:.1f} ms/frame ({len(pipe.pad.models)} models, "
                f"{pipe.settings['onnx_threads']} ONNX threads)")

    @check("Device signing key (Ed25519)")
    def _key():
        from .pipeline import ROOT
        from .signing import DeviceSigner, verify
        signer = DeviceSigner(ROOT / "keys")
        signed = signer.sign({"decision": "PASS", "nonce": "selftest"})
        assert verify(signed, signer.public_b64), "signature does not verify"
        return f"key_id {signer.key_id} (keys/device_ed25519.pub.b64)"

    @check("Face recognition (SFace) + user store")
    def _recog():
        import numpy as np
        if not ctx["cfg"].get("recognition", {}).get("enabled"):
            return "disabled in the config (liveness-only)"
        from .identity import create_service
        svc = create_service(ctx["cfg"])
        crop = np.full((112, 112, 3), 128, np.uint8)
        svc.embedder.embed([crop])
        t = time.perf_counter()
        for _ in range(5):
            svc.embedder.embed([crop])
        ms = (time.perf_counter() - t) * 200
        return (f"embedding {ms:.0f} ms/face, {svc.store.count_users()} user(s) in "
                f"{svc.store.db_path.name}, template key {svc.store.cipher.key_id}")

    if args.camera:
        @check(f"Camera '{args.camera}'")
        def _cam():
            from .camera import open_source
            with open_source(args.camera) as src:
                for _ in range(5):
                    frame, _ = src.read()
            return f"{frame.shape[1]}x{frame.shape[0]} frames ok"

    failed = 0
    for name, fn in CHECKS:
        try:
            print(f"[ OK ] {name}: {fn()}")
        except Exception as e:
            failed += 1
            print(f"[FAIL] {name}: {e}")
            if name.startswith(("Config", "Pipeline")):
                break

    if args.image and "pipe" in ctx:
        import cv2
        thr = ctx["cfg"]["decision"]["threshold"]
        for path in args.image:
            frame = cv2.imread(path)
            if frame is None:
                print(f"{path}: cannot read")
                continue
            obs, face, m = ctx["pipe"].process(frame)
            verdict = "-" if obs.p_live is None else ("LIVE" if obs.p_live >= thr else "SPOOF")
            score = "" if obs.p_live is None else f" p_live={obs.p_live:.3f}"
            print(f"{path}: {obs.reason}{score} -> {verdict}")
    if args.quality and args.camera and "pipe" in ctx and not failed:
        from .camera import open_source
        from .vision import check_quality
        q = ctx["cfg"]["preprocessing"]
        print(f"limits: face_px >= {q['min_face_px']}, brightness {q['min_brightness']}-"
              f"{q.get('max_brightness', 235)}, sharpness >= {q['min_blur_variance']}")
        with open_source(args.camera) as src:
            for i in range(args.quality):
                frame, _ = src.read()
                faces = ctx["pipe"].detector.detect(frame)
                if not faces:
                    print(f"{i:3d} no face")
                    continue
                reason, m = check_quality(frame, faces[0], q)
                print(f"{i:3d} {reason:15s} " + "  ".join(f"{k}={v:.1f}" for k, v in m.items()))
    if args.pose and args.camera and "pipe" in ctx and not failed:
        pose_numbers(ctx, args.camera, args.pose)
    if args.challenge_check and args.camera and "pipe" in ctx and not failed:
        failed += 0 if challenge_check(ctx, args.camera)["ok"] else 1
    print("All checks passed." if not failed else f"{failed} check(s) failed.")
    return 1 if failed else 0


def pose_numbers(ctx, camera, n):
    """Look straight for the first frames, then turn left, right and smile: the changes against the
    first 5 frames are what the challenge compares with turn_yaw and smile_gain."""
    import statistics

    from . import challenge as C
    from .camera import open_source
    c = C.settings(ctx["cfg"])
    print(f"look straight for 1 s, then turn left / right and smile; needed: turn {c['turn_yaw']:+.2f} "
          f"(left +, right -), smile +{100 * c['smile_gain']:.0f} %")
    base = []
    with open_source(camera) as src:
        for i in range(n):
            pf = ctx["pipe"].pose(src.read()[0])
            if pf.faces != 1 or pf.landmarks is None:
                print(f"{i:3d} {'no face' if pf.faces == 0 else 'no landmarks' if pf.faces == 1 else f'{pf.faces} faces'}")
                continue
            yaw, mouth = C.measures(pf.landmarks, c["mirrored_camera"])
            base.append((yaw, mouth))
            b_yaw = statistics.median(v[0] for v in base[:5])
            b_mouth = statistics.median(v[1] for v in base[:5])
            d, g = yaw - b_yaw, mouth / b_mouth - 1
            seen = ("LEFT" if d >= c["turn_yaw"] else "RIGHT" if d <= -c["turn_yaw"] else
                    "SMILE" if g >= c["smile_gain"] else "")
            print(f"{i:3d} yaw {yaw:+.3f} ({d:+.3f})  mouth {mouth:.3f} ({100 * g:+.0f} %)  {pf.ms:4.0f} ms  {seen}")


CHECK_PLAN = (("straight", "Look straight into the camera lens", 3.0),
              ("turn_left", "Turn your head to YOUR LEFT and hold", 3.0),
              ("straight", "Look back into the camera", 2.0),
              ("turn_right", "Turn your head to YOUR RIGHT and hold", 3.0),
              ("straight", "Look back into the camera", 2.0),
              ("smile", "SMILE broadly (head straight) and hold", 3.0))


def challenge_check(ctx, camera):
    """Guided test of the challenge on this camera: each request for 2-3 s, then the measured values
    against the config, and what to change. Nothing is saved."""
    import time

    from . import challenge as C
    from .camera import open_source
    c = C.settings(ctx["cfg"])
    print("Challenge check (16 s). Put the camera right above the screen you read this on, about an arm's "
          "length away; follow each request until the next one appears.")
    phases = []
    live = camera.startswith(("picam", "usb", "mock"))
    with open_source(camera, loop=not live, realtime=True) as src:  # a video file loops (for testing)
        src.read()
        for left in (3, 2, 1):
            print(f"  starting in {left} ...", flush=True)
            time.sleep(1)
        for key, text, secs in CHECK_PLAN:
            print(f">>> {text.upper() if key != 'straight' else text}", flush=True)
            vals, missed, end = [], 0, time.monotonic() + secs
            while time.monotonic() < end:
                pf = ctx["pipe"].pose(src.read()[0])
                if pf.faces == 1 and pf.landmarks is not None:
                    vals.append(C.measures(pf.landmarks, c["mirrored_camera"]))
                else:
                    missed += 1
            phases.append((key, vals, missed))
    print()
    summary = C.calibrate(ctx["cfg"], phases)
    for line in summary["lines"]:
        print(line)
    return summary


if __name__ == "__main__":
    sys.exit(main())
