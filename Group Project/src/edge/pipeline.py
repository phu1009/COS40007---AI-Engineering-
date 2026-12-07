"""Per-frame pipeline: detect -> quality check -> crop -> PAD model -> FrameObservation."""

import time

import cv2

from . import decision as D
from .settings import DEFAULT_CONFIG, ROOT, active_model_files, apply_overrides, load_config  # noqa: F401
from .vision import (MiniFASNetPAD, YuNetDetector, check_model_file, check_pose, check_quality, default_threads,
                     to_training_box)


class EdgePipeline:
    def __init__(self, cfg, threads=None):
        self.cfg = cfg
        rt = cfg.get("runtime", {})
        if rt.get("opencv_threads"):  # OpenCV (YuNet) and ONNX Runtime share the Pi's 4 cores
            cv2.setNumThreads(int(rt["opencv_threads"]))
        pre = cfg["preprocessing"]
        det = pre["detector_model"]
        self.quality = pre
        enr = cfg.get("enrollment", {})  # registration: bigger, frontal faces only
        self.profiles = {"enroll": ({**pre, "min_face_px": enr.get("min_face_px", pre["min_face_px"])},
                                    (enr.get("max_yaw", 0.25), enr.get("max_roll_deg", 25)))}
        self.adapt = pre.get("box_to_training_geometry", [1.0, 1.0, 0.0])
        self.detector = YuNetDetector(check_model_file(ROOT / det["path"], det.get("sha256")),
                                      pre.get("detector_input_width", 320), pre.get("detector_score", 0.7))
        threads = threads or rt.get("onnx_threads") or default_threads()
        self.pad = MiniFASNetPAD(cfg["model"], ROOT, threads, spinning=rt.get("onnx_spinning", True))
        self.settings = {
            "onnx_threads": threads, "onnx_spinning": rt.get("onnx_spinning", True),
            "opencv_threads": rt.get("opencv_threads") or cv2.getNumThreads(),
            "detector_input_width": pre.get("detector_input_width", 320),
            "pad_models": [f["path"].split("/")[-1] for f in active_model_files(cfg["model"])],
            "overrides": cfg.get("_overrides", []),
        }
        self.model_version = f'{cfg["model"]["name"]}@{cfg["model"]["version"]}'
        self.config_version = cfg["config_version"]
        self.det_path = det
        self.refiner = None
        if (cfg.get("challenge") or {}).get("enabled"):
            self._make_refiner()

    def _make_refiner(self):
        width = int((self.cfg.get("challenge") or {}).get("refine_width", 160))
        if width > 0:  # lower score: the crop is known to hold the face, only its landmarks are wanted
            self.refiner = YuNetDetector(ROOT / self.det_path["path"], width,
                                         min(0.5, self.quality.get("detector_score", 0.7)))
        return self.refiner

    def pose(self, frame):
        """Challenge frames (src/edge/challenge.py): faces and the main face's landmarks, no PAD.
        The landmarks of the 240-px detection jitter too much for a head turn or a smile, so they are
        re-detected on a crop around the face (1.6x the box, scaled to `refine_width` px). If that fails
        the frame has no landmarks: the two sources differ by up to 0.1 yaw / 10 % mouth width, so
        mixing them would look like movement."""
        from .challenge import PoseFrame
        from .recognition import face_roi

        t0 = time.perf_counter()
        faces = self.detector.detect(frame)
        if not faces:
            return PoseFrame(0, ms=(time.perf_counter() - t0) * 1000)
        face, lm = faces[0], faces[0].landmarks
        refiner = self.refiner or self._make_refiner()
        if refiner is not None:
            roi, (x0, y0) = face_roi(frame, face.box, 1.6)
            found = refiner.detect(roi) if roi.size else []
            bx, by, bw, bh = face.box
            cx, cy = bx + bw / 2 - x0, by + bh / 2 - y0  # the main face, in crop coordinates
            near = min(found, key=lambda f: (f.box[0] + f.box[2] / 2 - cx) ** 2 + (f.box[1] + f.box[3] / 2 - cy) ** 2,
                       default=None)
            lm = None if near is None else near.landmarks + (x0, y0)
        return PoseFrame(len(faces), face.box, lm, (time.perf_counter() - t0) * 1000)

    def process(self, frame, profile=None):
        """Return (FrameObservation, main face or None, quality metrics).
        profile='enroll' applies the stricter registration checks (face size, frontal pose)."""
        quality, pose = self.profiles.get(profile, (self.quality, None))
        t0 = time.perf_counter()
        faces = self.detector.detect(frame)
        t1 = time.perf_counter()
        timings = {"detect": (t1 - t0) * 1000}
        if not faces:
            return D.FrameObservation(D.NO_FACE, None, timings), None, {}
        face = faces[0]
        if len(faces) > 1:
            return D.FrameObservation(D.MULTIPLE_FACES, None, timings), face, {}
        reason, metrics = check_quality(frame, face, quality)
        if reason == D.OK and pose is not None:
            reason, angles = check_pose(face, *pose)
            metrics.update(angles)
        t2 = time.perf_counter()
        timings["quality"] = (t2 - t1) * 1000
        if reason != D.OK:
            return D.FrameObservation(reason, None, timings), face, metrics
        p_live = self.pad.predict(frame, to_training_box(face.box, self.adapt))
        timings["pad"] = (time.perf_counter() - t2) * 1000
        return D.FrameObservation(D.OK, p_live, timings), face, metrics

    def warmup(self, frame, n=3):
        """First ONNX Runtime calls are slow; run a few before timing anything."""
        h, w = frame.shape[:2]
        for _ in range(n):
            self.detector.detect(frame)
            self.pad.predict(frame, (w / 4, h / 4, w / 2, h / 2))
