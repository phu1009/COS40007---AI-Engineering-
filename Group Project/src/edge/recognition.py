"""Face recognition for registered users (who is it?) - runs only after the liveness check passed.

Model: SFace (OpenCV Zoo `face_recognition_sface_2021dec.onnx`, Apache-2.0): a 112x112 face aligned
on its 5 landmarks -> 128-d embedding; two faces are the same person when the cosine similarity of
their embeddings is >= the threshold (0.363 is the official LFW operating point, LFW accuracy 99.60 %).

Only the pure-numpy parts (alignment maths, head pose, templates, matching) are needed by the tests;
OpenCV and ONNX Runtime are imported where they are used, so CI runs without them.
"""

from dataclasses import dataclass

import numpy as np

# 112x112 ArcFace/SFace landmark template (right eye, left eye, nose tip, right and left mouth corner);
# the same points cv::FaceRecognizerSF::alignCrop uses.
TEMPLATE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                         [41.5493, 92.3655], [70.7299, 92.2041]], np.float64)


def similarity_transform(src, dst=TEMPLATE_112):
    """2x3 matrix of the rotation + uniform scale + shift that maps src points onto dst (Umeyama)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s, d = src - mu_s, dst - mu_d
    cov = d.T @ s / len(src)
    u, sv, vt = np.linalg.svd(cov)
    sign = np.eye(2)
    if np.linalg.det(cov) < 0:
        sign[1, 1] = -1
    rot = u @ sign @ vt
    scale = float((sv * np.diag(sign)).sum() / ((s ** 2).sum() / len(src)))
    shift = mu_d - scale * rot @ mu_s
    return np.hstack([scale * rot, shift[:, None]])


def align_face(frame, landmarks):
    """Aligned 112x112 BGR face crop (kept in memory only, never written to disk)."""
    import cv2

    return cv2.warpAffine(frame, similarity_transform(landmarks), (112, 112), flags=cv2.INTER_LINEAR)


def head_pose(landmarks):
    """Rough head pose from the 5 landmarks: (yaw, roll_deg). yaw = sideways offset of the nose tip
    from the eye midpoint, in eye distances, after removing the roll (0 = frontal, ~0.2 = 20 deg)."""
    re, le, nose = (np.asarray(p, np.float64) for p in landmarks[:3])
    d = le - re
    roll = float(np.degrees(np.arctan2(d[1], d[0])))
    eye_dist = float(np.hypot(*d)) or 1.0
    c, s = np.cos(np.radians(-roll)), np.sin(np.radians(-roll))
    off = nose - (re + le) / 2
    return float((c * off[0] - s * off[1]) / eye_dist), roll


def normalize(v):
    v = np.asarray(v, np.float32)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


@dataclass
class Probe:
    """The embeddings of one attempt: their normalised mean and how well they agree."""
    vector: np.ndarray  # (128,) unit length
    consistency: float  # lowest cosine between any two samples (1.0 for a single sample)
    samples: int


def make_probe(embeddings):
    """Pairwise, not 'cosine to the mean': n unrelated faces are each ~1/sqrt(n) (0.58 for 3) from
    their own mean, which would pass a 0.5 check, while two different people are ~0 apart."""
    e = normalize(embeddings)
    if e.ndim != 2 or len(e) == 0:
        raise ValueError("need at least one embedding")
    sims = e @ e.T
    consistency = float(sims[np.triu_indices(len(e), 1)].min()) if len(e) > 1 else 1.0
    return Probe(normalize(e.mean(0)), consistency, len(e))


def best_score(probe_vec, templates):
    """Highest cosine between the probe and any of one user's templates (-1 if none)."""
    if templates is None or len(templates) == 0:
        return -1.0
    return float((normalize(templates) @ probe_vec).max())


def identify(probe_vec, gallery, threshold, margin):
    """1:N search. gallery: {user_id: (n, 128) templates}. Returns (user_id or None, best, runner_up).
    The best user must reach the threshold AND beat the runner-up by `margin`, otherwise nobody is
    returned - with many users two similar-looking people can both pass a 1:1 threshold."""
    scores = sorted(((best_score(probe_vec, t), uid) for uid, t in gallery.items()), reverse=True)
    if not scores:
        return None, -1.0, -1.0
    best, uid = scores[0]
    runner = scores[1][0] if len(scores) > 1 else -1.0
    if best >= threshold and best - runner >= margin:
        return uid, best, runner
    return None, best, runner


def select_samples(samples, k, min_live):
    """Pick up to k buffered frames for recognition: only frames that individually scored live
    (p_live >= min_live), sharpest first. Frames of a photo slipped in between live frames are
    therefore never used to decide who the person is."""
    live = [s for s in samples if s.p_live is not None and s.p_live >= min_live]
    live.sort(key=lambda s: s.sharpness, reverse=True)
    return live[:k]


@dataclass
class FaceSample:
    """One valid frame of an attempt, kept in RAM until the attempt ends (never written to disk)."""
    roi: np.ndarray        # the face region, 2x the face box, at full camera resolution
    landmarks: np.ndarray  # 5x2 landmarks in roi coordinates (from the fast low-resolution detection)
    sharpness: float
    p_live: float | None
    face_px: float = 0.0


def face_roi(frame, box, k=2.0):
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * k
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(frame.shape[1], cx + s / 2)), int(min(frame.shape[0], cy + s / 2))
    return frame[y0:y1, x0:x1].copy(), (x0, y0)


def make_sample(frame, face, p_live, sharpness):
    roi, (x0, y0) = face_roi(frame, face.box)
    return FaceSample(roi, np.asarray(face.landmarks, np.float64) - (x0, y0), float(sharpness), p_live,
                      float(face.box[2]))


def aligned_crop(sample, refine_detector=None):
    """Align one sample. The live loop detects faces on a 240-px copy of the frame, whose landmarks
    are a few pixels off at full resolution (embedding cosine 0.85 vs full-resolution landmarks on
    the test images); re-detecting on the full-resolution face region brings that to 0.92-0.98
    for ~7 ms (x86) per sample, so it is done only for the few samples that get embedded."""
    lm = sample.landmarks
    if refine_detector is not None:
        faces = refine_detector.detect(sample.roi)
        if faces:
            lm = faces[0].landmarks
    return align_face(sample.roi, lm)


class SFaceEmbedder:
    """SFace in ONNX Runtime (same numbers as cv2.FaceRecognizerSF.feature, max diff 3e-6)."""

    def __init__(self, model_path, threads=2, spinning=False):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.log_severity_level = 3  # the zoo file lists its weights as graph inputs: silence 300 warnings
        if not spinning:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name

    def embed(self, crops):
        """(n, 128) unit-length embeddings of aligned 112x112 BGR crops."""
        import cv2

        out = []
        for crop in crops:  # the model has a fixed batch size of 1
            blob = cv2.dnn.blobFromImage(crop, 1.0, (112, 112), (0, 0, 0), swapRB=True, crop=False)
            out.append(self.sess.run(None, {self.input: blob})[0][0])
        return normalize(np.stack(out))
