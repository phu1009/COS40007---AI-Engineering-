"""Synthetic face captures for the pipeline demo (live, print, LCD replay, OLED replay).

The real datasets (CelebA-Spoof, Replay-Attack) are licensed and tens of GB, and the
consented Raspberry Pi captures must stay in private storage, so the CI pipeline runs on a
synthetic stand-in. This generator extends the one in the Task 2 `model.py` with
capture conditions (lighting) and a new attack instrument (OLED screen replay) so that the
monitoring can be demonstrated on realistic kinds of drift (Task 1 §3.3: new room lighting =
data drift, new high-resolution OLED phone = concept drift).

Every image is fully determined by the spec's seed, so a batch can be re-created exactly.
"""

import numpy as np

LIGHTING = ("normal", "dark", "bright", "backlit")


def _grid(size):
    yy, xx = np.mgrid[0:size, 0:size] / size
    return yy, xx


def make_subject(rng):
    return {
        "skin": rng.uniform([0.55, 0.40, 0.30], [0.95, 0.75, 0.60]),
        "bg": rng.uniform(0.1, 0.9, size=3),
        "face_w": rng.uniform(0.28, 0.36),
        "face_h": rng.uniform(0.36, 0.44),
        "eye_gap": rng.uniform(0.12, 0.18),
    }


def render_face(s, rng, size, lighting):
    """Face (ellipse, eyes, mouth) with random position and the given lighting condition."""
    yy, xx = _grid(size)
    cx, cy = 0.5 + rng.normal(0, 0.03), 0.5 + rng.normal(0, 0.03)
    face = ((xx - cx) / s["face_w"]) ** 2 + ((yy - cy) / s["face_h"]) ** 2 <= 1
    img = np.ones((size, size, 3)) * s["bg"]
    img[face] = s["skin"]
    for ex in (cx - s["eye_gap"], cx + s["eye_gap"]):
        eye = ((xx - ex) / 0.05) ** 2 + ((yy - (cy - 0.08)) / 0.03) ** 2 <= 1
        img[eye] = 0.15
    mouth = ((xx - cx) / 0.12) ** 2 + ((yy - (cy + 0.18)) / 0.03) ** 2 <= 1
    img[mouth] = [0.55, 0.2, 0.2]
    side = xx * rng.choice([-1, 1]) + 0.5
    if lighting == "normal":
        light = 0.75 + 0.5 * rng.uniform() * side
    elif lighting == "dark":            # dim room: low exposure
        light = 0.28 + 0.22 * rng.uniform() * side
    elif lighting == "bright":          # strong light: over-exposure
        light = 1.15 + 0.3 * rng.uniform() * side
    elif lighting == "backlit":         # window behind the user: dark face, bright background
        light = np.where(face, 0.5, 1.5) + 0.2 * rng.uniform() * side
    else:
        raise ValueError(f"unknown lighting {lighting}")
    return img * light[..., None]


def sensor_noise(lighting):
    return 0.07 if lighting == "dark" else 0.03   # higher gain in low light


def make_live(s, rng, size, lighting):
    return render_face(s, rng, size, lighting) + rng.normal(0, sensor_noise(lighting), (size, size, 3))


def make_print(s, rng, size, lighting):
    """Printed photo: halftone dots, washed-out colours, paper tint."""
    yy, xx = _grid(size)
    img = render_face(s, rng, size, lighting)
    period, strength = rng.uniform(3.0, 5.0), rng.uniform(0.04, 0.12)
    dots = np.sin(2 * np.pi * xx * size / period) * np.sin(2 * np.pi * yy * size / period)
    gray = img.mean(axis=2, keepdims=True)
    img = 0.6 * img + 0.4 * gray + strength * dots[..., None] + [0.04, 0.03, 0.0]
    return img + rng.normal(0, sensor_noise(lighting) * 0.7, img.shape)


def make_replay(s, rng, size, lighting):
    """LCD phone/monitor replay: moire stripes, bluish cast, glare spot."""
    yy, xx = _grid(size)
    img = render_face(s, rng, size, lighting)
    angle, freq, strength = rng.uniform(0, np.pi), rng.uniform(6, 14), rng.uniform(0.04, 0.12)
    moire = np.sin(2 * np.pi * freq * (xx * np.cos(angle) + yy * np.sin(angle)))
    gx, gy = rng.uniform(0.2, 0.8, size=2)
    glare = np.exp(-(((xx - gx) ** 2 + (yy - gy) ** 2) / 0.01)) * rng.uniform(0.1, 0.4)
    img = img * [0.92, 0.97, 1.08] + strength * moire[..., None] + glare[..., None]
    return img + rng.normal(0, sensor_noise(lighting) * 0.7, img.shape)


def make_replay_oled(s, rng, size, lighting):
    """High-resolution OLED replay (new attack instrument): no visible moire or blue cast, only
    a faint sub-pixel grid and slightly over-saturated colours - much harder to spot."""
    yy, xx = _grid(size)
    img = render_face(s, rng, size, lighting)
    mean = img.mean(axis=2, keepdims=True)
    img = mean + (img - mean) * rng.uniform(1.15, 1.35)           # vivid OLED colours
    period = rng.uniform(2.1, 2.6)
    grid = np.sin(2 * np.pi * xx * size / period) + np.sin(2 * np.pi * yy * size / period)
    img = img + rng.uniform(0.03, 0.05) * grid[..., None]
    return img + rng.normal(0, sensor_noise(lighting) * 0.5, img.shape)


MAKERS = {"live": make_live, "print": make_print, "replay": make_replay, "replay_oled": make_replay_oled}


def generate(spec, size=64):
    """Return uint8 images (N, size, size, 3) and manifest rows for one dataset spec."""
    rng = np.random.default_rng(int(spec["seed"]))
    lighting_names = list(spec.get("lighting", {"normal": 1.0}))
    lighting_p = np.array([spec.get("lighting", {"normal": 1.0})[k] for k in lighting_names], float)
    lighting_p /= lighting_p.sum()
    classes = ["live"] + list(spec["attacks"])
    n_subjects, captures = int(spec["subjects"]), int(spec["captures_per_class"])
    offset = int(spec.get("subject_offset", 0))

    split_of = {}
    if spec.get("kind") == "base":   # subject-disjoint train/val/test, test frozen at creation
        order = rng.permutation(n_subjects)
        tr, va = (int(f * n_subjects) for f in spec["split"][:2])
        for i, sid in enumerate(order):
            split_of[sid] = "train" if i < tr else ("val" if i < tr + va else "test")

    images, rows = [], []
    for sid in range(n_subjects):
        subject = make_subject(rng)
        for cls in classes:
            for _ in range(captures):
                lighting = str(rng.choice(lighting_names, p=lighting_p))
                img = MAKERS[cls](subject, rng, size, lighting)
                images.append(np.clip(np.rint(img * 255), 0, 255).astype(np.uint8))
                rows.append({
                    "idx": len(rows), "subject_id": f"S{offset + sid:05d}",
                    "label": 1 if cls == "live" else 0, "attack_type": cls, "lighting": lighting,
                    "split": split_of.get(sid, ""), "batch": spec["name"],
                })
    return np.stack(images), rows
