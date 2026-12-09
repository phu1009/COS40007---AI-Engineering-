"""Download the model files listed in configs/pad_config.yaml into models/ and check their sha256.

    python -m src.edge.fetch_models

Weights are not committed to git (see .gitignore); they are attached to a GitHub Release of this
repo (tag `pad-model-v<model.version>`, or the file's own `release` tag). Set MODELS_BASE_URL to use
another location.
"""

import hashlib
import os
import sys
import urllib.request

from .settings import ROOT, load_config

REPO = "https://github.com/phu1009/COS40007---AI-Engineering-"
FALLBACK = {  # official upstream copies, used if the release is not reachable
    "face_detection_yunet_2023mar.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"],
    "face_recognition_sface_2021dec.onnx": [
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"],
}


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def download(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def main():
    cfg = load_config()
    base = os.environ.get("MODELS_BASE_URL", f"{REPO}/releases/download/pad-model-v{cfg['model']['version']}")
    files = list(cfg["model"]["files"]) + [cfg["preprocessing"]["detector_model"]]
    if cfg.get("recognition", {}).get("enabled"):
        files.append(cfg["recognition"]["model"])
    failed = 0
    for f in files:
        dest = ROOT / f["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and sha256_bytes(dest.read_bytes()) == f["sha256"]:
            print(f"[ OK ] {dest.name} already present")
            continue
        own = f"{REPO}/releases/download/{f['release']}" if f.get("release") else base  # e.g. the team model
        urls = [f"{own}/{dest.name}"] + FALLBACK.get(dest.name, [])
        for url in urls:
            try:
                data = download(url)
            except Exception as e:
                print(f"[....] {dest.name}: {url} -> {e}")
                continue
            if sha256_bytes(data) != f["sha256"]:
                print(f"[....] {dest.name}: sha256 mismatch from {url}")
                continue
            dest.write_bytes(data)
            print(f"[ OK ] {dest.name} ({len(data) / 1e6:.2f} MB) from {url}")
            break
        else:
            failed += 1
            print(f"[FAIL] {dest.name}: copy it into {dest.parent} by hand (see docs/edge/raspberry-pi-3-setup.md)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
