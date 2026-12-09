"""Export the pre-trained MiniFASNet baseline (Minivision Silent-Face-Anti-Spoofing, Apache-2.0)
from PyTorch .pth weights to ONNX for the Raspberry Pi edge service.

Run on a PC (needs torch + onnx), not on the Pi:

    git clone --depth 1 https://github.com/minivision-ai/Silent-Face-Anti-Spoofing.git sf
    python tools/export_minifasnet_onnx.py --weights-dir sf/resources/anti_spoof_models --out models

The network is re-implemented in src/training/minifasnet.py (same layer names, so the weights
load with strict=True) to avoid importing third-party code. Each exported model takes a 1x3x80x80 float32 BGR crop
with raw 0-255 pixel values (no /255, no mean/std) and returns softmax probabilities
[p_spoof_a, p_live, p_spoof_b] - class 1 is a live (bona fide) face.
"""

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the "Group Project" folder
from src.training.minifasnet import MODELS, export_onnx, load  # noqa: E402  (network shared with training)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True, type=Path)
    ap.add_argument("--out", default=Path("models"), type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for fname, (name, keep_key, se, scale) in MODELS.items():
        model = load(args.weights_dir / fname, keep_key, se)
        out = args.out / f"{name}_{scale}_80x80.onnx"
        export_onnx(model, out)
        sha = hashlib.sha256(out.read_bytes()).hexdigest()
        print(f"{out}  scale={scale}  sha256={sha}")


if __name__ == "__main__":
    main()
