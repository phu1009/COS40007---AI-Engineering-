#!/usr/bin/env bash
# Compare speed settings on the Pi, one benchmark per configuration, then print one table.
# Sit still in front of the camera while it runs (about 5-7 minutes on a Pi 3).
#   bash scripts/bench_matrix.sh            # USB webcam
#   bash scripts/bench_matrix.sh picam 100  # camera, frames per configuration
set -euo pipefail
cd "$(dirname "$0")/.."
CAM="${1:-usb}"
N="${2:-100}"
PY="${PY:-.venv/bin/python}"
run() {  # tag, then any --set/--models options
  local tag="$1"; shift
  echo "== $tag"
  "$PY" -m src.edge.bench --camera "$CAM" --frames "$N" --warmup 10 --tag "$tag" "$@" > /dev/null
}
run A-t4                --set runtime.onnx_threads=4 --set runtime.onnx_spinning=true --models all
run B-t2                --set runtime.onnx_threads=2 --set runtime.onnx_spinning=true --models all
run C-t2-nospin         --set runtime.onnx_threads=2 --set runtime.onnx_spinning=false --models all
run D-t2-nospin-cv2     --set runtime.onnx_threads=2 --set runtime.onnx_spinning=false --set runtime.opencv_threads=2 --models all
run E-D-det240          --set runtime.onnx_threads=2 --set runtime.onnx_spinning=false --set runtime.opencv_threads=2 \
                        --set preprocessing.detector_input_width=240 --models all
run F-E-v2only          --set runtime.onnx_threads=2 --set runtime.onnx_spinning=false --set runtime.opencv_threads=2 \
                        --set preprocessing.detector_input_width=240 --models v2
run G-default           # configs/pad_config.yaml as committed (the configuration the Pi runs)
"$PY" -m src.edge.bench_report --last 7 --md logs/bench_matrix.md
echo "power now: $(vcgencmd get_throttled 2>/dev/null || echo n/a)"
