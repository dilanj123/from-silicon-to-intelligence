#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
profile="${1:-light}"
PY="${PYTHON:-python3}"
if [ "$profile" = full ]; then
  "$PY" -c "import torch,onnx,onnxruntime,fastapi" || { echo "full profile: mandatory deps missing" >&2; exit 1; }
  # Mandatory backend tests must not silently skip because the ONNX
  # artifacts have not been generated yet: generate them first.
  if [ ! -f models/mlp_fp32.onnx ] || [ ! -f models/mlp_int8.onnx ]; then
    "$PY" -m src.evaluate_phase2 >/dev/null
  fi
fi
"$PY" -m unittest discover -s tests -v
