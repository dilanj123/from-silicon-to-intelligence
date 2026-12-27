#!/bin/sh
set -eu
profile="${1:-light}"
if [ "$profile" = full ]; then python3 -c "import torch,onnx,onnxruntime,fastapi" || { echo "full profile: mandatory deps missing" >&2; exit 1; }; fi
python3 -m unittest discover -s tests -v
