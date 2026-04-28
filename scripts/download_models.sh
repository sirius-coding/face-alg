#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="$ROOT_DIR/models"
mkdir -p "$MODEL_DIR"

FER_URL="https://media.githubusercontent.com/media/onnx/models/main/validated/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx"
OUT="$MODEL_DIR/emotion-ferplus-8.onnx"
TMP_OUT="$MODEL_DIR/emotion-ferplus-8.onnx.tmp"

if command -v curl >/dev/null 2>&1; then
  echo "downloading FER+ model via curl..."
  curl -L --fail --retry 3 --connect-timeout 20 "$FER_URL" -o "$TMP_OUT"
elif command -v wget >/dev/null 2>&1; then
  echo "downloading FER+ model via wget..."
  wget -O "$TMP_OUT" "$FER_URL"
else
  echo "curl/wget not found" >&2
  exit 1
fi

python3 - <<PY
import onnxruntime as ort
ort.InferenceSession("$TMP_OUT", providers=["CPUExecutionProvider"])
print("onnx model check passed")
PY

mv "$TMP_OUT" "$OUT"

echo "model saved: $OUT"
