#!/usr/bin/env bash
set -euo pipefail

MODEL_ROOT="$HOME/.insightface/models"
MODEL_NAME="buffalo_l"
ZIP_PATH="$MODEL_ROOT/${MODEL_NAME}.zip"
TMP_PATH="$ZIP_PATH.part"
MODEL_DIR="$MODEL_ROOT/$MODEL_NAME"
URL="https://github.com/deepinsight/insightface/releases/download/v0.7/${MODEL_NAME}.zip"

mkdir -p "$MODEL_ROOT"

if { [ -d "$MODEL_DIR" ] && [ -f "$MODEL_DIR/det_10g.onnx" ] && [ -f "$MODEL_DIR/w600k_r50.onnx" ]; } || { [ -f "$MODEL_ROOT/det_10g.onnx" ] && [ -f "$MODEL_ROOT/w600k_r50.onnx" ]; }; then
  echo "insightface model already ready: $MODEL_DIR"
  exit 0
fi

# Reuse partial zip if present.
if [ -f "$ZIP_PATH" ] && [ ! -f "$TMP_PATH" ]; then
  mv "$ZIP_PATH" "$TMP_PATH"
fi

if command -v curl >/dev/null 2>&1; then
  echo "downloading $MODEL_NAME model (supports resume)..."
  curl -L --fail --retry 5 --retry-delay 2 --connect-timeout 20 -C - "$URL" -o "$TMP_PATH"
elif command -v wget >/dev/null 2>&1; then
  echo "downloading $MODEL_NAME model via wget..."
  wget -c -O "$TMP_PATH" "$URL"
else
  echo "curl/wget not found" >&2
  exit 1
fi

mv "$TMP_PATH" "$ZIP_PATH"
rm -rf "$MODEL_DIR"
unzip -o "$ZIP_PATH" -d "$MODEL_ROOT" >/dev/null

if [ ! -f "$MODEL_DIR/det_10g.onnx" ] || [ ! -f "$MODEL_DIR/w600k_r50.onnx" ]; then
  # Some archives unpack directly into MODEL_ROOT.
  if [ -f "$MODEL_ROOT/det_10g.onnx" ] && [ -f "$MODEL_ROOT/w600k_r50.onnx" ]; then
    echo "insightface model ready: $MODEL_ROOT"
    exit 0
  fi
  echo "downloaded archive is incomplete: $MODEL_DIR" >&2
  exit 1
fi

echo "insightface model ready: $MODEL_DIR"
