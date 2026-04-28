#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [ ! -d ".venv" ]; then
  python3 -m venv .venv
fi

. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e '.[dev,vision,queue]'

bash scripts/download_models.sh
bash scripts/download_insightface_models.sh

echo "production bootstrap complete"
echo "start service: uvicorn face_alg.main:app --host 0.0.0.0 --port 8000"
