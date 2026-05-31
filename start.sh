#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

APP_HOST="${APP_HOST:-127.0.0.1}"
APP_PORT="${APP_PORT:-5500}"
OLLAMA_HOST="${OLLAMA_HOST_OVERRIDE:-127.0.0.1:5501}"
OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://${OLLAMA_HOST}}"
OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:e2b}"
OLLAMA_PULL="${OLLAMA_PULL:-1}"
OLLAMA_SCHED_SPREAD="${OLLAMA_SCHED_SPREAD:-true}"
INSTALL_ML_DEPS="${INSTALL_ML_DEPS:-1}"
PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
START_CACHE_DIR="${START_CACHE_DIR:-.start-cache}"

requirements_hash() {
  sha256sum "$@" | sha256sum | awk '{print $1}'
}

install_requirements_if_needed() {
  local marker="$1"
  local requirements_file="$2"
  local hash

  hash="$(requirements_hash "$requirements_file")"
  if [[ -f "$marker" && "$(cat "$marker")" == "$hash" ]]; then
    echo "Python dependencies already installed for: $requirements_file"
    return
  fi

  python -m pip install -r "$requirements_file"
  printf '%s\n' "$hash" > "$marker"
}

ollama_model_exists() {
  curl -fsS "${OLLAMA_BASE_URL}/api/tags" \
    | python -c '
import json
import sys

wanted = sys.argv[1]
try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(1)

for model in data.get("models", []):
    names = {model.get("name"), model.get("model")}
    if wanted in names:
        sys.exit(0)

sys.exit(1)
' "$OLLAMA_MODEL"
}

if [[ ! -d .venv ]]; then
  PYTHON_BIN="${PYTHON_BIN:-}"
  if [[ -z "$PYTHON_BIN" ]]; then
    if command -v python3.12 >/dev/null 2>&1; then
      PYTHON_BIN="python3.12"
    elif command -v python3.11 >/dev/null 2>&1; then
      PYTHON_BIN="python3.11"
    else
      PYTHON_BIN="python3"
    fi
  fi
  "$PYTHON_BIN" -m venv .venv
fi

source .venv/bin/activate
mkdir -p "$START_CACHE_DIR"

if [[ ! -f "${START_CACHE_DIR}/pip-upgraded" ]]; then
  python -m pip install --upgrade pip
  touch "${START_CACHE_DIR}/pip-upgraded"
else
  echo "pip already upgraded for this environment"
fi

install_requirements_if_needed "${START_CACHE_DIR}/requirements.sha256" requirements.txt

if [[ "$INSTALL_ML_DEPS" == "1" ]]; then
  install_requirements_if_needed "${START_CACHE_DIR}/requirements-ml.sha256" requirements-ml.txt
fi

export APP_HOST APP_PORT OLLAMA_BASE_URL OLLAMA_MODEL PYTORCH_CUDA_ALLOC_CONF

if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  if [[ -n "$GPU_COUNT" && "$GPU_COUNT" != "0" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 "$((GPU_COUNT - 1))")"
  fi
fi

mkdir -p logs runs

if command -v ollama >/dev/null 2>&1; then
  if ! curl -fsS "${OLLAMA_BASE_URL}/api/tags" >/dev/null 2>&1; then
    OLLAMA_HOST="$OLLAMA_HOST" OLLAMA_SCHED_SPREAD="$OLLAMA_SCHED_SPREAD" ollama serve > logs/ollama.log 2>&1 &
    OLLAMA_PID=$!
    trap 'kill ${OLLAMA_PID:-0} >/dev/null 2>&1 || true' EXIT
    for _ in {1..30}; do
      curl -fsS "${OLLAMA_BASE_URL}/api/tags" >/dev/null 2>&1 && break
      sleep 1
    done
  fi
  if [[ "$OLLAMA_PULL" == "1" ]]; then
    if ollama_model_exists; then
      echo "Ollama model already available: $OLLAMA_MODEL"
    else
      OLLAMA_HOST="$OLLAMA_HOST" ollama pull "$OLLAMA_MODEL" || true
    fi
  fi
else
  echo "Ollama is not installed or not on PATH. Summary step will fail until Ollama is available." >&2
fi

exec uvicorn app.main:app --host "$APP_HOST" --port "$APP_PORT"
