#!/usr/bin/env bash
set -euo pipefail

# Resolve the project root directory regardless of where the script is invoked from
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

ENV_FILE="src/.env"

echo "=================================================="
echo " Starting Local LLM Inference API (macOS / MPS)"
echo "=================================================="

# 1. Verify Poetry is available
if ! command -v poetry &> /dev/null; then
    echo "Error: Poetry is not installed or not in your PATH."
    echo "Install it via: brew install poetry"
    exit 1
fi

# 2. Load variables from src/.env
if [ -f "$ENV_FILE" ]; then
    echo "Loading environment variables from $ENV_FILE..."
    set -a
    source "$ENV_FILE"
    set +a
else
    echo "Warning: $ENV_FILE not found. Using default local settings."
fi

# 3. Install dependencies via Poetry
echo "Installing/syncing dependencies with Poetry..."
poetry install --extras "serve train dev"

# 4. Set macOS-specific local defaults (overridable via src/.env or CLI)
# export MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-0.6B}"
# export INFERENCE_BACKEND="${INFERENCE_BACKEND:-hf}"
# export HOST="${HOST:-0.0.0.0}"
# export PORT="${PORT:-8000}"
# export ENV="${ENV:-dev}"

# # Prevent Hugging Face tokenizer fork warnings on macOS
# export TOKENIZERS_PARALLELISM=false

echo "--------------------------------------------------"
echo " Env:     $ENV_FILE"
echo " Model:   $MODEL_PATH"
echo " Backend: $INFERENCE_BACKEND (Apple Silicon MPS / CPU)"
echo " URL:     http://localhost:$PORT"
echo " Docs:    http://localhost:$PORT/docs"
echo "--------------------------------------------------"

# 5. Launch FastAPI via Uvicorn inside the Poetry environment
exec poetry run uvicorn src.api.main:app \
    --host "$HOST" \
    --port "$PORT" \
    --reload
