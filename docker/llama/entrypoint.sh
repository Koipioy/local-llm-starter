#!/bin/bash
set -euo pipefail

export PYTHONPATH="/app:${PYTHONPATH:-}"
cd /app

VISION_ARGS=()
if [ "${LLAMA_VISION_DEFAULT:-0}" = "1" ]; then
  VISION_ARGS+=(--vision-default)
fi

exec python3 -m modules.llama_server \
  --exec \
  --models-root "${LLAMA_MODELS_ROOT:-/models}" \
  "${VISION_ARGS[@]}"
