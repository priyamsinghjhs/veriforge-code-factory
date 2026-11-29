#!/usr/bin/env bash
# Container entrypoint. Runs as root only long enough to prepare the model directory (Render mounts
# persistent disks root-owned), then drops to the unprivileged "forge" user for everything else.
set -euo pipefail
cd /app

if [ "$(id -u)" = "0" ]; then
  MODELS_DIR="${OLLAMA_MODELS:-/data/ollama}"
  if ! mkdir -p "$MODELS_DIR" 2>/dev/null; then
    MODELS_DIR=/home/forge/.ollama/models        # no disk mounted: models are re-downloaded per deploy
    mkdir -p "$MODELS_DIR"
  fi
  [ "$(stat -c %U "$MODELS_DIR")" = "forge" ] || chown -R forge:forge "$MODELS_DIR"
  chown -R forge:forge /home/forge 2>/dev/null || true
  if ! setpriv --reuid=forge --regid=forge --init-groups test -w "$MODELS_DIR"; then
    echo "[stack] $MODELS_DIR is not writable by the app user; using /tmp/ollama-models (model re-downloads on restart)"
    MODELS_DIR=/tmp/ollama-models
    mkdir -p "$MODELS_DIR" && chown -R forge:forge "$MODELS_DIR"
  fi
  export OLLAMA_MODELS="$MODELS_DIR"
  exec setpriv --reuid=forge --regid=forge --init-groups \
    env HOME=/home/forge OLLAMA_MODELS="$MODELS_DIR" bash scripts/run_stack.sh
fi
exec bash scripts/run_stack.sh
