#!/usr/bin/env bash
# Starts the bundled Ollama server (when wanted), downloads the model in the background, and runs
# the app in the foreground. The web port opens immediately so the host's health check passes while
# a multi-GB model is still downloading; the UI shows "still downloading" until it is ready.
set -uo pipefail
cd /app

MODEL="${OLLAMA_MODEL:-qwen2.5-coder:1.5b}"
NUM_CTX="${OLLAMA_NUM_CTX:-8192}"
STATUS_FILE="${VERIFORGE_PULL_STATUS:-/tmp/veriforge-model-pull.status}"
export OLLAMA_MODEL="$MODEL" OLLAMA_NUM_CTX="$NUM_CTX" VERIFORGE_PULL_STATUS="$STATUS_FILE"

# Decide whether to run Ollama inside this container.
#   VERIFORGE_EMBEDDED_OLLAMA=1|0 forces it; "auto" runs it unless the config points elsewhere
#   (a cloud DEFAULT_PROVIDER, or OLLAMA_HOST set to another machine such as docker-compose's "ollama").
case "$(echo "${VERIFORGE_EMBEDDED_OLLAMA:-auto}" | tr '[:upper:]' '[:lower:]')" in
  1|true|yes|on) START=1 ;;
  0|false|no|off) START=0 ;;
  *)
    HOST="${OLLAMA_HOST:-127.0.0.1:11434}"
    if [ "${DEFAULT_PROVIDER:-ollama}" != "ollama" ]; then START=0
    elif [[ "$HOST" =~ ^(https?://)?(127\.0\.0\.1|localhost|0\.0\.0\.0)(:|/|$) ]]; then START=1
    else START=0; fi ;;
esac

if [ "$START" = "1" ]; then
  export OLLAMA_HOST="127.0.0.1:11434"
  export DEFAULT_PROVIDER="${DEFAULT_PROVIDER:-ollama}"
  # CPU hosts: one model, one request at a time, keep it loaded so only the first call is slow.
  export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-24h}"
  export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
  export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
  export OLLAMA_CONTEXT_LENGTH="$NUM_CTX"
  echo "[stack] embedded Ollama on $OLLAMA_HOST, model=$MODEL, models dir=${OLLAMA_MODELS:-default}"

  export VERIFORGE_OLLAMA_ACTIVE=1 VERIFORGE_OLLAMA_LOG=/tmp/ollama.log
  : > "$VERIFORGE_OLLAMA_LOG"
  {
    echo "[stack] user=$(id -un) ollama=$(command -v ollama || echo MISSING) HOME=${HOME:-unset}"
    echo "[stack] models dir writable: $( [ -w "${OLLAMA_MODELS:-/nonexistent}" ] && echo yes || echo NO )"
    ollama --version 2>&1 | head -2
  } >>"$VERIFORGE_OLLAMA_LOG" 2>&1
  cat "$VERIFORGE_OLLAMA_LOG"

  # Tiny supervisor: if Ollama is killed it comes back instead of leaving a dead app. Every exit is
  # logged with its status; after 10 quick failures in a row it stops (the log then says why).
  (
    fails=0
    while [ "$fails" -lt 10 ]; do
      began=$(date +%s)
      ollama serve >>"$VERIFORGE_OLLAMA_LOG" 2>&1
      code=$?
      echo "[stack] ollama serve exited with status $code" | tee -a "$VERIFORGE_OLLAMA_LOG" >&2
      if [ $(( $(date +%s) - began )) -lt 20 ]; then fails=$((fails+1)); else fails=0; fi
      sleep 2
    done
    echo "[stack] giving up on ollama after repeated crashes" >>"$VERIFORGE_OLLAMA_LOG"
  ) &

  (
    echo "pulling" > "$STATUS_FILE"
    up=0
    for _ in $(seq 1 60); do
      if curl -fs "http://127.0.0.1:11434/api/tags" >/dev/null 2>&1; then up=1; break; fi
      sleep 1
    done
    if [ "$up" = "1" ]; then echo "[stack] ollama is answering on 127.0.0.1:11434" | tee -a "$VERIFORGE_OLLAMA_LOG"
    else echo "[stack] ollama NOT answering after 60s; see the lines above" | tee -a "$VERIFORGE_OLLAMA_LOG"; fi
    ok=0
    if ollama show "$MODEL" >/dev/null 2>&1; then ok=1; else
      for attempt in 1 2 3; do
        echo "[stack] pulling $MODEL (attempt $attempt)"
        if ollama pull "$MODEL" >>/tmp/ollama-pull.log 2>&1; then ok=1; break; fi
        sleep 10
      done
    fi
    if [ "$ok" = "1" ]; then
      echo "ready" > "$STATUS_FILE"
      echo "[stack] model ready; warming it up"
      curl -s "http://127.0.0.1:11434/api/generate" -d \
        "{\"model\":\"$MODEL\",\"prompt\":\"ok\",\"stream\":false,\"options\":{\"num_predict\":1,\"num_ctx\":$NUM_CTX}}" \
        >/dev/null 2>&1 || true
    else
      echo "failed: could not download $MODEL (see /tmp/ollama-pull.log)" > "$STATUS_FILE"
    fi
  ) &
else
  echo "[stack] not starting Ollama (provider=${DEFAULT_PROVIDER:-auto}, host=${OLLAMA_HOST:-unset})"
fi

exec python app.py
