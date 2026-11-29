#!/usr/bin/env bash
# One-command host setup on a plain Linux server (no Docker): free local model + app + public URL.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${OLLAMA_MODEL:-qwen2.5-coder:7b}"

command -v ollama >/dev/null || curl -fsSL https://ollama.com/install.sh | sh
pgrep -x ollama >/dev/null || (nohup ollama serve >/tmp/ollama.log 2>&1 &) && sleep 3
ollama pull "$MODEL"

python3 -m pip install -r requirements.txt
export OLLAMA_MODEL="$MODEL" VERIFORGE_EXECUTE=1 DEFAULT_PROVIDER=ollama LLM_TIMEOUT=900
nohup python3 app.py >/tmp/veriforge.log 2>&1 &
sleep 5

if ! command -v cloudflared >/dev/null; then
  curl -fsSL -o /tmp/cloudflared \
    "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$(dpkg --print-architecture)"
  chmod +x /tmp/cloudflared && sudo mv /tmp/cloudflared /usr/local/bin/cloudflared
fi
echo "Local:  http://localhost:7860"
echo "Public URL appears below (https://<random>.trycloudflare.com):"
exec cloudflared tunnel --no-autoupdate --url http://localhost:7860
