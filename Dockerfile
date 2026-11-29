# One image = the app + Ollama + a LangGraph/LangChain pipeline. Works on Render, Docker Compose,
# or any single-container host. Base is the official Ollama image so the server and its libraries
# come from upstream; Python runs in a venv on top.
ARG OLLAMA_VERSION=latest
FROM ollama/ollama:${OLLAMA_VERSION}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-pip util-linux curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m -s /bin/bash forge && chown -R forge /app && chmod +x scripts/*.sh

# Defaults that suit a small CPU host (Render "standard" = 2 GB RAM). Override per deployment:
#   OLLAMA_MODEL=qwen2.5-coder:7b needs ~8 GB RAM; OLLAMA_MODELS should be on a persistent disk.
# OLLAMA_HOST is pinned because the base image sets 0.0.0.0, which the app must not use as a URL.
ENV VERIFORGE_EXECUTE=1 \
    OLLAMA_HOST=127.0.0.1:11434 \
    OLLAMA_MODEL=qwen2.5-coder:1.5b \
    OLLAMA_MODELS=/data/ollama \
    OLLAMA_NUM_CTX=8192 \
    LLM_TIMEOUT=1800 \
    PORT=7860
# The base image declares ENTRYPOINT ["/bin/ollama"]; we start both processes from scripts/start.sh.
ENTRYPOINT []
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -s -o /dev/null http://localhost:${PORT:-7860}/ || exit 1
CMD ["bash", "scripts/start.sh"]
