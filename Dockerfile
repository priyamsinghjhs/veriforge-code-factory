FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends util-linux curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd -m forge && chown -R forge /app
USER forge
# Provider settings (DEFAULT_PROVIDER, OLLAMA_HOST, GEMINI_API_KEY, ...) are deliberately NOT baked in:
# they depend on where this image runs. docker-compose.yml sets them for the bundled Ollama service;
# on Render or any single-container host, set them in the service's environment instead.
ENV VERIFORGE_EXECUTE=1 \
    OLLAMA_MODEL=qwen2.5-coder:7b \
    PORT=7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s CMD curl -s -o /dev/null http://localhost:${PORT:-7860}/ || exit 1
CMD ["python", "app.py"]
