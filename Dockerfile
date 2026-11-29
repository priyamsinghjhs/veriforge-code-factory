# Slim image: the app only. Model calls go to a hosted API (Google AI Studio / Groq / Hugging Face),
# so no model server, GPU or big RAM is needed. Works on Render, Fly, Cloud Run, anything.
FROM python:3.11-slim

# util-linux provides `unshare`, which the test sandbox uses to drop network access when allowed.
RUN apt-get update && apt-get install -y --no-install-recommends util-linux curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd -m -s /bin/bash forge

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN chown -R forge:forge /app

USER forge
ENV VERIFORGE_EXECUTE=1 \
    LLM_TIMEOUT=300 \
    PORT=7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s CMD curl -s -o /dev/null http://localhost:${PORT:-7860}/ || exit 1
CMD ["python", "app.py"]
