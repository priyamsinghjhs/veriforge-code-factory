# VeriForge: Coding Task Factory

Give it a codebase (ZIP or GitHub URL) and a feature request. It produces **requirements, acceptance
tests and a reference patch**, then **runs them in a sandbox** to check that the tests fail without the
patch, pass with it (3 repeated runs), keep existing tests green, and catch deliberate bugs (mutations).

## How it works (agentic, large-repo ready)

User provides only:
1. A feature description
2. A model choice from the dropdown (free open-source via Ollama preferred)

Agents + LangGraph then:
- Build a file tree / summary of even large repositories
- Generate requirements, tests and a reference patch
- Optionally verify in a sandbox

```
START -> architect -> qa_author -> ref_swe -> check -> execute -> finalize -> END
                                                 |        |  ^
                                                 |        v  |
                                                 |       repair   (up to VERIFORGE_REPAIR_ROUNDS)
                                                 +--> finalize    (non-Python repo, or execution off)
```

* `veriforge/orchestrator.py`: the pipeline as a **LangGraph** state graph (per-node timings in the audit).
* `veriforge/llm.py`: model calls through **LangChain** (`ChatOllama` for a self-hosted open-source model, `ChatOpenAI` for hosted APIs). It asks the
  provider which models are available and picks a working one, so stale model IDs do not break it.
* `veriforge/orchestrator.py`: the whole pipeline is a **LangGraph** state graph.
* `veriforge/validator.py` + `veriforge/sandbox.py`: execution, repeatability and mutation checks.
* `veriforge/factory.py`: reading the repo (ZIP / GitHub), safety checks, bundle output.

## Large repositories

Source ZIPs up to 10 MB / 500 files are accepted. The pipeline uses a `RepoExplorer` so models see a file tree and can work without loading the entire codebase into the prompt.

## Models

### Open-source model on Render compute (recommended for full control, no API key)

Use the all-in-one Docker image that runs both the app and Ollama. Render is CPU-only; choose a plan with enough RAM for the model:

| Plan (approx RAM) | Suggested model | Notes |
|---|---|---|
| standard (~2 GB) | `qwen2.5-coder:1.5b` | Cheapest that works; weak but fine for testing |
| pro (~4 GB) | `qwen2.5-coder:3b` | Better quality |
| pro plus (~8 GB) | `qwen2.5-coder:7b` | Recommended for useful tasks |

1. Rename `render.ollama.yaml` to `render.yaml` (or point the Blueprint at it).
2. Render: **New + > Blueprint**, pick the repo. It uses `Dockerfile.ollama`.
3. Set `GRADIO_AUTH` (`user:password`). Required on a public URL.
4. Optionally override `OLLAMA_MODEL` and `OLLAMA_NUM_CTX`. A persistent disk keeps the downloaded weights.
5. Open the URL. The UI starts immediately; the model downloads in the background. Click **Run model self-test** once status is ready.

No API key is needed. LangChain `ChatOllama` talks to the local Ollama; LangGraph runs the pipeline.

### Hosted free-key providers (lighter, no model on the host)

| Provider | Key env var | Get a key |
|---|---|---|
| Google AI Studio (Gemini) | `GEMINI_API_KEY` | https://aistudio.google.com/apikey |
| Groq (open Llama / Qwen) | `GROQ_API_KEY` | https://console.groq.com/keys |
| Hugging Face | `HF_TOKEN` | https://huggingface.co/settings/tokens |

Free tiers have rate limits. Groq's per-minute token cap is low, so large repositories fit better with Gemini.

## Deploy on Render (hosted API version)

1. Push this folder to GitHub. Render: **New + > Blueprint**, pick the repo (uses the slim `Dockerfile` + `render.yaml`).
2. Set `GEMINI_API_KEY` (or `GROQ_API_KEY` with `DEFAULT_PROVIDER=groq`) and `GRADIO_AUTH` (`user:password`).
   `GRADIO_AUTH` is required on a public URL: the app runs generated test code.
3. Open the URL, click **List models for my key**, then **Run model self-test**. A ✅ means it works.

## Run locally

```bash
pip install -r requirements.txt
# Hosted:
export GEMINI_API_KEY=...        # or GROQ_API_KEY / HF_TOKEN
# Or local open-source (requires Ollama running and a model pulled):
# export DEFAULT_PROVIDER=ollama
# export OLLAMA_MODEL=qwen2.5-coder:7b
python app.py                    # http://localhost:7860
```

For a full local stack with Ollama inside Docker: `docker build -f Dockerfile.ollama -t veriforge-ollama . && docker run -p 7860:7860 veriforge-ollama`

CLI: `python -m veriforge.cli --archive repo.zip --feature "Add X" --share-source`

## Environment variables

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` / `GROQ_API_KEY` / `HF_TOKEN` | server-side keys (never shown in the UI) |
| `DEFAULT_PROVIDER` | `ollama`, `google_ai_studio`, `groq` or `huggingface_inference` (default: ollama if active, else first with a key) |
| `OLLAMA_MODEL` | model name for the local Ollama (default `qwen2.5-coder:1.5b`) |
| `OLLAMA_NUM_CTX` | context window tokens (default 8192) |
| `GRADIO_AUTH` | `user:password` login for the page |
| `VERIFORGE_EXECUTE` | `1` (default in the Docker image) runs generated tests in the sandbox |
| `VERIFORGE_REPAIR_ROUNDS` | repair attempts after a failed reference run (default 2) |
| `LLM_TIMEOUT` | seconds to wait for one model reply (default 120 hosted / 1800 local) |

## Tests

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

## Security

Generated tests execute in a resource-limited sandbox with secrets stripped from the environment. The
sandbox drops network access when the host allows it (`/health` shows `network_isolated_sandbox`);
many hosts, Render included, may not, so always set `GRADIO_AUTH`.
