# VeriForge: Coding Task Factory

Give it a codebase (ZIP or GitHub URL) and a feature request. It produces **requirements, acceptance
tests and a reference patch**, then **runs them in a sandbox** to check that the tests fail without the
patch, pass with it (3 repeated runs), keep existing tests green, and catch deliberate bugs (mutations).

## How it works

```
START -> architect -> qa_author -> ref_swe -> check -> execute -> finalize -> END
                                                 |        |  ^
                                                 |        v  |
                                                 |       repair   (up to VERIFORGE_REPAIR_ROUNDS)
                                                 +--> finalize    (non-Python repo, or execution off)
```

* `veriforge/orchestrator.py`: the pipeline as a **LangGraph** state graph (per-node timings in the audit).
* `veriforge/llm.py`: model calls through **LangChain `ChatOpenAI`** against a hosted provider. It asks the
  provider which models your key can use and picks a working one, so stale model IDs do not break it.
* `veriforge/validator.py` + `veriforge/sandbox.py`: execution, repeatability and mutation checks.
* `veriforge/factory.py`: reading the repo (ZIP / GitHub), safety checks, bundle output.

## Models (hosted, free keys)

| Provider | Key env var | Get a key |
|---|---|---|
| Google AI Studio (Gemini) | `GEMINI_API_KEY` | https://aistudio.google.com/apikey |
| Groq (open Llama / Qwen) | `GROQ_API_KEY` | https://console.groq.com/keys |
| Hugging Face | `HF_TOKEN` | https://huggingface.co/settings/tokens |

Free tiers have rate limits. Groq's per-minute token cap is low, so large repositories fit better with Gemini.

## Deploy on Render

1. Push this folder to GitHub. Render: **New + > Blueprint**, pick the repo.
2. Set `GEMINI_API_KEY` (or `GROQ_API_KEY` with `DEFAULT_PROVIDER=groq`) and `GRADIO_AUTH` (`user:password`).
   `GRADIO_AUTH` is required on a public URL: the app runs generated test code.
3. Open the URL, click **List models for my key**, then **Run model self-test**. A ✅ means it works.

## Run locally

```bash
pip install -r requirements.txt
export GEMINI_API_KEY=...        # or GROQ_API_KEY / HF_TOKEN
python app.py                    # http://localhost:7860
```

CLI: `python -m veriforge.cli --archive repo.zip --feature "Add X" --share-source`

## Environment variables

| Variable | Purpose |
|---|---|
| `GEMINI_API_KEY` / `GROQ_API_KEY` / `HF_TOKEN` | server-side keys (never shown in the UI) |
| `DEFAULT_PROVIDER` | `google_ai_studio`, `groq` or `huggingface_inference` (default: first with a key) |
| `GRADIO_AUTH` | `user:password` login for the page |
| `VERIFORGE_EXECUTE` | `1` (default in the Docker image) runs generated tests in the sandbox |
| `VERIFORGE_REPAIR_ROUNDS` | repair attempts after a failed reference run (default 2) |
| `LLM_TIMEOUT` | seconds to wait for one model reply (default 120) |

## Tests

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -t .
```

## Security

Generated tests execute in a resource-limited sandbox with secrets stripped from the environment. The
sandbox drops network access when the host allows it (`/health` shows `network_isolated_sandbox`);
many hosts, Render included, may not, so always set `GRADIO_AUTH`.
