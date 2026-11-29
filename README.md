---
title: VeriForge Task Factory
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
python_version: "3.10"
pinned: false
---

# VeriForge Task Factory

Turns any codebase into realistic coding challenges: **requirements → acceptance tests →
reference solution → automated verification**. Runs on a **free open-source model hosted on
your own server** (Ollama, default `qwen2.5-coder:7b`), so there is no API key, no per-token
cost, and your code never leaves the machine.

## How a task is verified (by execution, not just static checks)

| Check | What it proves |
|---|---|
| Fail-to-pass | Generated tests fail on the original repo (they test something new) |
| Pass-to-pass | Existing tests still pass with the reference patch |
| Reference passes | Reference solution passes all tests, 3 runs in shuffled order |
| Mutation score | Operator mutants of **only the lines the patch changed** must be killed by the tests |
| Criteria traceability | Every `AC-n` is covered by a test; no unknown IDs |
| Novelty | Similarity to earlier tasks must be low, so batches are genuinely different |
| Repair loop | If the reference fails its own tests, the failure output goes back to the model (max 2 rounds) |

Status is `VERIFIED` or `REJECTED`; without execution enabled it stays `STATIC_CHECKS_PASSED` /
`NEEDS_REVIEW`. Python repositories are executed; other languages get static checks only.

**Sandbox** (`veriforge/sandbox.py`): throw-away directory, scrubbed environment (no secrets),
CPU/memory/file/process limits, hard timeout, and no network via `unshare -rn` when the host
allows it. `/health` and every audit report whether network isolation is active.

## Deploy on Render (hosted model API, recommended)

Render has no GPU, so a model running inside the container is slow and needs a lot of RAM. The default
`render.yaml` + `Dockerfile` run only the app and call a hosted model:

1. Push this folder to GitHub. 2. Render: **New + > Blueprint**, select the repo.
3. Set `GEMINI_API_KEY` (free: https://aistudio.google.com/apikey) and `GRADIO_AUTH` (`user:password`).
   For open-weight Llama/Qwen models instead, set `GROQ_API_KEY` (free: https://console.groq.com/keys)
   and `DEFAULT_PROVIDER=groq`. Free tiers have rate limits, and Groq's per-minute token cap is low,
   so big repositories fit better with Gemini.
4. Open the URL, pick the provider, click **Run model self-test**.

The pipeline is still LangGraph (`veriforge/orchestrator.py`) with LangChain model calls.

## Architecture: LangGraph + LangChain

```
START -> architect -> qa_author -> ref_swe -> check -> execute -> finalize -> END
                                                 |        |  ^
                                                 |        v  |
                                                 |       repair   (bounded by VERIFORGE_REPAIR_ROUNDS)
                                                 +--> finalize    (no Python repo / execution off)
```

* `veriforge/orchestrator.py` - the pipeline as a LangGraph `StateGraph`. Every node is timed;
  the per-node trace is returned in `audit.orchestration.trace`.
* `veriforge/lc_client.py` - model calls through LangChain: `ChatOllama` for Ollama (sets
  `num_ctx`, so the repository in the prompt is not silently truncated) and `ChatOpenAI` for
  Google AI Studio / Hugging Face / vLLM / llama.cpp. Errors keep the same actionable messages.
  `VERIFORGE_LLM_BACKEND=urllib` switches back to the zero-dependency client.
* The Docker image contains the app **and** Ollama (`scripts/start.sh`, `scripts/run_stack.sh`).
  The web port opens at once; the model downloads in the background and the UI says
  "still downloading" until it is ready.

## Optional: bundled Ollama (own big CPU/GPU host)

`Dockerfile.ollama` + `render.ollama.yaml` bundle Ollama into the container (see the notes below).
Not recommended on Render: no GPU, and the model needs 2-8 GB RAM.

### Render with bundled Ollama

1. Push this folder to a GitHub repo. 2. Render: **New + > Blueprint**, select the repo.
3. Enter `GRADIO_AUTH` as `user:password` when asked (required: the app runs generated code).
4. Wait for the first deploy; open the URL, then **Test connection** shows when the model is ready.

`render.yaml` provisions a Docker web service with a 10 GB persistent disk at `/data` so the model
survives restarts. **Render has no GPU, so inference is CPU-only and slow**, and RAM decides what fits:

| Plan (verify current specs on Render) | `OLLAMA_MODEL` | Notes |
|---|---|---|
| standard (2 GB) | `qwen2.5-coder:1.5b` | default; cheapest that runs, expect weak or invalid JSON at times |
| pro (4 GB) | `qwen2.5-coder:3b` | |
| pro plus (8 GB) | `qwen2.5-coder:7b` | recommended for useful tasks |

The free instance (512 MB) is too small to run any useful model. Each task makes 3+ model calls, so
on CPU expect minutes per task. `LLM_TIMEOUT` defaults to 1800 s in the image.

Security note: Render containers usually cannot create network namespaces, so the test sandbox
reports `network_isolated_sandbox=false` in `/health`. Environment secrets are still scrubbed, but
generated code could reach the in-container Ollama port. Keep `GRADIO_AUTH` set and do not put
secrets in the service's environment that you would not want a generated test to attempt to use
(cloud API keys are not passed to the sandbox).

Extra env vars: `OLLAMA_NUM_CTX` (default 8192; raise for bigger repos, costs RAM),
`VERIFORGE_EMBEDDED_OLLAMA=0` to not start Ollama (e.g. when using a cloud provider).

## Deploy with a ready-to-use URL

**Docker (recommended)**

```bash
export GRADIO_AUTH=admin:choose-a-password     # it executes code: protect public URLs
docker compose --profile public up -d --build
docker compose logs -f tunnel | grep trycloudflare   # your public https URL
```

`http://localhost:7860` works immediately; the `public` profile adds a free Cloudflare quick
tunnel. The first start pulls the model (~4.7 GB for the 7B default). Change it with
`OLLAMA_MODEL=qwen2.5-coder:3b` for small CPU-only hosts or `qwen2.5-coder:14b` on a GPU.

**Plain Linux server (no Docker)**: `bash scripts/serve.sh` installs Ollama, pulls the model,
starts the app, and prints the public URL.

For a permanent URL, point your own domain or a named Cloudflare Tunnel at port 7860. Hugging
Face Spaces' free CPU tier is too small to host the model itself; use it only with the cloud
providers below.

Other providers (optional): any local OpenAI-compatible server (vLLM, llama.cpp, LM Studio via
`LLM_BASE_URL` / `LLM_MODEL`), Google AI Studio, or Hugging Face Inference Providers.

## Choosing a model provider (and fixing "Could not reach ... server")

The app can only use a model server **that the machine running the app can reach**.
`localhost` always means *the machine the app runs on* - on Render that is the Render container,
not your laptop - so "Local Ollama" and "Local OpenAI-compatible server" fail there unless you
point them at a reachable server.

| Where the app runs | Use this provider | Set on the server |
|---|---|---|
| Render / any host without a GPU | **Google AI Studio** (free key) or **Hugging Face** | `GEMINI_API_KEY` or `HF_TOKEN`, optionally `DEFAULT_PROVIDER=google_ai_studio` |
| Docker Compose (bundled Ollama) | **Local Ollama** | already wired in `docker-compose.yml` |
| Your own machine | **Local Ollama** or **OpenAI-compatible** | nothing for Ollama on `localhost:11434`; `LLM_BASE_URL`/`LLM_MODEL` for vLLM/llama.cpp |
| Hosted app, model on your computer | **OpenAI-compatible** + a public tunnel | paste the https tunnel URL in **Server URL** |

In the UI, **Test connection & list models** checks the selected provider, shows the exact
problem (refused connection, wrong key, model not installed...) and fills the Model ID list from
the server. It also runs automatically when the page loads and when you switch provider. When the
default model is not installed, the first installed model (preferring code models) is selected.

Environment variables

| Variable | Meaning |
|---|---|
| `DEFAULT_PROVIDER` | `ollama`, `openai_compatible`, `google_ai_studio`, `huggingface_inference`. If unset, picked from what is configured (key/URL, then a reachable local Ollama, then Google AI Studio) |
| `GEMINI_API_KEY`, `HF_TOKEN` | Server-side keys; visitors then do not have to paste one (they must still tick the consent box for cloud providers) |
| `OLLAMA_HOST`, `OLLAMA_MODEL` | Ollama server (`host:port` or URL) and default model |
| `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY` | **OpenAI-compatible provider only** (they no longer leak into the other providers). `LLM_BASE_URL` may be `host:port`, `.../v1` or the full `.../v1/chat/completions` |
| `VERIFORGE_ALLOW_PRIVATE_LLM_URLS=1` | Let people type loopback/private addresses into **Server URL** (off by default on web deployments: it would let visitors probe the server's own network). Link-local/metadata addresses are always blocked. The CLI enables this for you |
| `VERIFORGE_PREFLIGHT=0` | Skip the connectivity check before generation |
| `VERIFORGE_PROBE_TIMEOUT`, `LLM_TIMEOUT` | Seconds for the connectivity check (default 8) and for a generation call (600 local / 90 hosted) |
| `GRADIO_AUTH` | `user:password`. Set this on any public URL: the app executes generated code |

`render.yaml` is an optional Render Blueprint that uses Google AI Studio.

## Using it

1. **Coding challenges**: upload a source ZIP (≤100 KB, ≤50 files) or give a GitHub URL, describe
   the feature, generate. Review the requirements, tests, reference patch and audit.
2. **Variation suite**: generates several tasks for the same repo, each steered to a different
   focus area and told to avoid the previous titles; reports novelty and pairwise diversity.
3. **Visual tasks**: seeded synthetic charts with computed answer keys (no model needed).

### Exporting task bundles

The web app returns the generated specification, tests, reference implementation, and audit. For
review, grading, or CI, use the CLI to persist the same artifacts as a content-addressed bundle:

```bash
VERIFORGE_EXECUTE=1 python -m veriforge.cli \
  --archive path/to/project.zip \
  --feature "Add discount-code validation" \
  --output tasks
```

Each bundle contains `TASK.md`, the base source state, hidden acceptance tests,
`reference.patch`, `trace.json`, `validation.json`, and content-hashed `task.json`. A bundle is
marked `validated: true` only when the execution gate passes. Use `--repo` and `--ref` instead of
`--archive` to generate from a GitHub repository; hosted model providers additionally require
`--api-key --share-source`.

## Evidence

```bash
python scripts/generate_evidence.py          # offline, no model needed
python scripts/generate_evidence.py --live   # also runs one cycle on the local model
```

Writes `evidence/EVIDENCE.md` and `evidence/evidence.json`. The offline run covers four
hand-written golden tasks (`veriforge/catalog.py`) on a shop codebase: discounts, sales tax,
stock limits, bulk pricing. It shows every task verified, identical audits across repeated runs,
negative controls (do-nothing solution fails; vacuous tests are caught), mutation scores, and
pairwise diversity. These are golden tasks; quality of *model-generated* tasks depends on the
model, which is what the audit and repair loop measure per task.

## Develop

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python app.py                                # http://127.0.0.1:7860
```
