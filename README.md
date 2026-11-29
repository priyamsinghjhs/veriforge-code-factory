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
