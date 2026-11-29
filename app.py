import json
import os
import urllib.error

import gradio as gr

from veriforge.engine import (
    ProviderError,
    default_backend,
    default_model,
    default_provider,
    bundled_ollama_report,
    embedded_ollama_active,
    embedded_ollama_log_tail,
    local_model_pull_status,
    probe_provider,
    self_test_model,
)
from veriforge.factory import PROVIDER_LABELS, TASK_FOCUS_AREAS, run_code_challenge
from veriforge.novelty import pairwise_diversity
from veriforge.sandbox import execution_enabled, network_isolated
from veriforge.visual_factory import (
    VISUAL_TASK_CHOICES,
    generate_visual_task,
    verify_visual_answer,
)


def create_code_challenge(
    source_archive: str | None,
    repository_url: str,
    revision: str,
    github_token: str,
    feature_request: str,
    api_key: str,
    model: str,
    consent_to_send_source: bool,
    provider: str = "google_ai_studio",
    base_url: str = "",
):
    provider_name = PROVIDER_LABELS.get(provider, provider)
    try:
        result = run_code_challenge(
            source_archive,
            feature_request,
            api_key,
            model=model or "",
            base_url=base_url or "",
            consent_to_send_source=consent_to_send_source,
            repository_url=repository_url,
            revision=revision,
            github_token=github_token,
            provider=provider,
        )
    except ValueError as exc:  # includes ProviderError, whose message already says what to fix
        raise gr.Error(str(exc)) from exc
    except urllib.error.HTTPError as exc:
        raise gr.Error(
            f"{provider_name} returned HTTP {exc.code}. Check the API key/token, model, and quota."
        ) from exc
    except urllib.error.URLError as exc:
        raise gr.Error(f"Could not reach {provider_name}: {exc.reason}.") from exc
    except TimeoutError as exc:
        raise gr.Error(f"{provider_name} timed out. Try again in a moment.") from exc
    return (
        json.dumps(result["task_spec"], indent=2),
        json.dumps(result["audit"], indent=2),
        json.dumps(result["reference_solution"], indent=2),
        json.dumps(result["tests"], indent=2),
    )


def create_visual_task(task_type: str, seed: int | float):
    task = generate_visual_task(task_type, int(seed))
    answer_state = {key: value for key, value in task.items() if key != "image"}
    return task["image"], task["task_id"], task["question"], "", answer_state


def grade_visual_task(task: dict | None, answer: str):
    if task is None:
        return "Generate a chart first", "No task has been generated."
    correct, feedback = verify_visual_answer(task, answer)
    return ("Correct" if correct else "Try again", feedback)


def provider_description(provider: str) -> str:
    if provider == "ollama":
        return (
            "Runs an **open-source model on this server** through Ollama "
            f"(model `{default_model('ollama')}`, change it with `OLLAMA_MODEL`). No API key, no cost, "
            "and your code never leaves the machine. In the Docker image / on Render, Ollama runs "
            "inside the same container; the first start downloads the model, so the status line "
            "below says *still downloading* until it is ready."
        )
    if provider == "openai_compatible":
        return (
            "Any OpenAI-compatible server (vLLM, llama.cpp, LM Studio). Set `LLM_BASE_URL` and "
            "`LLM_MODEL` on the server, or paste a public URL into **Server URL**. This server must "
            "be able to reach it: `localhost` on a hosted deployment is the host, not your computer. "
            "No key needed unless your server requires one."
        )
    if provider == "groq":
        return (
            "Use a Groq API key (free tier, open-weight Llama / Qwen models, very fast). "
            "[Get a key](https://console.groq.com/keys). Free-tier token-per-minute limits are low, "
            "so large repositories may be rejected; Google AI Studio handles bigger inputs."
        )
    if provider == "huggingface_inference":
        return (
            "Use a Hugging Face token with **Make calls to Inference Providers** permission. "
            "Usage may be billed. "
            "[Create a token](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained)."
        )
    return (
        "Use a Google AI Studio API key (free tier, subject to Google's limits). "
        "[Get a key](https://aistudio.google.com/apikey)."
    )


def _pick_model(models: list, current: str) -> str:
    """Keep the user's choice; otherwise prefer a code-tuned model from the server's list."""
    if current:
        return current
    for name in models:
        if "coder" in name.lower() or "code" in name.lower():
            return name
    return models[0] if models else ""


def check_provider_ui(provider: str, api_key: str, base_url: str, model: str):
    """Test the selected provider and fill the model list. Never raises."""
    model = (model or "").strip()
    status = probe_provider(provider, (api_key or "").strip() or None, (base_url or "").strip() or None,
                            model or None)
    models = status["models"]
    note = ""
    if status["ok"] and models and status["model_available"] is False:
        model = _pick_model(models, "")
        note = f" Using `{model}` instead."
    elif status["ok"] and models and not model and status["model_available"]:
        model = status["model"]
    icon = "✅" if status["ok"] and status["kind"] == "ok" else ("⚠️" if status["ok"] else "❌")
    text = f"{icon} {status['message']}{note}"
    return text, gr.Dropdown(choices=models, value=model or None, allow_custom_value=True)


def self_test_ui(provider: str, api_key: str, base_url: str, model: str):
    """One real generation request. Never raises."""
    result = self_test_model(provider, (api_key or "").strip() or None, (base_url or "").strip() or None,
                             (model or "").strip() or None)
    icon = "✅" if result["ok"] else "❌"
    reply = json.dumps(result["reply"]) if result["reply"] is not None else "(no reply)"
    return (f"{icon} {result['message']}\n\nModel `{result['model']}` · {result['seconds']} s · "
            f"reply: `{reply}`")


def on_provider_change(provider: str, api_key: str, base_url: str, model: str):
    text, dropdown = check_provider_ui(provider, api_key, base_url, "")
    return provider_description(provider), text, dropdown


def create_variation_suite(archive, repository_url, revision, github_token, feature_request,
                           api_key, model, consent, provider, count, base_url=""):
    """Generate several different tasks for one codebase and report diversity."""
    count = max(1, min(int(count), len(TASK_FOCUS_AREAS)))
    specs, rows = [], []
    for i in range(count):
        try:
            result = run_code_challenge(
                archive, feature_request, api_key, model=model or "", consent_to_send_source=consent,
                repository_url=repository_url, revision=revision, github_token=github_token,
                provider=provider, focus=TASK_FOCUS_AREAS[i],
                avoid_titles=[s["title"] for s in specs], previous_specs=specs,
                base_url=base_url or "",
            )
        except ProviderError as exc:  # the model server is the problem: every task would fail
            raise gr.Error(str(exc)) from exc
        except ValueError as exc:
            if not specs and i == 0:  # bad input (no repo, no key, ...): nothing to salvage
                raise gr.Error(str(exc)) from exc
            rows.append({"focus": TASK_FOCUS_AREAS[i], "error": str(exc)})
            continue
        specs.append(result["task_spec"])
        rows.append({
            "focus": TASK_FOCUS_AREAS[i], "title": result["task_spec"]["title"],
            "status": result["audit"]["status"], "novelty": result["audit"]["novelty_vs_previous"],
            "bundle": result,
        })
    summary = {
        "tasks": count,
        "failed": sum("error" in r for r in rows),
        "verified": sum(r.get("status") == "VERIFIED" for r in rows),
        "pairwise_diversity": pairwise_diversity(specs),
    }
    return json.dumps(summary, indent=2), json.dumps(rows, indent=2)


def health() -> dict:
    """Server status. Reports which providers are configured (booleans/host names only, no secrets)."""
    return {
        "status": "ok",
        "build": "r3-embedded-ollama-diagnostics",
        "execution_enabled": execution_enabled(),
        "network_isolated_sandbox": network_isolated(),
        "default_provider": DEFAULT_PROVIDER,
        "default_local_model": default_model("ollama"),
        "local_model_download": local_model_pull_status() or "(not managed by this container)",
        "embedded_ollama": embedded_ollama_active(),
        "embedded_ollama_log_tail": embedded_ollama_log_tail() if embedded_ollama_active() else "",
        "orchestration": "langgraph",
        "llm_backend": default_backend(),
        "configured": {
            "ollama_host": os.getenv("OLLAMA_HOST") or "(unset; defaults to localhost:11434)",
            "llm_base_url_set": bool(os.getenv("LLM_BASE_URL")),
            "gemini_key_set": bool(os.getenv("GEMINI_API_KEY")),
            "hf_token_set": bool(os.getenv("HF_TOKEN")),
        },
    }


DEFAULT_PROVIDER = default_provider()


with gr.Blocks(title="VeriForge | Coding & Visual Task Factory") as demo:
    gr.Markdown(
        "# VeriForge: Coding & Visual Task Factory\n"
        "Create coding challenges with reference solutions for your codebase, or generate "
        "synthetic charts with known answers to evaluate visual understanding. "
        "Visual tasks run offline; coding tasks use the model provider you pick below (a free Google AI Studio or Groq key works on any host)."
    )

    bundled_status = gr.Markdown(bundled_ollama_report())
    bundled_refresh = gr.Button("Refresh bundled model status", size="sm", visible=embedded_ollama_active())
    bundled_refresh.click(fn=bundled_ollama_report, inputs=None, outputs=bundled_status)
    demo.load(fn=bundled_ollama_report, inputs=None, outputs=bundled_status)

    with gr.Tab("Coding challenges"):
        gr.Markdown(
            "Upload a source ZIP or connect a GitHub repository, then describe any feature "
            "you want to add. The factory creates requirements, acceptance tests, and a "
            "reference patch. Generated tests run only inside the resource-limited sandbox "
            "(see Server status for whether network isolation is active)."
        )
        code_provider = gr.Dropdown(
            choices=[(label, key) for key, label in PROVIDER_LABELS.items()],
            value=DEFAULT_PROVIDER,
            label="Coding-task model provider",
        )
        provider_info = gr.Markdown(provider_description(DEFAULT_PROVIDER))
        provider_status = gr.Markdown("Checking the selected provider...")
        provider_credential = gr.Textbox(
            type="password",
            label="API key / token (not needed for local models)",
            placeholder="Leave blank for Ollama / local servers",
        )
        server_url = gr.Textbox(
            label="Server URL (optional; Ollama / OpenAI-compatible only)",
            placeholder="https://your-tunnel.example.com  (default comes from OLLAMA_HOST / LLM_BASE_URL)",
        )
        code_archive = gr.File(
            label="Source repository ZIP (optional; up to 100 KB of source files)",
            file_types=[".zip"],
            type="filepath",
        )
        repository_url = gr.Textbox(
            label="GitHub repository URL (optional)",
            placeholder="https://github.com/owner/repository",
        )
        with gr.Row():
            revision = gr.Textbox(
                label="Branch, tag, or commit (optional)",
                placeholder="Defaults to the repository's default branch",
            )
            github_token = gr.Textbox(
                type="password",
                label="GitHub token (optional; private repositories)",
                placeholder="Used only to download from GitHub",
            )
        feature_request = gr.Textbox(
            label="Feature to implement",
            placeholder="Describe the new feature and any important behavior or constraints.",
            lines=3,
        )
        with gr.Row():
            code_model = gr.Dropdown(
                choices=[],
                value=None,
                allow_custom_value=True,
                label="Model ID (optional; type one or use Test connection to list the server's models)",
            )
            test_button = gr.Button("Test connection & list models")
        selftest_button = gr.Button("Run model self-test (one real generation)")
        selftest_result = gr.Markdown("")
        test_inputs = [code_provider, provider_credential, server_url, code_model]
        selftest_button.click(fn=self_test_ui, inputs=test_inputs, outputs=selftest_result)
        test_button.click(fn=check_provider_ui, inputs=test_inputs, outputs=[provider_status, code_model])
        code_provider.change(
            fn=on_provider_change, inputs=test_inputs,
            outputs=[provider_info, provider_status, code_model],
        )
        demo.load(fn=check_provider_ui, inputs=test_inputs, outputs=[provider_status, code_model])
        source_consent = gr.Checkbox(
            label="I consent to send the selected source files and feature request to the selected inference provider.",
            value=False,
        )
        code_button = gr.Button("Generate task, tests, and reference solution", variant="primary")
        with gr.Row():
            code_spec = gr.Code(language="json", label="Task requirements")
            code_audit = gr.Code(language="json", label="Verification results")
        with gr.Row():
            code_solution = gr.Code(language="json", label="Reference solution")
            code_tests = gr.Code(language="json", label="Acceptance tests")
        code_button.click(
            fn=create_code_challenge,
            inputs=[
                code_archive,
                repository_url,
                revision,
                github_token,
                feature_request,
                provider_credential,
                code_model,
                source_consent,
                code_provider,
                server_url,
            ],
            outputs=[code_spec, code_audit, code_solution, code_tests],
        )

    with gr.Tab("Variation suite"):
        gr.Markdown(
            "Generate several **different** tasks for the same codebase (each steered to a different "
            "focus area and told to avoid earlier ones). Reports novelty per task and pairwise diversity. "
            "Uses the repository, feature request, and provider entered on the Coding tab."
        )
        suite_count = gr.Slider(2, len(TASK_FOCUS_AREAS), value=3, step=1, label="Number of tasks")
        suite_button = gr.Button("Generate variation suite", variant="primary")
        suite_summary = gr.Code(language="json", label="Diversity summary")
        suite_tasks = gr.Code(language="json", label="Tasks with verification status")
        suite_button.click(
            fn=create_variation_suite,
            inputs=[code_archive, repository_url, revision, github_token, feature_request,
                    provider_credential, code_model, source_consent, code_provider, suite_count,
                    server_url],
            outputs=[suite_summary, suite_tasks],
        )

    with gr.Tab("Visual tasks"):
        gr.Markdown(
            "Generate a synthetic bar chart and a question with an independently computed "
            "answer. The same task type and seed always recreate the same chart and answer."
        )
        with gr.Row():
            visual_kind = gr.Dropdown(
                choices=list(VISUAL_TASK_CHOICES),
                value="Find the highest category",
                label="Visual question",
            )
            visual_seed = gr.Number(value=0, precision=0, label="Repeatable seed")
            visual_button = gr.Button("Generate chart", variant="primary")
        visual_id = gr.Textbox(label="Task ID", interactive=False)
        visual_question = gr.Textbox(label="Question", interactive=False)
        visual_image = gr.Image(type="pil", label="Synthetic chart")
        visual_state = gr.State()
        visual_answer = gr.Textbox(label="Your model's answer", placeholder="Enter an answer")
        grade_button = gr.Button("Check answer")
        grade_result = gr.Textbox(label="Evaluation", interactive=False)
        grade_feedback = gr.Textbox(label="Verified answer", interactive=False)
        visual_button.click(
            fn=create_visual_task,
            inputs=[visual_kind, visual_seed],
            outputs=[visual_image, visual_id, visual_question, grade_feedback, visual_state],
        )
        grade_button.click(
            fn=grade_visual_task,
            inputs=[visual_state, visual_answer],
            outputs=[grade_result, grade_feedback],
        )

    with gr.Accordion("Server status", open=False):
        gr.JSON(value=health, label="/health")
    gr.Markdown(
        "Source goes to a cloud provider only if you pick one, supply its key, and consent; local "
        "providers keep it on this server. Your source is sent to the selected inference provider only after you provide its "
        "key/token and consent. "
        "A GitHub token, if provided, is used only for GitHub downloads. The app never "
        "executes uploaded source outside the resource-limited, network-isolated test sandbox."
    )


def _auth():
    """GRADIO_AUTH="user:password" protects the public URL (recommended: it runs code)."""
    raw = os.getenv("GRADIO_AUTH", "")
    if ":" not in raw:
        return None
    user, password = raw.split(":", 1)
    return (user, password)


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        max_file_size="5mb",
        auth=_auth(),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )
