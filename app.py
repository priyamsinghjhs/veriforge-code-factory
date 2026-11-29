"""VeriForge: turn a feature request for your codebase into requirements, tests and a verified reference patch.

One page. The model is a hosted API (Google AI Studio, Groq or Hugging Face), so nothing heavy runs here.
"""
import json
import os

import gradio as gr

from veriforge.factory import run_code_challenge
from veriforge.llm import (
    PROVIDER_LABELS,
    PROVIDERS,
    LLMClient,
    LLMError,
    default_provider,
    pick_model,
    self_test,
    server_key,
)
from veriforge.sandbox import execution_enabled, network_isolated

BUILD = "v4-hosted-only"
DEFAULT_PROVIDER = default_provider()


def key_status(provider: str, api_key: str = "") -> str:
    """Say plainly whether this provider has a key and where it comes from."""
    cfg = PROVIDERS[provider]
    if (api_key or "").strip():
        source = "the key you pasted"
    elif server_key(provider):
        source = f"the `{cfg['env_key']}` secret on the server"
    else:
        return (f"❌ **No API key for {cfg['label']}.** Paste one below, or set `{cfg['env_key']}` in the "
                f"server's environment. Free key: [{cfg['key_url']}]({cfg['key_url']}).")
    return f"✅ **{cfg['label']}**: using {source}. Click **Run model self-test** to confirm it works."


def on_provider_change(provider: str, api_key: str):
    return key_status(provider, api_key), gr.update(choices=[], value=None), ""


def list_models_ui(provider: str, api_key: str):
    """Ask the provider which models this key can use and pre-select a good one. Never raises."""
    try:
        client = LLMClient(provider, api_key)
        names = client.list_models()
    except LLMError as exc:
        return f"❌ {exc}", gr.update()
    if not names:
        return "⚠️ The provider returned no models for this key.", gr.update()
    best = pick_model(provider, names) or names[0]
    return (f"✅ {len(names)} models available. Selected `{best}`.",
            gr.update(choices=names, value=best))


def self_test_ui(provider: str, api_key: str, model: str) -> str:
    result = self_test(provider, api_key, model or "")
    icon = "✅" if result["ok"] else "❌"
    reply = json.dumps(result["reply"]) if result["reply"] is not None else "(no reply)"
    return (f"{icon} {result['message']}\n\nModel `{result['model']}` · {result['seconds']} s · reply: `{reply}`")


def generate(source_archive, repository_url, revision, github_token, feature_request,
             provider, api_key, model, consent):
    try:
        result = run_code_challenge(
            source_archive,
            feature_request,
            api_key,
            model=model or "",
            consent_to_send_source=bool(consent),
            repository_url=repository_url or "",
            revision=revision or "",
            github_token=github_token or "",
            provider=provider,
        )
    except ValueError as exc:  # includes LLMError: the message already says what to fix
        raise gr.Error(str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - show the real reason instead of a blank "Error"
        raise gr.Error(f"Unexpected error: {type(exc).__name__}: {exc}") from exc
    audit = result["audit"]
    steps = " → ".join(f"{s['node']} ({s['seconds']}s)" for s in audit.get("orchestration", {}).get("trace", []))
    headline = f"**Status: {audit['status']}**" + (f"\n\nPipeline: {steps}" if steps else "")
    return (
        headline,
        json.dumps(result["task_spec"], indent=2),
        json.dumps(result["tests"], indent=2),
        json.dumps(result["reference_solution"], indent=2),
        json.dumps(audit, indent=2),
    )


def health() -> dict:
    """Server status. Booleans only, never secrets."""
    return {
        "status": "ok",
        "build": BUILD,
        "default_provider": DEFAULT_PROVIDER,
        "keys_on_server": {name: bool(server_key(name)) for name in PROVIDERS},
        "execution_enabled": execution_enabled(),
        "network_isolated_sandbox": network_isolated(),
        "orchestration": "langgraph",
    }


with gr.Blocks(title="VeriForge | Coding Task Factory") as demo:
    gr.Markdown(
        "# VeriForge: Coding Task Factory\n"
        "Upload a codebase (or give a GitHub URL) and describe a feature. VeriForge writes the "
        "requirements, acceptance tests and a reference patch, then **runs them in a sandbox** to verify them."
    )

    gr.Markdown("### 1. Model")
    provider = gr.Dropdown(
        choices=[(label, key) for key, label in PROVIDER_LABELS.items()],
        value=DEFAULT_PROVIDER,
        label="Model provider",
    )
    provider_status = gr.Markdown(key_status(DEFAULT_PROVIDER))
    api_key = gr.Textbox(
        type="password",
        label="API key (optional if the server already has one)",
        placeholder="Paste a free key from the provider",
    )
    with gr.Row():
        model = gr.Dropdown(
            choices=[], value=None, allow_custom_value=True,
            label="Model (leave empty to auto-select one that works with your key)",
        )
        list_button = gr.Button("List models for my key")
    models_status = gr.Markdown("")
    selftest_button = gr.Button("Run model self-test (one real generation)")
    selftest_result = gr.Markdown("")

    gr.Markdown("### 2. Your code")
    source_archive = gr.File(label="Source ZIP (up to 100 KB of source files)", file_types=[".zip"], type="filepath")
    repository_url = gr.Textbox(label="…or a GitHub repository URL", placeholder="https://github.com/owner/repository")
    with gr.Row():
        revision = gr.Textbox(label="Branch, tag or commit (optional)")
        github_token = gr.Textbox(type="password", label="GitHub token (optional, private repos)")

    gr.Markdown("### 3. Feature")
    feature_request = gr.Textbox(
        label="Feature to implement", lines=3,
        placeholder="Describe the new feature and any important behaviour or constraints.",
    )
    consent = gr.Checkbox(
        label="I consent to send the selected source files and feature request to the selected model provider.",
        value=False,
    )
    generate_button = gr.Button("Generate task, tests and reference solution", variant="primary")

    status = gr.Markdown("")
    with gr.Row():
        out_spec = gr.Code(language="json", label="Task requirements")
        out_audit = gr.Code(language="json", label="Verification results")
    with gr.Row():
        out_tests = gr.Code(language="json", label="Acceptance tests")
        out_solution = gr.Code(language="json", label="Reference solution")

    provider.change(on_provider_change, [provider, api_key], [provider_status, model, models_status])
    api_key.change(key_status, [provider, api_key], provider_status)
    list_button.click(list_models_ui, [provider, api_key], [models_status, model])
    selftest_button.click(self_test_ui, [provider, api_key, model], selftest_result)
    generate_button.click(
        generate,
        [source_archive, repository_url, revision, github_token, feature_request, provider, api_key, model, consent],
        [status, out_spec, out_tests, out_solution, out_audit],
    )

    with gr.Accordion("Server status", open=False):
        gr.JSON(value=health, label="/health")
    gr.Markdown(
        "Your source is sent to the selected provider only after you give a key and consent. "
        "Generated tests run only in a resource-limited sandbox (network-isolated when the host allows it)."
    )


def _auth():
    """GRADIO_AUTH="user:password" protects the public URL (recommended: the app runs generated code)."""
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
