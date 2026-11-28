import json
import os
import urllib.error

import gradio as gr

from veriforge.factory import run_code_challenge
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
):
    provider_name = (
        "Google AI Studio"
        if provider == "google_ai_studio"
        else "Hugging Face Inference Providers"
    )
    try:
        result = run_code_challenge(
            source_archive,
            feature_request,
            api_key,
            model=model,
            consent_to_send_source=consent_to_send_source,
            repository_url=repository_url,
            revision=revision,
            github_token=github_token,
            provider=provider,
        )
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except urllib.error.HTTPError as exc:
        raise gr.Error(
            f"{provider_name} returned HTTP {exc.code}. Check the API key/token, model, and quota."
        ) from exc
    except urllib.error.URLError as exc:
        raise gr.Error(f"Could not reach {provider_name}. Check your internet connection.") from exc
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
    if provider == "huggingface_inference":
        return (
            "Use a Hugging Face token with **Make calls to Inference Providers** permission. "
            "The default is `deepseek-ai/DeepSeek-V4.1-Flash:fastest`; you can override it "
            "with another supported open-weight model. Hugging Face routes requests to the "
            "selected inference provider; usage may be billed. "
            "[Create a token](https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained)."
        )
    return (
        "Use a Google AI Studio API key. The default model is `gemini-2.5-flash`. "
        "Google offers a free tier subject to its current limits. "
        "[Get a key](https://aistudio.google.com/apikey)."
    )


with gr.Blocks(title="VeriForge | Coding & Visual Task Factory") as demo:
    gr.Markdown(
        "# VeriForge: Coding & Visual Task Factory\n"
        "Create coding challenges with reference solutions for your codebase, or generate "
        "synthetic charts with known answers to evaluate visual understanding. "
        "Visual tasks run offline; coding tasks can use Google AI Studio or Hugging Face."
    )

    with gr.Tab("Coding challenges"):
        gr.Markdown(
            "Upload a source ZIP or connect a GitHub repository, then describe any feature "
            "you want to add. The factory creates requirements, acceptance tests, and a "
            "reference patch. No repository or generated code is executed by this app."
        )
        code_provider = gr.Dropdown(
            choices=[
                ("Google AI Studio (Gemini; free tier)", "google_ai_studio"),
                ("Hugging Face Inference Providers (open-weight models)", "huggingface_inference"),
            ],
            value="google_ai_studio",
            label="Coding-task model provider",
        )
        provider_info = gr.Markdown(provider_description("google_ai_studio"))
        provider_credential = gr.Textbox(
            type="password",
            label="Selected provider API key / token",
            placeholder="Enter the key or token for the selected provider",
        )
        code_provider.change(
            fn=provider_description,
            inputs=code_provider,
            outputs=provider_info,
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
            code_model = gr.Textbox(
                value="",
                label="Model ID override (optional)",
                placeholder="Leave blank to use the selected provider's default",
            )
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
            ],
            outputs=[code_spec, code_audit, code_solution, code_tests],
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

    gr.Markdown(
        "Your source is sent to the selected inference provider only after you provide its "
        "key/token and consent. "
        "A GitHub token, if provided, is used only for GitHub downloads. The app never "
        "executes uploaded source, generated patches, or generated tests."
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        max_file_size="5mb",
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )
