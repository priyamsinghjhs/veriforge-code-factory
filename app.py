import json
import os

import gradio as gr

from veriforge.factory import CODE_CHALLENGE_CHOICES, run_code_challenge
from veriforge.visual_factory import (
    VISUAL_TASK_CHOICES,
    generate_visual_task,
    verify_visual_answer,
)


def create_code_challenge(challenge: str, seed: int | float):
    result = run_code_challenge(challenge, int(seed))
    return (
        json.dumps(result["task_spec"], indent=2),
        json.dumps(result["audit"], indent=2),
        json.dumps(result["reference_solution"], indent=2),
        json.dumps(result["tests"], indent=2),
    )


def create_visual_task(task_type: str, seed: int | float):
    task = generate_visual_task(task_type, int(seed))
    return task["image"], task["task_id"], task["question"], ""


def grade_visual_task(task_type: str, seed: int | float, answer: str):
    task = generate_visual_task(task_type, int(seed))
    correct, feedback = verify_visual_answer(task, answer)
    return ("Correct" if correct else "Try again", feedback)


with gr.Blocks(title="VeriForge | Coding & Visual Task Factory") as demo:
    gr.Markdown(
        "# VeriForge: Coding & Visual Task Factory\n"
        "Create repeatable coding challenges with tested reference solutions, or generate "
        "synthetic charts with known answers to evaluate visual understanding. "
        "Both factories work without an API key."
    )

    with gr.Tab("Coding challenges"):
        gr.Markdown(
            "Choose a bundled shopping-cart codebase challenge. The reference patch and "
            "acceptance-criteria tests run against the fixture, including repeatability checks."
        )
        with gr.Row():
            code_kind = gr.Dropdown(
                choices=list(CODE_CHALLENGE_CHOICES),
                value="Pick from seed",
                label="Challenge",
            )
            code_seed = gr.Number(value=0, precision=0, label="Repeatable seed")
            code_button = gr.Button("Generate and verify", variant="primary")
        with gr.Row():
            code_spec = gr.Code(language="json", label="Task requirements")
            code_audit = gr.Code(language="json", label="Verification results")
        with gr.Row():
            code_solution = gr.Code(language="json", label="Reference solution")
            code_tests = gr.Code(language="json", label="Acceptance tests")
        code_button.click(
            fn=create_code_challenge,
            inputs=[code_kind, code_seed],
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
        visual_answer = gr.Textbox(label="Your model's answer", placeholder="Enter an answer")
        grade_button = gr.Button("Check answer")
        grade_result = gr.Textbox(label="Evaluation", interactive=False)
        grade_feedback = gr.Textbox(label="Verified answer", interactive=False)
        visual_button.click(
            fn=create_visual_task,
            inputs=[visual_kind, visual_seed],
            outputs=[visual_image, visual_id, visual_question, grade_feedback],
        )
        grade_button.click(
            fn=grade_visual_task,
            inputs=[visual_kind, visual_seed, visual_answer],
            outputs=[grade_result, grade_feedback],
        )

    gr.Markdown(
        "Coding challenges use a bundled sample repository; visual tasks use locally "
        "generated charts. No submitted code or external model API is executed."
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7862")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true",
    )
