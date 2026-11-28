import json
import os
import gradio as gr
from veriforge.engine import PROVIDER_PRESETS, run_cycle


def execute_veriforge(provider: str, api_key: str, model_override: str):
    key = api_key.strip() or None
    model = model_override.strip() or None
    result = run_cycle(provider=provider, api_key=key, model=model, output_dir="artifacts")
    return (
        json.dumps(result["faithfulness_audit"], indent=2),
        json.dumps(result["task_spec"], indent=2),
        json.dumps(result["solution_patch"], indent=2),
        json.dumps(result["test_patch"], indent=2),
        "artifacts/sft_train.jsonl",
        "artifacts/dpo_train.jsonl",
    )


with gr.Blocks(title="VeriForge — 100%-Faithful Coding Task Factory") as demo:
    gr.Markdown(
        "# VeriForge: Zero-Cost Coding Task Factory & Agent Self-Training Engine\n"
        "Generates coding challenges, enforces **100% AST Symbol Grounding & Criteria Traceability** "
        "(`T=0.20` Architect, `T=0.00` QA/SWE), and harvests **SFT + DPO** datasets for Unsloth fine-tuning."
    )
    with gr.Row():
        provider_dd = gr.Dropdown(
            choices=list(PROVIDER_PRESETS.keys()),
            value="google_ai_studio",
            label="Free Inference Provider",
        )
        api_key_tb = gr.Textbox(
            type="password",
            placeholder="Optional: Paste free GEMINI_API_KEY / GROQ_API_KEY (leave blank for offline deterministic demo)",
            label="Free API Key",
        )
        model_tb = gr.Textbox(
            placeholder="Optional model override (e.g., gemini-2.5-flash, openai/gpt-oss-120b, qwen2.5-coder:7b)",
            label="Model ID",
        )

    run_btn = gr.Button("Generate, Verify (100% Faithfulness) & Harvest Training Data", variant="primary")

    with gr.Row():
        audit_out = gr.Code(language="json", label="Faithfulness & Mutation Audit (Must Equal 1.0)")
        spec_out = gr.Code(language="json", label="Generated Task Specification")

    with gr.Row():
        sol_out = gr.Code(language="json", label="Verified Reference Patch (T=0.00)")
        test_out = gr.Code(language="json", label="1:1 Criteria-Grounded Tests (T=0.00)")

    with gr.Row():
        sft_file = gr.File(label="Download SFT Dataset (sft_train.jsonl)")
        dpo_file = gr.File(label="Download DPO Preference Dataset (dpo_train.jsonl)")

    run_btn.click(
        fn=execute_veriforge,
        inputs=[provider_dd, api_key_tb, model_tb],
        outputs=[audit_out, spec_out, sol_out, test_out, sft_file, dpo_file],
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7862")), share=os.getenv("GRADIO_SHARE", "false").lower() == "true")
