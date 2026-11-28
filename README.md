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

Generate coding challenges for a codebase you choose, and create visual-understanding
tasks from synthetic charts.

## Coding challenges for your codebase

1. Provide either a source ZIP (up to 100 KB and 50 source files) or a GitHub repository
   URL. For GitHub, you can select a branch, tag, or commit; leaving it blank uses the
   default branch. Public repositories need no GitHub token. A token can be supplied for
   private repositories and is used only to fetch the repository from GitHub.
2. Describe the feature you want to add.
3. Choose a model provider:
   - **Google AI Studio:** enter an API key from <https://aistudio.google.com/apikey>.
     Gemini's free tier is subject to Google's current limits.
   - **Hugging Face Inference Providers:** enter a fine-grained token with
     `Make calls to Inference Providers` permission and select an available open-weight
     model. Create a token at
     <https://huggingface.co/settings/tokens/new?ownUserPermissions=inference.serverless.write&tokenType=fineGrained>.
     Provider usage may be billed; it is not guaranteed to be free.
4. Confirm before source files are sent to the selected inference provider.
5. Review the generated task requirements, reference patch, tests, and static audit.

The app checks Python syntax and that tests mention each acceptance criterion. It does
not execute repository or generated code. Run the generated tests in a trusted, isolated
environment before using the challenge to score a model. GitHub repositories are limited
to a 5 MB download and the same 100 KB/50-source-file input limits. Hugging Face model
availability and pricing depend on the selected inference provider.

## Visual tasks

Generate seeded bar charts and questions about values, rankings, and comparisons. The
answer key is computed from the chart data, and the same seed recreates the same task.
Visual tasks run locally in the app without an API key.

## Run locally

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860/`.

## Publish a free Hugging Face Space

1. Create a public Gradio Space at <https://huggingface.co/new-space>.
2. Upload this repository's files to the Space, or connect the repository in its settings.
3. Hugging Face builds the app from this README's Space metadata and `requirements.txt`.
4. Open the Space URL shown on its page to share the live app.

The public Space URL is assigned when you create the Space. Publishing requires signing in
to Hugging Face; this project does not contain hosting credentials.
