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

An interactive factory for repeatable coding and visual-understanding evaluation tasks.

## Coding challenges

Choose from three bundled shopping-cart challenges, or use a seed to select one repeatably.
Each task includes requirements, a reference patch, acceptance tests, and an audit that
checks test grounding, fail-to-pass behavior, repeatability, and mutation results. The
sample repository and challenge solutions are bundled in `veriforge/factory.py`.

## Visual tasks

Generate synthetic bar charts and ask questions about category rankings, comparisons, or
values. Each chart is generated from a seed, and its answer is computed independently from
the chart data. Submit an answer to see the automatic evaluation and answer key.

Both features run without an API key or GPU. The app does not execute user-submitted code.

## Run locally

```bash
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7862/`.

## Publish a free Hugging Face Space

1. Create a public Gradio Space at <https://huggingface.co/new-space>.
2. Upload this repository's files to the Space, or connect the repository in the Space's
   settings.
3. Hugging Face builds the app from this README's Space metadata and `requirements.txt`.
4. Open the Space URL shown on its page to share the live app.

The public Space URL is assigned by Hugging Face when you create the Space. Publishing
requires signing in to a Hugging Face account; this repository does not contain hosting
credentials.
