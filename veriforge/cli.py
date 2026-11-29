"""Command-line entry point for exporting auditable coding-task bundles."""
import argparse
import json
import os
import sys
from pathlib import Path

from veriforge.engine import ProviderError, default_provider
from veriforge.factory import run_code_challenge


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate a validated VeriForge task bundle.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", help="Path to a source ZIP archive")
    source.add_argument("--repo", help="GitHub repository URL")
    parser.add_argument("--feature", required=True, help="Feature or behaviour to turn into a task")
    parser.add_argument("--ref", default="", help="Optional branch, tag, or commit for --repo")
    parser.add_argument("--github-token", default="", help="Optional token for a private GitHub repository")
    parser.add_argument("--provider", default=default_provider(),
                        help="google_ai_studio | groq | huggingface_inference | ollama | openai_compatible "
                             "(default: first one configured on this machine)")
    parser.add_argument("--base-url", default="",
                        help="Server URL for ollama / openai_compatible (overrides OLLAMA_HOST / LLM_BASE_URL)")
    parser.add_argument("--model", default="", help="Provider-specific model override")
    parser.add_argument("--api-key", default="", help="API key for hosted providers")
    parser.add_argument("--share-source", action="store_true", help="Allow source to be sent to a hosted provider")
    parser.add_argument("--output", default="tasks", help="Directory for content-addressed task bundles")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # The CLI runs as the operator on their own machine, so localhost / LAN model servers are fine.
    # (The web UI keeps the SSRF guard on, because on a public URL the visitor is not the operator.)
    os.environ.setdefault("VERIFORGE_ALLOW_PRIVATE_LLM_URLS", "1")
    try:
        result = run_code_challenge(
            args.archive,
            args.feature,
            args.api_key,
            model=args.model,
            consent_to_send_source=args.share_source,
            repository_url=args.repo or "",
            revision=args.ref,
            github_token=args.github_token,
            provider=args.provider,
            output_dir=Path(args.output),
            base_url=args.base_url,
        )
    except ProviderError as exc:
        print(json.dumps({"error": str(exc), "kind": exc.kind, "provider": args.provider}, indent=2),
              file=sys.stderr)
        return 3
    print(json.dumps({
        "task_id": result["task_spec"]["task_id"],
        "status": result["audit"]["status"],
        "bundle_path": result.get("bundle_path"),
        "audit": result["audit"],
    }, indent=2))
    return 0 if result["audit"]["status"] in {"VERIFIED", "STATIC_CHECKS_PASSED"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
