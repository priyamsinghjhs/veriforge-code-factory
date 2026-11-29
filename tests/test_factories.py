import io
import json
import tempfile
import unittest
import urllib.error
import zipfile
from pathlib import Path
from unittest.mock import patch

import gradio as gr

from app import create_code_challenge
from veriforge.factory import read_codebase, read_github_codebase, run_code_challenge
from veriforge.visual_factory import VISUAL_TASK_CHOICES, generate_visual_task, verify_visual_answer


class FakeClient:
    def __init__(self, *, omit_criterion=False, invalid_python=False, unsafe_path=False):
        self.calls = 0
        self.model = "mock-model"
        self.omit_criterion = omit_criterion
        self.invalid_python = invalid_python
        self.unsafe_path = unsafe_path

    def complete_json(self, role, *_):
        self.calls += 1
        if role == "architect":
            return {
                "task_id": "TASK-1",
                "title": "Add a feature",
                "category": "application",
                "problem_statement": "Add the requested capability.",
                "target_modules": "src/app.py",
                "acceptance_criteria": [
                    {"cid": "AC-1", "description": "The feature returns the expected value."}
                ],
            }
        if role == "qa_author":
            marker = "" if self.omit_criterion else "# AC-1\n"
            return {"files": {"tests/test_feature.py": f"{marker}def test_feature():\n    assert True\n"}}
        implementation = "def add_feature():\n    return 1\n"
        if self.invalid_python:
            implementation = "def add_feature(:\n"
        path = "../outside.py" if self.unsafe_path else "src/app.py"
        return {"files": {path: implementation}}


class CodebaseArchiveTests(unittest.TestCase):
    def test_reads_only_supported_source_files(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "project.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("src/app.py", "def existing_feature():\n    return 1\n")
                archive.writestr("README.md", "Not sent as source context")
                archive.writestr("node_modules/pkg/index.js", "ignored")
            self.assertEqual(
                read_codebase(str(archive_path)),
                {"src/app.py": "def existing_feature():\n    return 1\n"},
            )

    def test_rejects_archive_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "unsafe.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("../outside.py", "print('not extracted')")
            with self.assertRaisesRegex(ValueError, "Unsafe file path"):
                read_codebase(str(archive_path))

    def test_rejects_source_archives_over_size_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "large.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("large.py", "x" * 100_001)
            with self.assertRaisesRegex(ValueError, "too large"):
                read_codebase(str(archive_path))

    def test_reads_github_default_branch_and_uses_token_only_for_github(self):
        repository_archive = io.BytesIO()
        with zipfile.ZipFile(repository_archive, "w") as archive:
            archive.writestr("owner-project-commit/", "")
            archive.writestr("owner-project-commit/src/app.py", "def existing_feature():\n    return 1\n")

        class FakeResponse:
            def __init__(self, content):
                self.content = content

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return None

            def read(self, _limit):
                return self.content

        requests = []

        def fake_urlopen(request, timeout):
            requests.append(request)
            if len(requests) == 1:
                return FakeResponse(json.dumps({"default_branch": "main"}).encode("utf-8"))
            return FakeResponse(repository_archive.getvalue())

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            files = read_github_codebase(
                "https://github.com/owner/project.git",
                access_token="github-token",
            )

        self.assertIn("src/app.py", files)
        self.assertEqual(len(requests), 2)
        self.assertTrue(requests[1].full_url.endswith("/zipball/main"))
        self.assertEqual(requests[0].get_header("Authorization"), "Bearer github-token")
        self.assertEqual(requests[1].get_header("Authorization"), "Bearer github-token")

    def test_rejects_non_github_repository_urls(self):
        with self.assertRaisesRegex(ValueError, "GitHub repository URL"):
            read_github_codebase("https://example.com/owner/project")


class GenericChallengeTests(unittest.TestCase):
    def _create_archive(self, directory):
        archive_path = Path(directory) / "project.zip"
        with zipfile.ZipFile(archive_path, "w") as archive:
            archive.writestr("src/app.py", "def existing_feature():\n    return 1\n")
        return str(archive_path)

    def test_generates_generic_feature_artifacts_and_static_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_client = FakeClient()
            with patch("veriforge.factory.FreeTierLLMClient", return_value=fake_client):
                result = run_code_challenge(
                    self._create_archive(directory),
                    "Add a feature that formats a greeting.",
                    "test-key",
                    consent_to_send_source=True,
                )
            self.assertEqual(fake_client.calls, 3)
            self.assertEqual(result["task_spec"]["title"], "Add a feature")
            self.assertEqual(result["audit"]["status"], "STATIC_CHECKS_PASSED")
            self.assertFalse(result["audit"]["automatically_executed"])
            self.assertEqual(result["audit"]["criteria_coverage"]["covered"], ["AC-1"])
            self.assertIn("src/app.py", result["reference_solution"])

    def test_selects_huggingface_model_and_default(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_client = FakeClient()
            fake_client.model = "deepseek-ai/DeepSeek-V4.1-Flash:fastest"
            with patch(
                "veriforge.factory.FreeTierLLMClient",
                return_value=fake_client,
            ) as client_factory:
                result = run_code_challenge(
                    self._create_archive(directory),
                    "Add a feature.",
                    "hf_test_token",
                    model="",
                    consent_to_send_source=True,
                    provider="huggingface_inference",
                )
            self.assertEqual(client_factory.call_args.kwargs["provider"], "huggingface_inference")
            self.assertEqual(client_factory.call_args.kwargs["api_key"], "hf_test_token")
            self.assertEqual(result["audit"]["provider"], "huggingface_inference")
            self.assertEqual(
                result["audit"]["model"],
                "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
            )

    def test_rejects_unknown_inference_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unsupported coding-task provider"):
                run_code_challenge(
                    self._create_archive(directory),
                    "Add a feature.",
                    "key",
                    consent_to_send_source=True,
                    provider="unknown",
                )

    def test_missing_criterion_coverage_needs_review(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_client = FakeClient(omit_criterion=True)
            with patch("veriforge.factory.FreeTierLLMClient", return_value=fake_client):
                result = run_code_challenge(
                    self._create_archive(directory),
                    "Add a feature.",
                    "test-key",
                    consent_to_send_source=True,
                )
            self.assertEqual(result["audit"]["status"], "NEEDS_REVIEW")
            self.assertEqual(result["audit"]["criteria_coverage"]["missing"], ["AC-1"])

    def test_python_syntax_errors_are_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_client = FakeClient(invalid_python=True)
            with patch("veriforge.factory.FreeTierLLMClient", return_value=fake_client):
                result = run_code_challenge(
                    self._create_archive(directory),
                    "Add a feature.",
                    "test-key",
                    consent_to_send_source=True,
                )
            self.assertEqual(result["audit"]["status"], "NEEDS_REVIEW")
            self.assertTrue(result["audit"]["python_syntax_diagnostics"])

    def test_rejects_unsafe_paths_in_generated_patches(self):
        with tempfile.TemporaryDirectory() as directory:
            fake_client = FakeClient(unsafe_path=True)
            with patch("veriforge.factory.FreeTierLLMClient", return_value=fake_client):
                with self.assertRaisesRegex(ValueError, "Unsafe file path"):
                    run_code_challenge(
                        self._create_archive(directory),
                        "Add a feature.",
                        "test-key",
                        consent_to_send_source=True,
                    )

    def test_requires_source_sharing_consent_and_api_key(self):
        with tempfile.TemporaryDirectory() as directory:
            archive_path = self._create_archive(directory)
            with self.assertRaisesRegex(ValueError, "API key"):
                run_code_challenge(
                    archive_path,
                    "Add a feature.",
                    "",
                    consent_to_send_source=True,
                )
            with self.assertRaisesRegex(ValueError, "Confirm"):
                run_code_challenge(
                    archive_path,
                    "Add a feature.",
                    "test-key",
                    consent_to_send_source=False,
                )


class CodingFormErrorTests(unittest.TestCase):
    def test_missing_api_key_is_shown_as_a_gradio_error(self):
        with self.assertRaises(gr.Error) as raised:
            create_code_challenge(None, "", "", "", "Add a feature", "", "gemini-2.5-flash", True)
        self.assertIn("Google AI Studio API key", str(raised.exception))

    def test_missing_repository_is_shown_as_a_gradio_error(self):
        with self.assertRaises(gr.Error) as raised:
            create_code_challenge(None, "", "", "", "Add a feature", "key", "gemini-2.5-flash", True)
        self.assertIn("either a ZIP upload or a GitHub repository", str(raised.exception))

    def test_provider_http_errors_include_actionable_guidance(self):
        provider_error = urllib.error.HTTPError(
            "https://generativelanguage.googleapis.com/",
            401,
            "Unauthorized",
            None,
            None,
        )
        with patch("app.run_code_challenge", side_effect=provider_error):
            with self.assertRaises(gr.Error) as raised:
                create_code_challenge(
                    None,
                    "https://github.com/owner/project",
                    "",
                    "",
                    "Add a feature",
                    "bad-key",
                    "gemini-2.5-flash",
                    True,
                )
        self.assertIn("HTTP 401", str(raised.exception))
        self.assertIn("API key", str(raised.exception))


class ProviderUiTests(unittest.TestCase):
    def test_unreachable_provider_error_is_shown_verbatim_not_as_internet_trouble(self):
        from veriforge.engine import ProviderError

        message = "Could not connect to Local OpenAI-compatible server at http://localhost:8000: refused."
        with patch("app.run_code_challenge", side_effect=ProviderError(message, kind="unreachable")):
            with self.assertRaises(gr.Error) as raised:
                create_code_challenge(
                    None, "https://github.com/o/r", "", "", "Add a feature", "", "", True,
                    "openai_compatible",
                )
        self.assertIn("localhost:8000", str(raised.exception))
        self.assertNotIn("internet connection", str(raised.exception))

    def test_blank_model_from_the_dropdown_is_accepted(self):
        with patch("app.run_code_challenge", side_effect=ValueError("stop")) as run:
            with self.assertRaises(gr.Error):
                create_code_challenge(None, "", "", "", "Add a feature", "", None, True, "ollama")
        self.assertEqual(run.call_args.kwargs["model"], "")

    def test_check_provider_ui_reports_failure_without_raising(self):
        from app import check_provider_ui

        status = {"ok": False, "kind": "unreachable", "message": "refused", "models": [],
                  "model_available": None, "model": "m", "url": "u"}
        with patch("app.probe_provider", return_value=status):
            text, _dropdown = check_provider_ui("ollama", "", "", "")
        self.assertTrue(text.startswith("\u274c"))
        self.assertIn("refused", text)

    def test_check_provider_ui_selects_an_installed_model_when_default_is_missing(self):
        from app import check_provider_ui

        status = {"ok": True, "kind": "model_not_found", "message": "Connected, model missing.",
                  "models": ["llama3:latest", "qwen2.5-coder:3b"], "model_available": False,
                  "model": "qwen2.5-coder:7b", "url": "u"}
        with patch("app.probe_provider", return_value=status):
            text, _dropdown = check_provider_ui("openai_compatible", "", "", "")
        self.assertIn("qwen2.5-coder:3b", text)


class VisualTaskTests(unittest.TestCase):
    def test_seed_recreates_chart_and_independently_computed_answer(self):
        first = generate_visual_task(VISUAL_TASK_CHOICES[0], 91)
        second = generate_visual_task(VISUAL_TASK_CHOICES[0], 91)
        self.assertEqual(first["values"], second["values"])
        self.assertEqual(first["answer"], second["answer"])
        self.assertEqual(first["image"].tobytes(), second["image"].tobytes())
        self.assertEqual(first["answer"], max(first["values"], key=first["values"].get))

    def test_different_seeds_change_chart_values(self):
        first = generate_visual_task(VISUAL_TASK_CHOICES[0], 91)
        second = generate_visual_task(VISUAL_TASK_CHOICES[0], 92)
        self.assertNotEqual(first["values"], second["values"])

    def test_answer_grader_checks_categories_and_numeric_values(self):
        category_task = generate_visual_task(VISUAL_TASK_CHOICES[0], 14)
        self.assertTrue(verify_visual_answer(category_task, category_task["answer"].upper())[0])
        self.assertFalse(verify_visual_answer(category_task, "not a category")[0])
        number_task = generate_visual_task(VISUAL_TASK_CHOICES[2], 14)
        self.assertTrue(verify_visual_answer(number_task, f"{number_task['answer']} units")[0])
        self.assertFalse(verify_visual_answer(number_task, "999")[0])


if __name__ == "__main__":
    unittest.main()
