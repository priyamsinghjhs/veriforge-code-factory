import importlib.util
import io
import os
import socket
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

from tests.test_execution import BAD, GOOD, Scripted, make_zip
from veriforge.engine import FreeTierLLMClient, ProviderError, default_backend, probe_provider
from veriforge.lc_client import _ollama_origin, _openai_base_url, to_provider_error

HAS_LANGGRAPH = importlib.util.find_spec("langgraph") is not None


@unittest.skipUnless(HAS_LANGGRAPH, "pip install langgraph to run the graph tests")
class GraphOrchestration(unittest.TestCase):
    def run_factory(self, client):
        from veriforge.factory import run_code_challenge
        import veriforge.factory as f

        with tempfile.TemporaryDirectory() as tmp, patch.object(f, "execution_enabled", lambda: True):
            return run_code_challenge(make_zip(tmp), "add clamp", "", provider="ollama", client=client)

    def nodes(self, out):
        return [step["node"] for step in out["audit"]["orchestration"]["trace"]]

    def test_happy_path_visits_every_stage_once(self):
        out = self.run_factory(Scripted())
        self.assertEqual(out["audit"]["status"], "VERIFIED")
        self.assertEqual(out["audit"]["orchestration"]["engine"], "langgraph")
        self.assertEqual(
            self.nodes(out), ["architect", "qa_author", "ref_swe", "check", "execute", "finalize"]
        )

    def test_failed_reference_goes_through_repair_then_reverifies(self):
        out = self.run_factory(Scripted(solutions=(BAD, GOOD)))
        self.assertEqual(out["audit"]["repair_rounds_used"], 1)
        self.assertEqual(
            self.nodes(out),
            ["architect", "qa_author", "ref_swe", "check", "execute", "repair", "execute", "finalize"],
        )

    def test_repair_rounds_are_bounded(self):
        out = self.run_factory(Scripted(solutions=(BAD,)))
        self.assertEqual(out["audit"]["status"], "REJECTED")
        self.assertEqual(self.nodes(out).count("repair"), 2)  # VERIFORGE_REPAIR_ROUNDS default

    def test_no_execution_skips_straight_to_finalize(self):
        from veriforge.factory import run_code_challenge

        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"VERIFORGE_EXECUTE": "0"}):
            out = run_code_challenge(make_zip(tmp), "add clamp", "", provider="ollama", client=Scripted())
        self.assertEqual(self.nodes(out), ["architect", "qa_author", "ref_swe", "check", "finalize"])
        self.assertEqual(out["audit"]["status"], "STATIC_CHECKS_PASSED")


class FakeClient:
    provider, model = "ollama", "qwen2.5-coder:1.5b"
    base_url = "http://127.0.0.1:11434/v1/chat/completions"

    def _timeout(self):
        return 30


class ErrorMapping(unittest.TestCase):
    def map(self, exc):
        return to_provider_error(exc, FakeClient(), 30)

    def test_url_helpers(self):
        self.assertEqual(_ollama_origin("http://h:11434/v1/chat/completions"), "http://h:11434")
        self.assertEqual(_openai_base_url("https://x/v1beta/openai/chat/completions"), "https://x/v1beta/openai")

    def test_ollama_python_connection_error_becomes_refused(self):
        err = self.map(ConnectionError("Failed to connect to Ollama. Please check that Ollama is downloaded"))
        self.assertEqual(err.kind, "unreachable")
        self.assertIn("connection refused", str(err))

    def test_httpx_style_timeout(self):
        class ReadTimeout(Exception):
            pass

        self.assertEqual(self.map(ReadTimeout("slow")).kind, "timeout")

    def test_status_code_404_means_model_missing(self):
        class ResponseError(Exception):
            status_code = 404
            error = "model not found"

        err = self.map(ResponseError("model not found"))
        self.assertEqual(err.kind, "model_not_found")
        self.assertIn("ollama pull qwen2.5-coder:1.5b", str(err))

    def test_openai_style_401(self):
        class AuthenticationError(Exception):
            status_code = 401

        self.assertEqual(self.map(AuthenticationError("bad key")).kind, "auth")

    def test_unknown_errors_are_reported_not_swallowed(self):
        err = self.map(RuntimeError("boom"))
        self.assertEqual(err.kind, "error")
        self.assertIn("boom", str(err))


class EmbeddedOllamaDiagnostics(unittest.TestCase):
    def test_refused_connection_shows_the_bundled_servers_log(self):
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log:
            log.write("Error: cannot open /data/ollama\n")
            log.flush()
            env = {"VERIFORGE_OLLAMA_ACTIVE": "1", "VERIFORGE_OLLAMA_LOG": log.name}
            with patch.dict(os.environ, env):
                err = to_provider_error(ConnectionError("Failed to connect to Ollama"), FakeClient(), 30)
        self.assertIn("bundled in this container", str(err))
        self.assertIn("cannot open /data/ollama", str(err))
        self.assertNotIn("not your computer", str(err))


class ModelSelfTest(unittest.TestCase):
    def test_reports_success_failure_and_provider_errors(self):
        from veriforge.engine import self_test_model

        with patch.object(FreeTierLLMClient, "complete_json", return_value={"answer": 42}):
            self.assertTrue(self_test_model("ollama")["ok"])
        with patch.object(FreeTierLLMClient, "complete_json", return_value={"answer": 7}):
            bad = self_test_model("ollama")
            self.assertFalse(bad["ok"])
            self.assertIn("wrong", bad["message"])
        with patch.object(FreeTierLLMClient, "complete_json", side_effect=ProviderError("refused", kind="unreachable")):
            down = self_test_model("ollama")
            self.assertFalse(down["ok"])
            self.assertEqual(down["message"], "refused")


class BundledReport(unittest.TestCase):
    def test_silent_when_not_embedded_and_loud_when_down(self):
        from veriforge.engine import bundled_ollama_report

        with patch.dict(os.environ, {"VERIFORGE_OLLAMA_ACTIVE": ""}):
            self.assertEqual(bundled_ollama_report(), "")
        with tempfile.NamedTemporaryFile("w", suffix=".log") as log, \
                patch("veriforge.engine._local_port_open", return_value=False):
            log.write("boom: cannot start\n")
            log.flush()
            with patch.dict(os.environ, {"VERIFORGE_OLLAMA_ACTIVE": "1", "VERIFORGE_OLLAMA_LOG": log.name}):
                text = bundled_ollama_report()
        self.assertIn("NOT running", text)
        self.assertIn("boom: cannot start", text)


class GroqProvider(unittest.TestCase):
    def test_groq_is_a_hosted_openai_compatible_provider(self):
        from veriforge.engine import PROVIDER_PRESETS, default_provider
        from veriforge.factory import CODE_LLM_PROVIDERS, PROVIDER_LABELS

        self.assertIn("groq", CODE_LLM_PROVIDERS)
        self.assertIn("groq", PROVIDER_LABELS)
        client = FreeTierLLMClient(provider="groq", api_key="k")
        self.assertEqual(client.base_url, "https://api.groq.com/openai/v1/chat/completions")
        self.assertEqual(client.model, PROVIDER_PRESETS["groq"]["default_model"])
        with patch.dict(os.environ, {"DEFAULT_PROVIDER": "", "GEMINI_API_KEY": "", "GROQ_API_KEY": "x"}):
            self.assertEqual(default_provider(), "groq")


class BackendSelection(unittest.TestCase):
    def test_env_forces_the_backend(self):
        with patch.dict(os.environ, {"VERIFORGE_LLM_BACKEND": "urllib"}):
            self.assertEqual(default_backend(), "urllib")
            self.assertEqual(FreeTierLLMClient(provider="ollama").backend, "urllib")
        with patch.dict(os.environ, {"VERIFORGE_LLM_BACKEND": "langchain"}):
            self.assertEqual(default_backend(), "langchain")


class DownloadStatus(unittest.TestCase):
    def test_probe_says_model_is_downloading_instead_of_no_models(self):
        with tempfile.NamedTemporaryFile("w", suffix=".status") as status:
            status.write("pulling")
            status.flush()

            class Resp(io.BytesIO):
                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return False

            with patch.dict(os.environ, {"VERIFORGE_PULL_STATUS": status.name}), \
                    patch("veriforge.engine._OPENER.open", return_value=Resp(b'{"models": []}')):
                result = probe_provider("ollama", model="qwen2.5-coder:1.5b")
        self.assertFalse(result["ok"])
        self.assertEqual(result["kind"], "model_not_found")
        self.assertIn("still downloading", result["message"])


if __name__ == "__main__":
    unittest.main()
