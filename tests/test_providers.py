"""Provider connectivity tests. They run against real throw-away HTTP servers on 127.0.0.1,
so they exercise the actual socket/HTTP code paths (no mocking of urllib) and need no gradio."""
import json
import os
import socket
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from veriforge import engine
from veriforge.engine import (
    FreeTierLLMClient,
    ProviderError,
    default_model,
    default_provider,
    guard_custom_url,
    normalize_chat_url,
    probe_provider,
)
from veriforge.factory import run_code_challenge


class _Handler(BaseHTTPRequestHandler):
    routes: dict = {}
    seen: list = []

    def log_message(self, *args):  # keep test output quiet
        pass

    def _reply(self):
        type(self).seen.append((self.command, self.path, self.headers.get("Authorization")))
        status, headers, body = type(self).routes.get(
            (self.command, self.path), (404, {}, b'{"error":{"message":"no route"}}')
        )
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        self._reply()

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._reply()


def _json(obj, status=200):
    return status, {"Content-Type": "application/json"}, json.dumps(obj).encode()


def _chat(content):
    return _json({"choices": [{"message": {"content": content}}]})


class FakeServer:
    def __enter__(self):
        handler = type("H", (_Handler,), {"routes": {}, "seen": []})
        self.handler = handler
        self.httpd = HTTPServer(("127.0.0.1", 0), handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    def route(self, method, path, response):
        self.handler.routes[(method, path)] = response


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class UrlNormalisationTests(unittest.TestCase):
    def test_accepts_the_forms_people_actually_paste(self):
        full = "http://h:8000/v1/chat/completions"
        for raw in ("h:8000", "http://h:8000", "http://h:8000/", "http://h:8000/v1",
                    "http://h:8000/v1/", full, "http://h:8000/v1/models"):
            self.assertEqual(normalize_chat_url(raw), full, raw)

    def test_rejects_bad_urls_and_embedded_credentials(self):
        for raw in ("", "ftp://h", "http://user:pw@h:8000", "http://h:notaport"):
            with self.assertRaises(ProviderError, msg=raw) as ctx:
                normalize_chat_url(raw)
            self.assertEqual(ctx.exception.kind, "config")

    def test_ollama_host_without_scheme_is_accepted(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "ollama:11434"}):
            self.assertEqual(FreeTierLLMClient(provider="ollama").base_url,
                             "http://ollama:11434/v1/chat/completions")


class EnvScopingTests(unittest.TestCase):
    """LLM_BASE_URL / LLM_MODEL / LLM_API_KEY must only affect the openai_compatible provider."""

    ENV = {"LLM_BASE_URL": "http://localhost:8000/v1", "LLM_MODEL": "local-model",
           "LLM_API_KEY": "local-secret", "GEMINI_API_KEY": "gem-key", "HF_TOKEN": "hf-key"}

    def test_cloud_providers_ignore_local_server_settings(self):
        with patch.dict(os.environ, self.ENV):
            google = FreeTierLLMClient(provider="google_ai_studio")
            hf = FreeTierLLMClient(provider="huggingface_inference")
        self.assertIn("generativelanguage.googleapis.com", google.base_url)
        self.assertEqual(google.model, "gemini-2.5-flash")
        self.assertEqual(google.api_key, "gem-key")  # not the local server's key
        self.assertIn("router.huggingface.co", hf.base_url)
        self.assertEqual(hf.api_key, "hf-key")

    def test_openai_compatible_uses_its_own_settings(self):
        with patch.dict(os.environ, self.ENV):
            client = FreeTierLLMClient(provider="openai_compatible")
        self.assertEqual(client.base_url, "http://localhost:8000/v1/chat/completions")
        self.assertEqual((client.model, client.api_key), ("local-model", "local-secret"))

    def test_ollama_model_comes_from_ollama_model_only(self):
        with patch.dict(os.environ, {"LLM_MODEL": "other", "OLLAMA_MODEL": "qwen2.5-coder:3b"}):
            self.assertEqual(default_model("ollama"), "qwen2.5-coder:3b")


class ClientErrorTests(unittest.TestCase):
    def _client(self, server, provider="openai_compatible", **kw):
        return FreeTierLLMClient(provider=provider, base_url=server.url, model="m", api_key="k", **kw)

    def test_success_with_bare_host_url_and_key_header(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions", _chat('```json\n{"ok": 1}\n```'))
            self.assertEqual(self._client(srv).complete_json("architect", "s", "u"), {"ok": 1})
            self.assertEqual(srv.handler.seen[0][2], "Bearer k")

    def test_unreachable_server_says_what_and_where_not_internet(self):
        client = FreeTierLLMClient(provider="openai_compatible", model="m",
                                   base_url=f"http://127.0.0.1:{_closed_port()}")
        with self.assertRaises(ProviderError) as ctx:
            client.complete_json("architect", "s", "u")
        message = str(ctx.exception)
        self.assertEqual(ctx.exception.kind, "unreachable")
        self.assertIn("connection refused", message)
        self.assertIn("127.0.0.1", message)
        self.assertIn("hosting", message)  # the Render / Spaces hint
        self.assertNotIn("internet connection", message)

    def test_http_status_mapping(self):
        cases = {401: "auth", 403: "auth", 404: "model_not_found", 429: "rate_limited",
                 400: "bad_request", 500: "server_error"}
        for status, kind in cases.items():
            with self.subTest(status=status), FakeServer() as srv:
                srv.route("POST", "/v1/chat/completions", _json({"error": {"message": "boom"}}, status))
                with self.assertRaises(ProviderError) as ctx:
                    self._client(srv).complete_json("architect", "s", "u")
                self.assertEqual(ctx.exception.kind, kind)
                self.assertIn(f"HTTP {status}", str(ctx.exception))

    def test_api_key_never_appears_in_error_text(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions", _json({"error": {"message": "nope"}}, 401))
            client = FreeTierLLMClient(provider="openai_compatible", base_url=srv.url, model="m",
                                       api_key="sk-SECRET-123")
            with self.assertRaises(ProviderError) as ctx:
                client.complete_json("architect", "s", "u")
        self.assertNotIn("sk-SECRET-123", str(ctx.exception))

    def test_ollama_404_tells_you_to_pull_the_model(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions", _json({"error": {"message": "not found"}}, 404))
            client = FreeTierLLMClient(provider="ollama", base_url=srv.url, model="qwen2.5-coder:7b")
            with self.assertRaises(ProviderError) as ctx:
                client.complete_json("architect", "s", "u")
        self.assertIn("ollama pull qwen2.5-coder:7b", str(ctx.exception))

    def test_html_instead_of_json_is_a_bad_response(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions",
                      (200, {"Content-Type": "text/html"}, b"<html>Render: service starting</html>"))
            with self.assertRaises(ProviderError) as ctx:
                self._client(srv).complete_json("architect", "s", "u")
        self.assertEqual(ctx.exception.kind, "bad_response")

    def test_malformed_model_output_retries_once_then_reports_bad_json(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions", _chat("this is not json"))
            with self.assertRaises(ProviderError) as ctx:
                self._client(srv).complete_json("architect", "s", "u")
            self.assertEqual(ctx.exception.kind, "bad_json")
            self.assertEqual(len(srv.handler.seen), 2)  # one retry, no more

    def test_null_content_does_not_crash(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions", _json({"choices": [{"message": {"content": None}}]}))
            with self.assertRaises(ProviderError):
                self._client(srv).complete_json("architect", "s", "u")

    def test_redirects_are_not_followed(self):
        with FakeServer() as srv:
            srv.route("POST", "/v1/chat/completions",
                      (302, {"Location": "http://169.254.169.254/latest/meta-data/"}, b""))
            with self.assertRaises(ProviderError) as ctx:
                self._client(srv).complete_json("architect", "s", "u")
        self.assertIn("redirect", str(ctx.exception))


class ProbeTests(unittest.TestCase):
    def test_ollama_probe_lists_models_and_confirms_default(self):
        with FakeServer() as srv:
            srv.route("GET", "/api/tags", _json({"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3:latest"}]}))
            result = probe_provider("ollama", base_url=srv.url, model="qwen2.5-coder:7b")
        self.assertTrue(result["ok"])
        self.assertEqual(result["kind"], "ok")
        self.assertTrue(result["model_available"])
        self.assertEqual(result["models"], ["llama3:latest", "qwen2.5-coder:7b"])

    def test_ollama_latest_tag_is_implied(self):
        with FakeServer() as srv:
            srv.route("GET", "/api/tags", _json({"models": [{"name": "llama3:latest"}]}))
            self.assertTrue(probe_provider("ollama", base_url=srv.url, model="llama3")["model_available"])

    def test_missing_local_model_is_a_failure_with_the_fix(self):
        with FakeServer() as srv:
            srv.route("GET", "/api/tags", _json({"models": [{"name": "llama3:latest"}]}))
            result = probe_provider("ollama", base_url=srv.url, model="qwen2.5-coder:7b")
        self.assertFalse(result["ok"])
        self.assertEqual(result["kind"], "model_not_found")
        self.assertIn("ollama pull qwen2.5-coder:7b", result["message"])
        self.assertIn("llama3:latest", result["message"])

    def test_openai_compatible_probe_uses_v1_models(self):
        with FakeServer() as srv:
            srv.route("GET", "/v1/models", _json({"data": [{"id": "Qwen/Qwen2.5-Coder-7B-Instruct"}]}))
            result = probe_provider("openai_compatible", base_url=srv.url + "/v1",
                                    model="Qwen/Qwen2.5-Coder-7B-Instruct")
        self.assertTrue(result["ok"] and result["model_available"])

    def test_server_without_model_list_is_reachable_but_unverified(self):
        with FakeServer() as srv:  # no /v1/models route -> 404
            result = probe_provider("openai_compatible", base_url=srv.url, model="anything")
        self.assertTrue(result["ok"])
        self.assertEqual(result["kind"], "unverified")
        self.assertIsNone(result["model_available"])

    def test_unreachable_probe_returns_message_instead_of_raising(self):
        result = probe_provider("openai_compatible", base_url=f"http://127.0.0.1:{_closed_port()}")
        self.assertFalse(result["ok"])
        self.assertEqual(result["kind"], "unreachable")

    def test_bad_key_on_probe_is_reported_as_auth(self):
        with FakeServer() as srv:
            srv.route("GET", "/v1/models", _json({"error": {"message": "bad key"}}, 401))
            result = probe_provider("openai_compatible", api_key="x", base_url=srv.url)
        self.assertEqual(result["kind"], "auth")

    def test_cloud_provider_without_key_explains_how_to_add_one(self):
        with patch.dict(os.environ, {}, clear=True):
            result = probe_provider("google_ai_studio")
        self.assertFalse(result["ok"])
        self.assertEqual(result["kind"], "config")
        self.assertIn("GEMINI_API_KEY", result["message"])

    def test_unknown_provider_does_not_raise(self):
        self.assertFalse(probe_provider("nope")["ok"])


class UrlGuardTests(unittest.TestCase):
    def test_metadata_and_link_local_always_blocked(self):
        for host in ("169.254.169.254", "[fe80::1]", "0.0.0.0", "224.0.0.1"):
            with self.subTest(host=host), patch.dict(os.environ, {"VERIFORGE_ALLOW_PRIVATE_LLM_URLS": "1"}):
                with self.assertRaises(ProviderError):
                    guard_custom_url(f"http://{host}:8000")

    def test_loopback_and_private_blocked_unless_admin_allows(self):
        for host in ("127.0.0.1", "10.0.0.5", "192.168.1.9", "100.64.0.1"):
            with self.subTest(host=host):
                with patch.dict(os.environ, {"VERIFORGE_ALLOW_PRIVATE_LLM_URLS": "0"}):
                    with self.assertRaises(ProviderError) as ctx:
                        guard_custom_url(f"http://{host}:8000")
                    self.assertIn("tunnel", str(ctx.exception))
                with patch.dict(os.environ, {"VERIFORGE_ALLOW_PRIVATE_LLM_URLS": "1"}):
                    self.assertTrue(guard_custom_url(f"http://{host}:8000").endswith("/v1/chat/completions"))

    def test_public_address_is_allowed(self):
        self.assertEqual(guard_custom_url("https://8.8.8.8/v1"), "https://8.8.8.8/v1/chat/completions")

    def test_run_code_challenge_applies_the_guard_to_ui_urls(self):
        with patch.dict(os.environ, {"VERIFORGE_ALLOW_PRIVATE_LLM_URLS": "0"}):
            with self.assertRaises(ProviderError):
                run_code_challenge(None, "feature", "", provider="ollama",
                                   repository_url="https://github.com/o/r", base_url="http://127.0.0.1:11434")


class DefaultProviderTests(unittest.TestCase):
    def _pick(self, env, port_open=False):
        with patch.dict(os.environ, env, clear=True), patch.object(engine, "_local_port_open", return_value=port_open):
            return default_provider()

    def test_decision_order(self):
        self.assertEqual(self._pick({"DEFAULT_PROVIDER": "openai_compatible", "GEMINI_API_KEY": "k"}), "openai_compatible")
        self.assertEqual(self._pick({"GEMINI_API_KEY": "k"}), "google_ai_studio")
        self.assertEqual(self._pick({"HF_TOKEN": "t"}), "huggingface_inference")
        self.assertEqual(self._pick({"LLM_BASE_URL": "http://x"}), "openai_compatible")
        self.assertEqual(self._pick({"OLLAMA_HOST": "http://ollama:11434"}), "ollama")
        self.assertEqual(self._pick({}, port_open=True), "ollama")

    def test_hosted_box_with_nothing_configured_defaults_to_a_provider_that_can_work(self):
        # The Render failure: no local server exists, so defaulting to one guarantees an error.
        self.assertEqual(self._pick({}, port_open=False), "google_ai_studio")

    def test_invalid_explicit_default_is_ignored(self):
        self.assertEqual(self._pick({"DEFAULT_PROVIDER": "bogus"}), "google_ai_studio")


class FailFastTests(unittest.TestCase):
    def test_unreachable_local_server_is_reported_before_the_repo_is_read(self):
        env = {"OLLAMA_HOST": f"http://127.0.0.1:{_closed_port()}"}
        with patch.dict(os.environ, env), tempfile.TemporaryDirectory() as tmp:
            missing_zip = os.path.join(tmp, "does-not-exist.zip")  # would raise "valid ZIP" if read first
            with self.assertRaises(ProviderError) as ctx:
                run_code_challenge(missing_zip, "Add a feature", "", provider="ollama")
        self.assertEqual(ctx.exception.kind, "unreachable")

    def test_installed_model_check_happens_before_generation(self):
        with FakeServer() as srv, tempfile.TemporaryDirectory() as tmp:
            srv.route("GET", "/api/tags", _json({"models": [{"name": "llama3:latest"}]}))
            with patch.dict(os.environ, {"OLLAMA_HOST": srv.url}):
                with self.assertRaises(ProviderError) as ctx:
                    run_code_challenge(os.path.join(tmp, "x.zip"), "Add a feature", "", provider="ollama",
                                       model="qwen2.5-coder:7b")
        self.assertEqual(ctx.exception.kind, "model_not_found")
        self.assertEqual([m for m, *_ in srv.handler.seen], ["GET"])  # never reached POST

    def test_server_side_key_is_used_when_ui_key_is_blank(self):
        captured = {}

        class Boom(Exception):
            pass

        def fake_client(**kwargs):
            captured.update(kwargs)
            raise Boom

        with patch.dict(os.environ, {"GEMINI_API_KEY": "server-secret"}), \
                patch("veriforge.factory.FreeTierLLMClient", side_effect=fake_client):
            with self.assertRaises(Boom):
                run_code_challenge(None, "Add a feature", "", consent_to_send_source=True,
                                   repository_url="https://github.com/o/r", provider="google_ai_studio")
        self.assertEqual(captured["api_key"], "server-secret")

    def test_consent_is_still_required_for_cloud_even_with_a_server_key(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "server-secret"}):
            with self.assertRaisesRegex(ValueError, "Confirm"):
                run_code_challenge(None, "Add a feature", "", consent_to_send_source=False,
                                   repository_url="https://github.com/o/r", provider="google_ai_studio")


if __name__ == "__main__":
    unittest.main()
