import json
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import patch

from veriforge import llm
from veriforge.llm import LLMClient, LLMError, extract_json, pick_model, self_test


class FakeChatOpenAI:
    """Stands in for langchain_openai.ChatOpenAI: records its kwargs, replays scripted replies."""

    instances = []
    script = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        FakeChatOpenAI.instances.append(self)

    def invoke(self, messages):
        item = FakeChatOpenAI.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return types.SimpleNamespace(content=item)


class StatusError(Exception):
    def __init__(self, status, text=""):
        super().__init__(text)
        self.status_code = status
        self.response = types.SimpleNamespace(text=text)


def fake_langchain():
    FakeChatOpenAI.instances, FakeChatOpenAI.script = [], []
    return patch.dict(sys.modules, {"langchain_openai": types.SimpleNamespace(ChatOpenAI=FakeChatOpenAI)})


class ModelsHandler(BaseHTTPRequestHandler):
    status = 200
    seen_auth = None

    def do_GET(self):
        ModelsHandler.seen_auth = self.headers.get("Authorization")
        body = json.dumps({"data": [{"id": "models/gemini-2.5-flash"}, {"id": "models/gemini-3.8-flash"},
                                    {"id": "models/gemini-3.8-flash-lite"}, {"id": "models/text-embedding-9"}]})
        if ModelsHandler.status != 200:
            body = json.dumps({"error": {"message": "API key not valid"}})
        self.send_response(ModelsHandler.status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body.encode())

    def log_message(self, *args):
        pass


class ModelServer:
    def __enter__(self):
        ModelsHandler.status = 200
        self.server = HTTPServer(("127.0.0.1", 0), ModelsHandler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


class Basics(unittest.TestCase):
    def test_extract_json_handles_fences_and_prose(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('Sure! {"a": 2} hope that helps'), {"a": 2})
        with self.assertRaises(ValueError):
            extract_json("[1, 2]")

    def test_default_provider_follows_available_keys(self):
        env = {"DEFAULT_PROVIDER": "", "GEMINI_API_KEY": "", "GROQ_API_KEY": "g", "HF_TOKEN": ""}
        with patch.dict("os.environ", env):
            self.assertEqual(llm.default_provider(), "groq")
        with patch.dict("os.environ", {**env, "DEFAULT_PROVIDER": "huggingface_inference"}):
            self.assertEqual(llm.default_provider(), "huggingface_inference")

    def test_missing_key_message_names_the_env_var_and_where_to_get_one(self):
        with patch.dict("os.environ", {"GEMINI_API_KEY": ""}):
            with self.assertRaises(LLMError) as ctx:
                LLMClient("google_ai_studio")
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))
        self.assertIn("aistudio.google.com", str(ctx.exception))

    def test_no_local_providers_exist(self):
        self.assertEqual(set(llm.PROVIDERS), {"ollama", "google_ai_studio", "groq", "huggingface_inference"})


class ModelPicking(unittest.TestCase):
    def test_google_picks_newest_plain_flash_and_skips_variants(self):
        models = ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-3.8-flash-tts",
                  "gemini-3.6-flash", "text-embedding-9", "gemini-3.8-live"]
        self.assertEqual(pick_model("google_ai_studio", models), "gemini-3.8-flash")

    def test_groq_prefers_llama_70b_and_ignores_whisper(self):
        models = ["whisper-large-v3", "llama-3.1-8b-instant", "llama-3.3-70b-versatile"]
        self.assertEqual(pick_model("groq", models), "llama-3.3-70b-versatile")

    def test_nothing_suitable(self):
        self.assertIsNone(pick_model("groq", ["whisper-large-v3"]))


class Discovery(unittest.TestCase):
    def client(self, server, **kw):
        cfg = dict(llm.PROVIDERS["google_ai_studio"], base_url=server.url)
        return patch.dict(llm.PROVIDERS, {"google_ai_studio": cfg})

    def test_lists_models_sends_the_key_and_strips_the_models_prefix(self):
        with ModelServer() as server, self.client(server):
            names = LLMClient("google_ai_studio", "secret").list_models()
        self.assertEqual(ModelsHandler.seen_auth, "Bearer secret")
        self.assertIn("gemini-3.8-flash", names)
        self.assertNotIn("models/gemini-3.8-flash", names)

    def test_a_stale_default_model_is_replaced_by_one_the_key_can_use(self):
        with ModelServer() as server, self.client(server):
            c = LLMClient("google_ai_studio", "k")
            c.model = "gemini-1.0-gone"
            self.assertEqual(c.resolve_model(), "gemini-3.8-flash")

    def test_an_explicit_unavailable_model_is_reported_with_alternatives(self):
        with ModelServer() as server, self.client(server):
            c = LLMClient("google_ai_studio", "k", "my-typo-model")
            with self.assertRaises(LLMError) as ctx:
                c.resolve_model()
        self.assertEqual(ctx.exception.kind, "model_not_found")
        self.assertIn("gemini-3.8-flash", str(ctx.exception))

    def test_bad_key_says_so(self):
        with ModelServer() as server, self.client(server):
            ModelsHandler.status = 401
            with self.assertRaises(LLMError) as ctx:
                LLMClient("google_ai_studio", "nope").list_models()
        self.assertEqual(ctx.exception.kind, "auth")
        self.assertIn("API key not valid", str(ctx.exception))

    def test_unreachable_provider_is_a_network_error(self):
        cfg = dict(llm.PROVIDERS["groq"], base_url="http://127.0.0.1:9")
        with patch.dict(llm.PROVIDERS, {"groq": cfg}):
            with self.assertRaises(LLMError) as ctx:
                LLMClient("groq", "k").list_models()
        self.assertEqual(ctx.exception.kind, "network")


class Generation(unittest.TestCase):
    def make(self, provider="groq"):
        c = LLMClient(provider, "k", "some-model")
        c._resolved = True  # model discovery is covered above
        return c

    def test_builds_a_langchain_chat_model_for_the_provider(self):
        with fake_langchain():
            FakeChatOpenAI.script = ['{"ok": true}']
            out = self.make().complete_json("qa_author", "sys", "user")
            kwargs = FakeChatOpenAI.instances[0].kwargs
        self.assertEqual(out, {"ok": True})
        self.assertEqual(kwargs["base_url"], "https://api.groq.com/openai/v1")
        self.assertEqual(kwargs["model"], "some-model")
        self.assertEqual(kwargs["temperature"], 0.0)
        self.assertEqual(kwargs["model_kwargs"], {"response_format": {"type": "json_object"}})

    def test_huggingface_does_not_force_json_mode(self):
        with fake_langchain():
            FakeChatOpenAI.script = ['{"ok": true}']
            self.make("huggingface_inference").complete_json("architect", "s", "u")
            self.assertNotIn("model_kwargs", FakeChatOpenAI.instances[0].kwargs)

    def test_retries_without_json_mode_when_the_model_rejects_it(self):
        with fake_langchain():
            FakeChatOpenAI.script = [StatusError(400, "response_format is not supported"), '{"ok": 1}']
            out = self.make().complete_json("architect", "s", "u")
            modes = ["model_kwargs" in i.kwargs for i in FakeChatOpenAI.instances]
        self.assertEqual(out, {"ok": 1})
        self.assertEqual(modes, [True, False])

    def test_rate_limit_is_retried_then_reported(self):
        with fake_langchain(), patch("veriforge.llm.time.sleep"):
            FakeChatOpenAI.script = [StatusError(429, "slow down"), '{"ok": 1}']
            self.assertEqual(self.make().complete_json("architect", "s", "u"), {"ok": 1})
            FakeChatOpenAI.script = [StatusError(429, "slow down")] * 3
            with self.assertRaises(LLMError) as ctx:
                self.make().complete_json("architect", "s", "u")
        self.assertEqual(ctx.exception.kind, "rate_limit")

    def test_http_errors_are_translated_with_advice(self):
        cases = {401: "auth", 404: "model_not_found", 413: "too_large", 500: "server"}
        for status, kind in cases.items():
            with self.subTest(status=status), fake_langchain():
                FakeChatOpenAI.script = [StatusError(status, "detail here")]
                with self.assertRaises(LLMError) as ctx:
                    self.make().complete_json("architect", "s", "u")
                self.assertEqual(ctx.exception.kind, kind)
                self.assertIn("detail here", str(ctx.exception))

    def test_connection_and_timeout_errors(self):
        class APITimeoutError(Exception):
            pass

        class APIConnectionError(Exception):
            pass

        for exc, kind in ((APITimeoutError("t"), "timeout"), (APIConnectionError("c"), "network")):
            with self.subTest(kind=kind), fake_langchain():
                FakeChatOpenAI.script = [exc]
                with self.assertRaises(LLMError) as ctx:
                    self.make().complete_json("architect", "s", "u")
                self.assertEqual(ctx.exception.kind, kind)

    def test_invalid_json_is_retried_then_reported(self):
        with fake_langchain():
            FakeChatOpenAI.script = ["not json", "still not json", "nope"]
            with self.assertRaises(LLMError) as ctx:
                self.make().complete_json("architect", "s", "u")
        self.assertEqual(ctx.exception.kind, "bad_json")

    def test_fenced_json_is_accepted(self):
        with fake_langchain():
            FakeChatOpenAI.script = ['```json\n{"files": {}}\n```']
            self.assertEqual(self.make().complete_json("ref_swe", "s", "u"), {"files": {}})


class SelfTest(unittest.TestCase):
    def test_reports_success_wrong_answer_and_errors_without_raising(self):
        with patch.object(LLMClient, "complete_json", return_value={"answer": 42}), \
                patch.object(LLMClient, "resolve_model", return_value="m"):
            self.assertTrue(self_test("groq", "k")["ok"])
        with patch.object(LLMClient, "complete_json", return_value={"answer": 7}):
            result = self_test("groq", "k")
            self.assertFalse(result["ok"])
            self.assertIn("incorrectly", result["message"])
        with patch.object(LLMClient, "complete_json", side_effect=LLMError("bad key", kind="auth")):
            self.assertEqual(self_test("groq", "k")["message"], "bad key")
        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            self.assertIn("GROQ_API_KEY", self_test("groq", "")["message"])


if __name__ == "__main__":
    unittest.main()
