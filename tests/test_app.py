import importlib.util
import unittest
from unittest.mock import patch

HAS_GRADIO = importlib.util.find_spec("gradio") is not None


@unittest.skipUnless(HAS_GRADIO, "pip install gradio to run the UI tests")
class AppFunctions(unittest.TestCase):
    def test_key_status_explains_missing_and_present_keys(self):
        import app

        with patch.dict("os.environ", {"GROQ_API_KEY": ""}):
            self.assertIn("No API key", app.key_status("groq"))
            self.assertIn("pasted", app.key_status("groq", "abc"))
        with patch.dict("os.environ", {"GROQ_API_KEY": "server-secret"}):
            self.assertIn("GROQ_API_KEY", app.key_status("groq"))

    def test_health_reports_booleans_never_secrets(self):
        import app

        with patch.dict("os.environ", {"GEMINI_API_KEY": "super-secret"}):
            info = app.health()
        self.assertTrue(info["keys_on_server"]["google_ai_studio"])
        self.assertNotIn("super-secret", str(info))

    def test_generate_turns_failures_into_readable_gradio_errors(self):
        import gradio as gr

        import app
        from veriforge.llm import LLMError

        with patch("app.run_code_challenge", side_effect=LLMError("key rejected", kind="auth")):
            with self.assertRaisesRegex(gr.Error, "key rejected"):
                app.generate(None, "", "", "", "feat", "groq", "k", "", True)
        with patch("app.run_code_challenge", side_effect=RuntimeError("boom")):
            with self.assertRaisesRegex(gr.Error, "RuntimeError: boom"):
                app.generate(None, "", "", "", "feat", "groq", "k", "", True)


if __name__ == "__main__":
    unittest.main()
