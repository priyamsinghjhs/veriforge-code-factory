import os

# The provider tests run against a tiny fake OpenAI-style HTTP server, which only the built-in
# urllib client speaks. LangChain-backed behaviour is covered in tests/test_orchestrator.py.
os.environ.setdefault("VERIFORGE_LLM_BACKEND", "urllib")
