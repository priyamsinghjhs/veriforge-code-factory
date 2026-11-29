"""Model access via LangChain. Supports both hosted APIs and a self-hosted open-source model (Ollama).

Providers:

* ``ollama``                 Open-source model running on this host (e.g. on Render compute). No API key.
* ``google_ai_studio``       Gemini          https://aistudio.google.com/apikey
* ``groq``                   Llama / Qwen    https://console.groq.com/keys
* ``huggingface_inference``  https://huggingface.co/settings/tokens

LangGraph orchestrates the pipeline (see orchestrator.py). Model calls use LangChain chat models
(ChatOllama for the local open-source case, ChatOpenAI for OpenAI-compatible hosted endpoints).

Model IDs go stale quickly, so the client asks the provider which models this key can use and picks a
working one when the requested/default model is not available (see ``LLMClient.resolve_model``).
Every failure is turned into an ``LLMError`` that says what to fix.
"""
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Dict, List, Optional

TEMPERATURE_POLICY = {
    "architect": 0.2,   # some variety when inventing the task
    "qa_author": 0.0,   # tests must follow the criteria exactly
    "ref_swe": 0.0,     # reference code should be deterministic
}

PROVIDERS: Dict[str, dict] = {
    "ollama": {
        "label": "Ollama (open-source model on this host)",
        "base_url": os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"),
        "default_model": os.getenv("OLLAMA_MODEL", "qwen2.5-coder:1.5b"),
        "env_key": "",
        "key_url": "",
        "json_mode": True,
        "local": True,
    },
    "google_ai_studio": {
        "label": "Google AI Studio (Gemini)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "default_model": "gemini-3.8-flash",
        "env_key": "GEMINI_API_KEY",
        "key_url": "https://aistudio.google.com/apikey",
        "json_mode": True,
    },
    "groq": {
        "label": "Groq (open Llama / Qwen models)",
        "base_url": "https://api.groq.com/openai/v1",
        "default_model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
        "key_url": "https://console.groq.com/keys",
        "json_mode": True,
    },
    "huggingface_inference": {
        "label": "Hugging Face Inference Providers",
        "base_url": "https://router.huggingface.co/v1",
        "default_model": "Qwen/Qwen2.5-Coder-32B-Instruct",
        "env_key": "HF_TOKEN",
        "key_url": "https://huggingface.co/settings/tokens",
        "json_mode": False,  # not every routed model supports it; the prompt asks for JSON instead
    },
}
PROVIDER_LABELS = {key: cfg["label"] for key, cfg in PROVIDERS.items()}

# Names that are not chat models.
_NOT_CHAT = re.compile(r"embed|whisper|tts|speech|transcribe|image|imagen|veo|live|audio|guard|moderation|rerank|vision-preview", re.I)


class LLMError(ValueError):
    """A model-provider problem with a message that tells the user what to do."""

    def __init__(self, message: str, kind: str = "error", provider: str = ""):
        super().__init__(message)
        self.kind = kind
        self.provider = provider


def default_provider() -> str:
    """An explicit DEFAULT_PROVIDER wins; otherwise prefer a local Ollama if active, else the first provider that has a key."""
    explicit = os.getenv("DEFAULT_PROVIDER", "").strip()
    if explicit in PROVIDERS:
        return explicit
    host = os.getenv("OLLAMA_HOST", "")
    if os.getenv("VERIFORGE_OLLAMA_ACTIVE") == "1" or host.startswith(("http://127.0.0.1", "http://localhost", "127.0.0.1", "localhost")):
        return "ollama"
    for name, cfg in PROVIDERS.items():
        if cfg.get("env_key") and os.getenv(cfg["env_key"], "").strip():
            return name
    return "google_ai_studio"


def server_key(provider: str) -> str:
    return os.getenv(PROVIDERS[provider]["env_key"], "").strip()


def extract_json(text: str) -> dict:
    """Parse model output that may be wrapped in markdown fences or surrounded by prose."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _strip_models_prefix(name: str) -> str:
    return name[len("models/"):] if name.startswith("models/") else name


def _version_key(name: str):
    return tuple(int(n) for n in re.findall(r"\d+", name)[:3]) or (0,)


def pick_model(provider: str, available: List[str]) -> Optional[str]:
    """Choose a sensible chat model from what the key can access (None if nothing suitable)."""
    chat = [m for m in available if not _NOT_CHAT.search(m)]
    if not chat:
        return None
    if provider == "google_ai_studio":
        flash = [m for m in chat if re.fullmatch(r"gemini-[\d.]+-flash", m)]
        if flash:
            return max(flash, key=_version_key)
        loose = [m for m in chat if "flash" in m and "lite" not in m]
        return max(loose, key=_version_key) if loose else chat[0]
    if provider == "groq":
        for pattern in (r"llama-3\.3-70b", r"qwen.*(32b|coder)", r"llama.*70b", r"gpt-oss-120b"):
            hit = [m for m in chat if re.search(pattern, m, re.I)]
            if hit:
                return hit[0]
    return chat[0]


class LLMClient:
    """Calls one provider. ``complete_json(role, system, user)`` returns a parsed JSON object."""

    backend = "langchain-openai"

    def __init__(self, provider: str, api_key: str = "", model: str = ""):
        if provider not in PROVIDERS:
            raise LLMError(f"Unsupported provider: {provider}", kind="config")
        cfg = PROVIDERS[provider]
        self.provider = provider
        self.name = cfg["label"]
        base = cfg["base_url"].rstrip("/")
        if cfg.get("local") and not base.startswith(("http://", "https://")):
            base = "http://" + base
        self.base_url = base
        self.api_key = (api_key or "").strip() or server_key(provider)
        self.requested_model = (model or "").strip()
        self.model = self.requested_model or cfg["default_model"]
        self.json_mode = cfg["json_mode"]
        self.timeout = float(os.getenv("LLM_TIMEOUT", "1800" if cfg.get("local") else "120"))
        self._resolved = False
        self.local = bool(cfg.get("local"))
        if not self.local and not self.api_key:
            raise LLMError(
                f"No API key for {self.name}. Paste one into the API key field, or set "
                f"{cfg['env_key']} on the server. Free key: {cfg['key_url']}",
                kind="auth", provider=provider,
            )

    # -- model discovery ---------------------------------------------------------------------
    def list_models(self) -> List[str]:
        if self.local:  # Ollama native /api/tags
            url = self.base_url.rstrip("/") + "/api/tags"
            request = urllib.request.Request(url, headers={"User-Agent": "veriforge/1.0"})
            try:
                with urllib.request.urlopen(request, timeout=min(self.timeout, 30)) as response:
                    payload = json.loads(response.read(2_000_000))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                raise self._network_error(exc) from exc
            except ValueError as exc:
                raise LLMError(f"{self.name} returned an unreadable model list.", provider=self.provider) from exc
            models = payload.get("models") if isinstance(payload, dict) else []
            return sorted({m.get("name", "") for m in models if isinstance(m, dict) and m.get("name")})
        request = urllib.request.Request(
            f"{self.base_url}/models",
            headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": "veriforge/1.0"},
        )
        try:
            with urllib.request.urlopen(request, timeout=min(self.timeout, 30)) as response:
                payload = json.loads(response.read(2_000_000))
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc.code, _read_detail(exc)) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise self._network_error(exc) from exc
        except ValueError as exc:
            raise LLMError(f"{self.name} returned an unreadable model list.", provider=self.provider) from exc
        items = payload.get("data") if isinstance(payload, dict) else payload
        ids = []
        for item in items or []:
            ident = item.get("id") or item.get("name") if isinstance(item, dict) else item
            if ident:
                ids.append(_strip_models_prefix(str(ident)))
        return sorted(set(ids))

    def resolve_model(self) -> str:
        """Make sure ``self.model`` exists for this key; otherwise switch to a working one."""
        if self._resolved:
            return self.model
        self._resolved = True
        try:
            available = self.list_models()
        except LLMError as exc:
            if exc.kind in ("auth", "network", "timeout"):
                raise  # a bad key or no network will not be fixed by choosing another model
            return self.model  # the listing endpoint is optional; try the model as given
        wanted = _strip_models_prefix(self.model.split(":")[0]) if self.provider == "huggingface_inference" else self.model
        have = {m.split(":")[0] if self.provider == "huggingface_inference" else m for m in available}
        if not available or wanted in have:
            return self.model
        if self.local:
            raise LLMError(
                f"Model '{self.model}' is not installed in Ollama. Installed: {', '.join(available[:10]) or 'none'}. "
                f"Run: ollama pull {self.model}",
                kind="model_not_found", provider=self.provider,
            )
        if not self.requested_model and self.provider == "huggingface_inference":
            return self.model  # no safe way to guess a routed model; let the request report it
        if self.requested_model:
            raise LLMError(
                f"Model '{self.model}' is not available for this {self.name} key. Models you can use: "
                + ", ".join([m for m in available if not _NOT_CHAT.search(m)][:15]),
                kind="model_not_found", provider=self.provider,
            )
        chosen = pick_model(self.provider, available)
        if chosen:
            self.model = chosen
        return self.model

    # -- generation ---------------------------------------------------------------------------
    def _chat_model(self, temperature: float, json_mode: bool):
        if self.local:  # Ollama via langchain-ollama so we can set num_ctx and format=json
            try:
                from langchain_ollama import ChatOllama
            except ImportError as exc:
                raise LLMError(
                    "langchain-ollama is not installed. Run: pip install -r requirements.txt",
                    kind="config", provider=self.provider,
                ) from exc
            num_ctx = 8192
            try:
                num_ctx = max(2048, int(os.getenv("OLLAMA_NUM_CTX", "8192")))
            except ValueError:
                pass
            kwargs = dict(
                model=self.model,
                base_url=self.base_url.rstrip("/"),
                temperature=temperature,
                num_ctx=num_ctx,
                timeout=self.timeout,
            )
            if json_mode:
                kwargs["format"] = "json"
            return ChatOllama(**kwargs)
        try:
            from langchain_openai import ChatOpenAI
        except ImportError as exc:
            raise LLMError("langchain-openai is not installed (pip install -r requirements.txt).",
                           kind="config", provider=self.provider) from exc
        kwargs = dict(
            model=self.model,
            api_key=self.api_key,
            base_url=self.base_url,
            temperature=temperature,
            timeout=self.timeout,
            max_retries=0,
        )
        if json_mode:
            kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
        return ChatOpenAI(**kwargs)

    def complete_json(self, role: str, system_prompt: str, user_prompt: str, seed: Optional[int] = None) -> dict:
        self.resolve_model()
        messages = [
            ("system", system_prompt + "\nRespond with one JSON object and nothing else."),
            ("human", user_prompt),
        ]
        temperature = TEMPERATURE_POLICY.get(role, 0.0)
        use_json_mode = self.json_mode
        last_error: Optional[Exception] = None
        for attempt in range(3):
            try:
                reply = self._chat_model(temperature, use_json_mode).invoke(messages)
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 - SDK exception types vary
                error = self.translate(exc)
                text = str(error).lower()
                if use_json_mode and error.kind == "bad_request" and ("response_format" in text or "json" in text):
                    use_json_mode = False  # this model does not support JSON mode: ask in the prompt only
                    continue
                if error.kind == "rate_limit" and attempt < 2:
                    time.sleep(min(15, 3 * (attempt + 1)))
                    continue
                raise error from exc
            content = getattr(reply, "content", reply)
            if isinstance(content, list):
                content = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
            try:
                return extract_json(str(content))
            except (ValueError, TypeError) as exc:
                last_error = exc
        raise LLMError(
            f"{self.model} did not return valid JSON ({last_error}). Try a stronger model.",
            kind="bad_json", provider=self.provider,
        )

    # -- errors -------------------------------------------------------------------------------
    def _http_error(self, status: int, detail: str) -> LLMError:
        d = f" Provider said: {detail}" if detail else ""
        name, kind = self.name, "error"
        if status in (401, 403):
            msg = (f"{name} rejected the API key (HTTP {status}). Check it is the right key for this "
                   f"provider and has not been revoked.{d}")
            kind = "auth"
        elif status == 404:
            msg = f"{name} does not know model '{self.model}' (HTTP 404). Pick another with 'List models'.{d}"
            kind = "model_not_found"
        elif status == 413:
            msg = (f"The request is too large for {name} (HTTP 413). Upload fewer or smaller files, or use "
                   f"a provider with a bigger limit (Google AI Studio).{d}")
            kind = "too_large"
        elif status == 429:
            msg = (f"{name} rate limit or free quota reached (HTTP 429). Wait a minute and retry, or use "
                   f"another provider/key.{d}")
            kind = "rate_limit"
        elif status in (400, 422):
            msg = f"{name} rejected the request (HTTP {status}).{d}"
            kind = "bad_request"
        elif status >= 500:
            msg = f"{name} had a server problem (HTTP {status}). Try again shortly.{d}"
            kind = "server"
        else:
            msg = f"{name} returned HTTP {status}.{d}"
        return LLMError(msg, kind=kind, provider=self.provider)

    def _network_error(self, exc: BaseException) -> LLMError:
        if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
            return LLMError(f"{self.name} did not answer within {self.timeout:.0f}s. Try again.",
                            kind="timeout", provider=self.provider)
        return LLMError(f"Could not reach {self.name} ({self.base_url}): {exc}. Check the server's "
                        "internet access.", kind="network", provider=self.provider)

    def translate(self, exc: BaseException) -> LLMError:
        """Map openai/httpx/langchain exceptions to an LLMError (duck-typed, no SDK imports)."""
        if isinstance(exc, LLMError):
            return exc
        status = getattr(exc, "status_code", None)
        if isinstance(status, int) and status >= 100:
            body = getattr(getattr(exc, "response", None), "text", "") or getattr(exc, "message", "") or str(exc)
            return self._http_error(status, _clean_detail(body))
        name = type(exc).__name__
        if "Timeout" in name or isinstance(exc, TimeoutError):
            return self._network_error(TimeoutError("timed out"))
        if "Connection" in name or isinstance(exc, OSError):
            return self._network_error(exc)
        return LLMError(f"Unexpected error from {self.name}: {name}: {exc}", provider=self.provider)


def _clean_detail(text: str, limit: int = 300) -> str:
    text = " ".join(str(text).split())
    return text[:limit]


def _read_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(1000).decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return ""
    try:
        data = json.loads(raw)
        if isinstance(data, list) and data:
            data = data[0]
        err = data.get("error", data) if isinstance(data, dict) else data
        raw = err.get("message", raw) if isinstance(err, dict) else str(err)
    except ValueError:
        pass
    return _clean_detail(raw)


def self_test(provider: str, api_key: str = "", model: str = "") -> dict:
    """Do one tiny real generation. Never raises. Returns {ok, message, model, seconds, reply}."""
    started = time.monotonic()
    out = {"ok": False, "message": "", "model": model or "", "seconds": 0.0, "reply": None}
    try:
        client = LLMClient(provider, api_key, model)
        reply = client.complete_json(
            "qa_author", "You are a calculator.", 'What is 17 + 25? Return exactly {"answer": <number>}.'
        )
        out.update(model=client.model, reply=reply)
        ok = isinstance(reply, dict) and str(reply.get("answer")).strip() in ("42", "42.0")
        out["ok"] = ok
        out["message"] = ("Works: the model answered correctly with valid JSON." if ok else
                          "The model answered, but incorrectly. Pick a stronger model.")
    except LLMError as exc:
        out["message"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must report, not crash
        out["message"] = f"Unexpected error: {type(exc).__name__}: {exc}"
    out["seconds"] = round(time.monotonic() - started, 1)
    return out
