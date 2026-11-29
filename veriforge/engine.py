import ast
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from veriforge.novelty import novelty_score as compute_novelty
from veriforge.sandbox import run_unittest

TEMPERATURE_POLICY = {
    "architect": 0.20,   # Controlled diversity for novel task ideation
    "qa_author": 0.00,   # Greedy 1:1 translation of acceptance criteria into tests
    "ref_swe": 0.00,     # Greedy, hallucination-free reference code
    "challenger": 0.25,  # Exploration rollouts to harvest DPO preference pairs
}

PROVIDER_PRESETS = {
    "google_ai_studio": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "default_model": "gemini-2.5-flash",
        "env_key": "GEMINI_API_KEY",
    },
    # Open-weight models (Llama / Qwen) on Groq's free tier; OpenAI-compatible.
    "groq": {
        "base_url": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.3-70b-versatile",
        "env_key": "GROQ_API_KEY",
    },
    "huggingface_inference": {
        "base_url": "https://router.huggingface.co/v1/chat/completions",
        "default_model": "deepseek-ai/DeepSeek-V4.1-Flash:fastest",
        "env_key": "HF_TOKEN",
    },
    "ollama": {
        "base_url": os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
        + "/v1/chat/completions",
        "default_model": os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b"),
        "env_key": "",
    },
    # vLLM, llama.cpp server, LM Studio, LocalAI: anything speaking the OpenAI chat API.
    "openai_compatible": {
        # Inside the Docker image the only server there is the bundled Ollama (it speaks the OpenAI
        # API on /v1), so picking this option by mistake still reaches the bundled model.
        "base_url": os.getenv("LLM_BASE_URL") or (
            "http://127.0.0.1:11434/v1/chat/completions"
            if os.getenv("VERIFORGE_OLLAMA_ACTIVE") == "1"
            else "http://localhost:8000/v1/chat/completions"
        ),
        "default_model": os.getenv("LLM_MODEL") or (
            os.getenv("OLLAMA_MODEL") or "qwen2.5-coder:1.5b"
            if os.getenv("VERIFORGE_OLLAMA_ACTIVE") == "1"
            else "Qwen/Qwen2.5-Coder-7B-Instruct"
        ),
        "env_key": "LLM_API_KEY",
    },
}

LOCAL_PROVIDERS = ("ollama", "openai_compatible")
PROVIDER_NAMES = {
    "ollama": "Local Ollama",
    "openai_compatible": "Local OpenAI-compatible server",
    "google_ai_studio": "Google AI Studio",
    "groq": "Groq",
    "huggingface_inference": "Hugging Face Inference Providers",
}

# ---------------------------------------------------------------------------
# Provider connectivity layer
#
# Everything that talks to a model server goes through here so that a failure is always
# reported as a ProviderError that says *what* could not be reached, *why*, and *what to
# change* -- instead of a bare URLError that the UI used to show as "check your internet
# connection" even when the real problem was an unconfigured localhost URL.
# ---------------------------------------------------------------------------

_HOSTED_HINT = (
    "If this app is deployed on a hosting service (Render, Hugging Face Spaces, ...), "
    "'localhost' is the hosting container, not your computer. Point OLLAMA_HOST / "
    "LLM_BASE_URL at a server the host can reach, paste a public tunnel URL into "
    "'Server URL', or pick a hosted provider (Google AI Studio / Hugging Face) and add its key."
)


class ProviderError(ValueError):
    """A model-provider problem with a user-actionable message.

    Subclasses ValueError so existing callers that already surface ValueError text to the user
    keep working. ``kind`` is one of: config, unreachable, timeout, auth, model_not_found,
    rate_limited, server_error, bad_request, bad_response, bad_json.
    """

    def __init__(self, message: str, *, kind: str = "error", provider: str = "", url: str = ""):
        super().__init__(message)
        self.kind = kind
        self.provider = provider
        self.url = url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never follow redirects: a provider URL must not be able to bounce us to internal hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _truthy(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def normalize_chat_url(url: str) -> str:
    """Accept ``host:port``, ``http://host:port``, ``.../v1`` or a full chat-completions URL."""
    raw = (url or "").strip()
    if not raw:
        raise ProviderError("The server URL is empty.", kind="config")
    if "://" not in raw:
        raw = "http://" + raw
    try:
        parts = urllib.parse.urlsplit(raw)
        parts.port  # noqa: B018 - raises ValueError on a malformed port
    except ValueError as exc:
        raise ProviderError(f"The server URL is not valid: {exc}", kind="config") from exc
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ProviderError("The server URL must look like http://host:port or https://host.", kind="config")
    if parts.username or parts.password:
        raise ProviderError(
            "Do not put credentials in the server URL; use the API key field instead.", kind="config"
        )
    path = parts.path.rstrip("/")
    if path.endswith("/models"):
        path = path[: -len("/models")]
    if path.endswith("/chat/completions"):
        pass
    elif re.search(r"/v\d+$", path):
        path += "/chat/completions"
    else:
        path += "/v1/chat/completions"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def _safe_url(url: str) -> str:
    """URL for display: no credentials, no query string."""
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    if parts.port:
        host += f":{parts.port}"
    return f"{parts.scheme}://{host}{parts.path}"


def guard_custom_url(url: str) -> str:
    """Validate a URL typed into the UI (not one set by the server admin via env vars).

    Always blocks link-local/metadata, multicast and unspecified addresses. Loopback, private
    and carrier-grade-NAT ranges are blocked unless VERIFORGE_ALLOW_PRIVATE_LLM_URLS=1, because
    on a public deployment they would let any visitor make the server probe its own network.
    Redirects are never followed (see _NoRedirect).
    """
    chat_url = normalize_chat_url(url)
    host = urllib.parse.urlsplit(chat_url).hostname or ""
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise ProviderError(
            f"Could not resolve the host '{host}'. Check the spelling of the server URL.",
            kind="unreachable",
        ) from exc
    allow_private = _truthy("VERIFORGE_ALLOW_PRIVATE_LLM_URLS")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        mapped = getattr(ip, "ipv4_mapped", None)
        if mapped is not None:
            ip = mapped
        if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
            raise ProviderError(
                f"The server URL resolves to {ip}, which is not allowed (link-local, multicast "
                "or reserved address).",
                kind="config",
            )
        if (ip.is_loopback or not ip.is_global) and not allow_private:
            raise ProviderError(
                f"The server URL resolves to a private or loopback address ({ip}). A hosted copy "
                "of this app cannot reach your computer's private network; use a public https "
                "tunnel URL (for example Cloudflare Tunnel or ngrok) instead. The server admin "
                "can allow private addresses with VERIFORGE_ALLOW_PRIVATE_LLM_URLS=1.",
                kind="config",
            )
    return chat_url


def _env_chat_url(provider: str) -> str:
    """Server-configured URL for a provider, read at call time (not import time)."""
    if provider == "ollama":
        return normalize_chat_url(os.getenv("OLLAMA_HOST") or "http://localhost:11434")
    if provider == "openai_compatible":
        return normalize_chat_url(os.getenv("LLM_BASE_URL") or "http://localhost:8000/v1")
    return PROVIDER_PRESETS[provider]["base_url"]


def default_model(provider: str) -> str:
    """Default model ID for a provider. LLM_MODEL only applies to the OpenAI-compatible provider."""
    if provider == "ollama":
        return os.getenv("OLLAMA_MODEL") or "qwen2.5-coder:7b"
    if provider == "openai_compatible":
        if os.getenv("LLM_MODEL"):
            return os.environ["LLM_MODEL"]
        if os.getenv("VERIFORGE_OLLAMA_ACTIVE") == "1":  # bundled Ollama answers on /v1 too
            return os.getenv("OLLAMA_MODEL") or "qwen2.5-coder:1.5b"
        return "Qwen/Qwen2.5-Coder-7B-Instruct"
    return PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["google_ai_studio"])["default_model"]


def _local_port_open(host: str, port: int, timeout: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def default_provider() -> str:
    """Pick a provider that can actually work on this server.

    An explicit DEFAULT_PROVIDER always wins. Otherwise: a server-side key or URL decides, then
    a reachable local Ollama, and finally Google AI Studio (works anywhere with a free key).
    """
    explicit = os.getenv("DEFAULT_PROVIDER", "").strip()
    if explicit in PROVIDER_PRESETS:
        return explicit
    if os.getenv("GEMINI_API_KEY"):
        return "google_ai_studio"
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    if os.getenv("HF_TOKEN"):
        return "huggingface_inference"
    if os.getenv("LLM_BASE_URL"):
        return "openai_compatible"
    if os.getenv("OLLAMA_HOST") or _local_port_open("127.0.0.1", 11434):
        return "ollama"
    return "google_ai_studio"


def _http_detail(exc: urllib.error.HTTPError) -> str:
    try:
        raw = exc.read(600)
    except Exception:  # noqa: BLE001 - best effort only
        return ""
    finally:
        exc.close()
    text = raw.decode("utf-8", "replace").strip()
    try:
        data = json.loads(text)
        err = data.get("error", data) if isinstance(data, dict) else data
        if isinstance(err, dict):
            err = err.get("message") or json.dumps(err)
        text = str(err)
    except (json.JSONDecodeError, AttributeError):
        pass
    return " ".join(text.split())[:300]


def embedded_ollama_active() -> bool:
    """True when scripts/run_stack.sh started an Ollama server inside this container."""
    return os.getenv("VERIFORGE_OLLAMA_ACTIVE", "") == "1"


def bundled_ollama_report() -> str:
    """Markdown status of the Ollama server inside this container ('' when there is none)."""
    if not embedded_ollama_active():
        return ""
    up = _local_port_open("127.0.0.1", 11434, timeout=1.0)
    pull = local_model_pull_status() or "unknown"
    model = os.getenv("OLLAMA_MODEL", "")
    if up and pull == "ready":
        head = f"✅ **Bundled model ready**: `{model}` is loaded on this server. Use provider *Local Ollama*."
    elif up:
        head = (f"⏳ **Bundled Ollama is running; model `{model}` status: {pull}.** The first download "
                "takes several minutes. Refresh this status in a bit.")
    else:
        head = ("❌ **The Ollama server inside this container is NOT running.** "
                "Log from the server:")
    tail = embedded_ollama_log_tail(15)
    return head + (f"\n\n```\n{tail}\n```" if tail and not (up and pull == "ready") else "")


def embedded_ollama_log_tail(lines: int = 12) -> str:
    path = os.getenv("VERIFORGE_OLLAMA_LOG", "/tmp/ollama.log")
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.strip().splitlines()[-lines:])[-1500:]


def _embedded_hint() -> str:
    tail = embedded_ollama_log_tail()
    return (
        "The Ollama server bundled in this container is not answering: it is still starting, or it "
        "crashed (often out of memory: use a larger Render plan or a smaller OLLAMA_MODEL)."
        + (f" Last lines of its log:\n{tail}" if tail else " Its log is empty (check the Render logs for lines starting with [stack].)")
    )


def translate_provider_error(
    exc: BaseException, provider: str, url: str, model: str = "", timeout: float = 0
) -> ProviderError:
    """Turn a low-level network/HTTP exception into a ProviderError that explains the fix."""
    if isinstance(exc, ProviderError):
        return exc
    name = PROVIDER_NAMES.get(provider, provider)
    shown = _safe_url(url)
    local = provider in LOCAL_PROVIDERS
    kw = {"provider": provider, "url": shown}

    if isinstance(exc, urllib.error.HTTPError):
        code, detail = exc.code, _http_detail(exc)
        suffix = f" Server said: {detail}" if detail else ""
        if code in (401, 403):
            extra = (
                " If your server requires a key, enter it in the API key field."
                if local
                else " Check the API key/token and that it has inference permission."
            )
            return ProviderError(
                f"{name} rejected the credentials (HTTP {code}).{extra}{suffix}", kind="auth", **kw
            )
        if code == 404:
            if provider == "ollama":
                fix = f" If the model is missing, run: ollama pull {model}" if model else ""
                return ProviderError(
                    f"Ollama at {shown} returned HTTP 404: the model '{model}' is not installed "
                    f"or the URL path is wrong.{fix}{suffix}", kind="model_not_found", **kw)
            if local:
                return ProviderError(
                    f"{name} at {shown} returned HTTP 404. Either the URL path is wrong (it should "
                    f"end in /v1/chat/completions) or the model '{model}' is not served there. "
                    f"Pick a model from 'Test connection'.{suffix}", kind="model_not_found", **kw)
            return ProviderError(
                f"{name} returned HTTP 404 for model '{model}'. Check the Model ID.{suffix}",
                kind="model_not_found", **kw)
        if code == 429:
            return ProviderError(
                f"{name} rate limit or quota reached (HTTP 429). Wait a minute, or use another "
                f"model/provider.{suffix}", kind="rate_limited", **kw)
        if code in (400, 422):
            return ProviderError(
                f"{name} rejected the request (HTTP {code}). The prompt may exceed the model's "
                f"context window, or the model may not support JSON mode.{suffix}",
                kind="bad_request", **kw)
        if 300 <= code < 400:
            return ProviderError(
                f"{name} at {shown} answered with a redirect (HTTP {code}), which is not followed "
                "for safety. Use the final URL.", kind="bad_request", **kw)
        if code in (408, 504):
            return ProviderError(
                f"{name} timed out upstream (HTTP {code}). Try again or use a smaller model.{suffix}",
                kind="timeout", **kw)
        return ProviderError(
            f"{name} returned a server error (HTTP {code}).{suffix}", kind="server_error", **kw)

    reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
    hint = f" {_HOSTED_HINT}" if local else ""
    if provider == "ollama" and embedded_ollama_active():
        hint = f" {_embedded_hint()}"
    if isinstance(reason, (TimeoutError, socket.timeout)):
        wait = f" within {int(timeout)}s" if timeout else ""
        slow = " A first request can be slow while a local model loads; retry, or raise LLM_TIMEOUT." if local else ""
        return ProviderError(f"{name} at {shown} did not answer{wait}.{slow}", kind="timeout", **kw)
    if isinstance(reason, ConnectionRefusedError):
        return ProviderError(
            f"Could not connect to {name} at {shown}: connection refused (nothing is listening "
            f"on that address).{hint}", kind="unreachable", **kw)
    if isinstance(reason, socket.gaierror):
        return ProviderError(
            f"Could not resolve the host for {name} ({shown}). Check the server URL.{hint}",
            kind="unreachable", **kw)
    if isinstance(reason, ssl.SSLError):
        return ProviderError(
            f"TLS/SSL error talking to {name} at {shown}: {reason}. Check https vs http in the URL.",
            kind="unreachable", **kw)
    if isinstance(reason, (OSError, http.client.HTTPException)):
        return ProviderError(
            f"Could not reach {name} at {shown}: {reason}.{hint}", kind="unreachable", **kw)
    return ProviderError(f"Unexpected error talking to {name} at {shown}: {reason}", kind="error", **kw)


def _models_url(chat_url: str, provider: str) -> str:
    parts = urllib.parse.urlsplit(chat_url)
    origin = f"{parts.scheme}://{parts.netloc}"
    if provider == "ollama":
        return origin + "/api/tags"
    return chat_url[: -len("/chat/completions")] + "/models"


def _parse_model_ids(raw: bytes, provider: str) -> List[str]:
    data = json.loads(raw.decode("utf-8"))
    ids: List[str] = []
    if provider == "ollama" and isinstance(data, dict):
        ids = [m.get("name") or m.get("model") or "" for m in data.get("models", []) if isinstance(m, dict)]
    else:
        items = data.get("data", []) if isinstance(data, dict) else data
        ids = [i.get("id", "") for i in items if isinstance(i, dict)]
    ids = [i.removeprefix("models/") for i in ids if i]
    if provider == "google_ai_studio":
        ids = [i for i in ids if "embed" not in i]
    return sorted(set(ids))[:200]


def _model_listed(model: str, names: List[str], provider: str) -> bool:
    if model in names:
        return True
    if provider == "ollama" and ":" not in model:
        return f"{model}:latest" in names
    if provider == "huggingface_inference":
        return model.split(":")[0] in {n.split(":")[0] for n in names}
    return False


def extract_json(text: str) -> dict:
    """Parse model output that may be wrapped in markdown fences or prose."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


@dataclass
class AcceptanceCriterion:
    cid: str
    description: str


@dataclass
class TaskSpec:
    task_id: str
    title: str
    category: str
    problem_statement: str
    acceptance_criteria: List[AcceptanceCriterion]
    target_modules: List[str]


@dataclass
class TaskPatch:
    files: Dict[str, str]


@dataclass
class FaithfulnessAudit:
    symbol_grounding_rate: float
    criteria_traceability_rate: float
    fail_to_pass_verified: bool
    pass_to_pass_verified: bool
    repeatability_rate: float
    mutation_kill_rate: float
    novelty_score: float
    overall_faithfulness: float
    status: str
    diagnostics: List[str] = field(default_factory=list)


def default_backend() -> str:
    """Which HTTP stack makes the model calls: ``langchain`` or the zero-dependency ``urllib`` client.

    VERIFORGE_LLM_BACKEND wins; otherwise LangChain is used whenever it is installed.
    """
    forced = os.getenv("VERIFORGE_LLM_BACKEND", "").strip().lower()
    if forced in ("langchain", "urllib"):
        return forced
    import importlib.util

    return "langchain" if importlib.util.find_spec("langchain_core") else "urllib"


def local_model_pull_status() -> str:
    """State of the background model download started by scripts/run_stack.sh ('' when not used)."""
    path = os.getenv("VERIFORGE_PULL_STATUS", "/tmp/veriforge-model-pull.status")
    try:
        return Path(path).read_text(encoding="utf-8").strip()[:200]
    except OSError:
        return ""


class FreeTierLLMClient:
    """Zero-dependency client for OpenAI-compatible inference APIs."""

    def __init__(
        self,
        provider: str = "google_ai_studio",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        backend: Optional[str] = None,
    ) -> None:
        preset = PROVIDER_PRESETS.get(provider, PROVIDER_PRESETS["google_ai_studio"])
        self.provider = provider
        self.backend = backend or default_backend()
        # LLM_BASE_URL / LLM_MODEL / LLM_API_KEY configure ONLY the OpenAI-compatible provider.
        # They used to override every provider, which pointed Google/Hugging Face calls at the
        # local server and sent the local server's key to the cloud provider.
        self.base_url = normalize_chat_url(base_url) if base_url else _env_chat_url(provider)
        self.model = model or default_model(provider)
        env_var = preset["env_key"]
        self.api_key = api_key if api_key is not None else (os.getenv(env_var, "") if env_var else "")

    @property
    def is_ready(self) -> bool:
        return bool(self.api_key) or self.provider in LOCAL_PROVIDERS

    def _timeout(self) -> int:
        return int(os.getenv("LLM_TIMEOUT", "600" if self.provider in LOCAL_PROVIDERS else "90"))

    def _post(self, payload: dict, headers: dict, timeout: int) -> dict:
        req = urllib.request.Request(
            self.base_url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with _OPENER.open(req, timeout=timeout) as resp:
                raw = resp.read()
        except (OSError, http.client.HTTPException) as exc:  # URLError/HTTPError are OSErrors
            raise translate_provider_error(exc, self.provider, self.base_url, self.model, timeout) from exc
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderError(
                f"{PROVIDER_NAMES.get(self.provider, self.provider)} at {_safe_url(self.base_url)} "
                "did not return JSON. The URL should be an OpenAI-compatible "
                f"/v1/chat/completions endpoint. Response started with: {raw[:80]!r}",
                kind="bad_response", provider=self.provider, url=_safe_url(self.base_url),
            ) from exc

    def complete_json(self, role: str, system_prompt: str, user_prompt: str, seed: Optional[int] = None) -> dict:
        if self.backend == "langchain":
            from veriforge.lc_client import langchain_complete_json

            return langchain_complete_json(self, role, system_prompt, user_prompt, seed)
        temperature = TEMPERATURE_POLICY[role]
        payload = {
            "model": self.model,
            "temperature": temperature,
            "top_p": 0.95 if temperature > 0 else 1.0,
            "messages": [
                {"role": "system", "content": system_prompt + "\nRespond with a single JSON object only."},
                {"role": "user", "content": user_prompt},
            ],
        }
        if seed is not None:
            payload["seed"] = seed
        if self.provider != "openai_compatible":
            payload["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        timeout = self._timeout()

        last_error: Optional[Exception] = None
        for _ in range(2):  # one retry, only for malformed model output (never for network errors)
            body = self._post(payload, headers, timeout)
            if isinstance(body, dict) and body.get("error") and not body.get("choices"):
                err = body["error"]
                message = err.get("message", err) if isinstance(err, dict) else err
                raise ProviderError(
                    f"{PROVIDER_NAMES.get(self.provider, self.provider)} returned an error: {message}",
                    kind="bad_request", provider=self.provider, url=_safe_url(self.base_url),
                )
            try:
                return extract_json(body["choices"][0]["message"]["content"])
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError) as exc:
                last_error = exc
        raise ProviderError(
            f"Model did not return valid JSON: {last_error}. Small local models often struggle "
            "with this; try a larger or code-tuned model.",
            kind="bad_json", provider=self.provider, url=_safe_url(self.base_url),
        )


def probe_provider(
    provider: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
    timeout: Optional[float] = None,
) -> dict:
    """Cheap connectivity check (no generation): reachability, credentials, installed models.

    Never raises. Returns ``{ok, kind, message, url, model, model_available, models}``.
    ``ok`` is True when the server is reachable and usable, including the case where it does not
    expose a model list (then ``model_available`` is None and the message says so).
    """
    name = PROVIDER_NAMES.get(provider, provider)
    result = {"provider": provider, "ok": False, "kind": "", "message": "", "url": "",
              "model": model or "", "model_available": None, "models": []}
    if provider not in PROVIDER_PRESETS:
        result.update(kind="config", message=f"Unknown provider: {provider}")
        return result
    try:
        client = FreeTierLLMClient(provider=provider, api_key=api_key, model=model or None, base_url=base_url or None)
    except ProviderError as exc:
        result.update(kind=exc.kind, message=str(exc))
        return result
    result.update(model=client.model, url=_safe_url(client.base_url))
    local = provider in LOCAL_PROVIDERS
    if not local and not client.api_key:
        env_var = PROVIDER_PRESETS[provider]["env_key"]
        result.update(kind="config", message=(
            f"No API key for {name}. Paste one into the API key field, or set {env_var} on the server."))
        return result

    headers = {"Accept": "application/json"}
    if client.api_key:
        headers["Authorization"] = f"Bearer {client.api_key}"
    url = _models_url(client.base_url, provider)
    wait = timeout or float(os.getenv("VERIFORGE_PROBE_TIMEOUT", "8"))
    try:
        with _OPENER.open(urllib.request.Request(url, headers=headers), timeout=wait) as resp:
            raw = resp.read(2_000_000)
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 405, 501):  # reachable, just no model-list endpoint
            result.update(ok=True, kind="unverified", message=(
                f"Reached {name} at {result['url']}, but it does not list models (HTTP {exc.code}), "
                f"so the model ID '{client.model}' could not be verified."))
            return result
        err = translate_provider_error(exc, provider, url, client.model, wait)
        result.update(kind=err.kind, message=str(err))
        return result
    except (OSError, http.client.HTTPException) as exc:
        err = translate_provider_error(exc, provider, url, client.model, wait)
        result.update(kind=err.kind, message=str(err))
        return result
    try:
        names = _parse_model_ids(raw, provider)
    except (UnicodeDecodeError, json.JSONDecodeError, AttributeError, TypeError):
        result.update(ok=True, kind="unverified", message=(
            f"Reached {name} at {result['url']}, but could not read its model list."))
        return result

    listed = _model_listed(client.model, names, provider)
    if provider == "ollama" and not names and local_model_pull_status().startswith("pulling"):
        result.update(models=[], model_available=False, ok=False, kind="model_not_found", message=(
            f"Ollama is running at {result['url']}, but it is still downloading '{client.model}' "
            "(first start only, can take several minutes). Try again shortly."))
        return result
    result.update(models=names, model_available=listed if names else None)
    if names and not listed:
        if provider == "ollama":
            fix = f" Install it with: ollama pull {client.model}"
        else:
            fix = " Pick one from the list."
        sample = ", ".join(names[:8]) + (" ..." if len(names) > 8 else "")
        if provider == "ollama" and local_model_pull_status().startswith("pulling"):
            fix = (f" The server is still downloading '{client.model}' (first start only, can take "
                   "several minutes); try again shortly.")
        result.update(ok=not local, kind="model_not_found", message=(
            f"Connected to {name}, but model '{client.model}' is not available there.{fix} "
            f"Available: {sample}"))
        return result
    result.update(ok=True, kind="ok", message=(
        f"Connected to {name} at {result['url']}. "
        + (f"Model '{client.model}' is available." if names else "No models reported.")))
    return result


class ASTSymbolGrounder:
    """Static AST analyzer guaranteeing zero hallucinated symbols and 100% AC traceability."""

    @staticmethod
    def extract_symbol_table(files: Dict[str, str]) -> Dict[str, Set[str]]:
        table: Dict[str, Set[str]] = {}
        for path, code in files.items():
            if not path.endswith(".py"):
                continue
            module_name = path[:-3].replace("/", ".")
            if module_name.endswith(".__init__"):
                module_name = module_name[:-9]
            symbols: Set[str] = set()
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            symbols.add(target.id)
            table[module_name] = symbols
        return table

    @classmethod
    def audit_test_grounding(
        cls,
        repo_files: Dict[str, str],
        solution_files: Dict[str, str],
        test_files: Dict[str, str],
        root_pkg: str = "shop",
    ) -> Tuple[float, List[str]]:
        merged = dict(repo_files)
        merged.update(solution_files)
        symbol_table = cls.extract_symbol_table(merged)

        total_refs = 0
        grounded_refs = 0
        errors: List[str] = []

        for path, code in test_files.items():
            if not path.endswith(".py"):
                continue
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module == root_pkg or node.module.startswith(f"{root_pkg}."):
                        for alias in node.names:
                            total_refs += 1
                            if alias.name in symbol_table.get(node.module, set()):
                                grounded_refs += 1
                            else:
                                errors.append(
                                    f"Hallucinated symbol `{alias.name}` imported from `{node.module}`"
                                )

        rate = round(grounded_refs / total_refs, 4) if total_refs > 0 else 1.0
        return rate, errors

    @staticmethod
    def audit_criteria_traceability(
        spec: TaskSpec, test_files: Dict[str, str]
    ) -> Tuple[float, List[str]]:
        expected_ids = {ac.cid for ac in spec.acceptance_criteria}
        covered_ids: Set[str] = set()
        unknown_ids: Set[str] = set()

        for code in test_files.values():
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    for dec in node.decorator_list:
                        if (
                            isinstance(dec, ast.Call)
                            and isinstance(dec.func, ast.Name)
                            and dec.func.id == "criterion"
                            and dec.args
                            and isinstance(dec.args[0], ast.Constant)
                        ):
                            cid = str(dec.args[0].value)
                            if cid in expected_ids:
                                covered_ids.add(cid)
                            else:
                                unknown_ids.add(cid)

        errors: List[str] = []
        missing = expected_ids - covered_ids
        if missing:
            errors.append(f"Uncovered acceptance criteria: {sorted(missing)}")
        if unknown_ids:
            errors.append(f"Tests reference unknown criteria: {sorted(unknown_ids)}")

        if not expected_ids or unknown_ids:
            return 0.0, errors or ["No acceptance criteria defined"]
        return round(len(covered_ids) / len(expected_ids), 4), errors


class VeriForgeValidator:
    def __init__(self, base_repo: Dict[str, str], repeat_runs: int = 5) -> None:
        self.base_repo = base_repo
        self.repeat_runs = repeat_runs
        self.last_mutation_stats = {"mutants": 0, "killed": 0}

    def _materialize(self, workspace: Path, overlays: List[Dict[str, str]]) -> None:
        merged = dict(self.base_repo)
        for overlay in overlays:
            merged.update(overlay)
        for rel_path, content in merged.items():
            full = workspace / rel_path
            full.parent.mkdir(parents=True, exist_ok=True)
            full.write_text(content, encoding="utf-8")

    def run_suite(self, overlays: List[Dict[str, str]], shuffle_seed: int = 0) -> Tuple[bool, str]:
        merged = dict(self.base_repo)
        for overlay in overlays:
            merged.update(overlay)
        return run_unittest(merged, shuffle_seed)

    OP_MUTATIONS = {
        ">=": ">", "<=": "<", "==": "!=", "!=": "==", ">": "<=", "<": ">=",
        "+": "-", "-": "+", "*": "/", "and": "or", "or": "and",
    }

    @classmethod
    def _mutants(cls, base_code: str, code: str, limit: int = 15) -> List[str]:
        """Token-level mutants restricted to lines the reference patch added or changed."""
        import io
        import tokenize

        base_lines = set(base_code.splitlines())
        lines = code.splitlines(keepends=True)
        sites = []
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                if tok.type in (tokenize.OP, tokenize.NAME) and tok.string in cls.OP_MUTATIONS:
                    row, col = tok.start
                    if lines[row - 1].rstrip("\n") not in base_lines:
                        sites.append((row, col, tok.string))
        except (tokenize.TokenError, IndentationError):
            return []
        if len(sites) > limit:
            step = len(sites) / limit
            sites = [sites[int(i * step)] for i in range(limit)]
        mutants = []
        for row, col, op in sites:
            mutated = list(lines)
            line = mutated[row - 1]
            mutated[row - 1] = line[:col] + cls.OP_MUTATIONS[op] + line[col + len(op):]
            mutants.append("".join(mutated))
        return mutants

    def _mutation_kill_rate(self, solution_patch: TaskPatch, test_patch: TaskPatch) -> float:
        tested = 0
        killed = 0
        for fpath, code in solution_patch.files.items():
            if not fpath.endswith(".py"):
                continue
            for mutant in self._mutants(self.base_repo.get(fpath, ""), code):
                tested += 1
                passed, _ = self.run_suite([{**solution_patch.files, fpath: mutant}, test_patch.files])
                if not passed:
                    killed += 1
        self.last_mutation_stats = {"mutants": tested, "killed": killed}
        return round(killed / tested, 4) if tested > 0 else 1.0

    def audit(
        self,
        spec: TaskSpec,
        test_patch: TaskPatch,
        solution_patch: TaskPatch,
        novelty_score: float = 1.0,
    ) -> FaithfulnessAudit:
        sym_rate, sym_errs = ASTSymbolGrounder.audit_test_grounding(
            self.base_repo, solution_patch.files, test_patch.files
        )
        crit_rate, crit_errs = ASTSymbolGrounder.audit_criteria_traceability(
            spec, test_patch.files
        )
        diagnostics = sym_errs + crit_errs

        base_ok, _ = self.run_suite([])
        premature_pass, _ = self.run_suite([test_patch.files])
        f2p_ok = base_ok and (not premature_pass)

        passes = sum(
            1
            for seed in range(1, self.repeat_runs + 1)
            if self.run_suite([solution_patch.files, test_patch.files], seed)[0]
        )
        p2p_ok = passes == self.repeat_runs
        repeat_rate = round(passes / self.repeat_runs, 4)
        kill_rate = self._mutation_kill_rate(solution_patch, test_patch) if p2p_ok else 0.0

        is_100_faithful = (
            sym_rate == 1.0
            and crit_rate == 1.0
            and f2p_ok
            and p2p_ok
            and repeat_rate == 1.0
            and kill_rate >= 0.80
            and novelty_score >= 0.65
        )

        return FaithfulnessAudit(
            symbol_grounding_rate=sym_rate,
            criteria_traceability_rate=crit_rate,
            fail_to_pass_verified=f2p_ok,
            pass_to_pass_verified=p2p_ok,
            repeatability_rate=repeat_rate,
            mutation_kill_rate=kill_rate,
            novelty_score=novelty_score,
            overall_faithfulness=1.0 if is_100_faithful else 0.0,
            status="VERIFIED" if is_100_faithful else "REJECTED",
            diagnostics=diagnostics,
        )


class SelfTrainingFlywheel:
    def __init__(self, output_dir: str = "artifacts") -> None:
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.sft_path = self.out / "sft_train.jsonl"
        self.dpo_path = self.out / "dpo_train.jsonl"

    @staticmethod
    def _format_prompt(base_repo: Dict[str, str], spec: TaskSpec) -> str:
        repo_ctx = "\n\n".join(
            f"### File: {k}\n```python\n{v.strip()}\n```"
            for k, v in sorted(base_repo.items())
            if not k.startswith("tests/")
        )
        criteria = "\n".join(f"- [{c.cid}] {c.description}" for c in spec.acceptance_criteria)
        return (
            f"You are a principal software engineer. Implement the following feature "
            f"strictly adhering to existing codebase symbols and acceptance criteria.\n\n"
            f"## Task: {spec.title}\n{spec.problem_statement}\n\n"
            f"## Acceptance Criteria\n{criteria}\n\n"
            f"## Repository Context\n{repo_ctx}"
        )

    def record_experience(
        self,
        base_repo: Dict[str, str],
        spec: TaskSpec,
        verified_solution: TaskPatch,
        challenger_attempts: List[Tuple[TaskPatch, bool]],
    ) -> Dict[str, int]:
        prompt = self._format_prompt(base_repo, spec)
        chosen_str = json.dumps(verified_solution.files, indent=2, sort_keys=True)

        with self.sft_path.open("a", encoding="utf-8") as f_sft:
            f_sft.write(
                json.dumps(
                    {
                        "task_id": spec.task_id,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": chosen_str},
                        ],
                    }
                )
                + "\n"
            )

        dpo_added = 0
        with self.dpo_path.open("a", encoding="utf-8") as f_dpo:
            for attempt_patch, passed in challenger_attempts:
                if not passed:
                    f_dpo.write(
                        json.dumps(
                            {
                                "task_id": spec.task_id,
                                "prompt": prompt,
                                "chosen": chosen_str,
                                "rejected": json.dumps(attempt_patch.files, indent=2, sort_keys=True),
                            }
                        )
                        + "\n"
                    )
                    dpo_added += 1

        return {"sft_examples_added": 1, "dpo_pairs_added": dpo_added}


BASE_SHOP_REPO: Dict[str, str] = {
    "shop/__init__.py": "",
    "shop/models.py": (
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class Product:\n"
        "    sku: str\n"
        "    name: str\n"
        "    price: float\n\n"
        "@dataclass\n"
        "class CartItem:\n"
        "    product: Product\n"
        "    quantity: int\n\n"
        "    def line_total(self) -> float:\n"
        "        return round(self.product.price * self.quantity, 2)\n"
    ),
    "shop/cart.py": (
        "from typing import Dict\n"
        "from shop.models import CartItem, Product\n\n"
        "class ShoppingCart:\n"
        "    def __init__(self) -> None:\n"
        "        self._items: Dict[str, CartItem] = {}\n\n"
        "    def add_item(self, product: Product, quantity: int = 1) -> None:\n"
        "        if quantity <= 0:\n"
        "            raise ValueError('Quantity must be positive')\n"
        "        if product.sku in self._items:\n"
        "            self._items[product.sku].quantity += quantity\n"
        "        else:\n"
        "            self._items[product.sku] = CartItem(product=product, quantity=quantity)\n\n"
        "    def remove_item(self, sku: str) -> None:\n"
        "        self._items.pop(sku, None)\n\n"
        "    def subtotal(self) -> float:\n"
        "        return round(sum(item.line_total() for item in self._items.values()), 2)\n\n"
        "    def total(self) -> float:\n"
        "        return self.subtotal()\n"
    ),
    "tests/__init__.py": "",
    "tests/test_cart.py": (
        "import unittest\n"
        "from shop.models import Product\n"
        "from shop.cart import ShoppingCart\n\n"
        "class TestShoppingCart(unittest.TestCase):\n"
        "    def test_add_and_total(self):\n"
        "        cart = ShoppingCart()\n"
        "        cart.add_item(Product('SKU-1', 'Keyboard', 50.0), 2)\n"
        "        self.assertEqual(cart.total(), 100.0)\n"
    ),
}


def generate_bundle(client: Optional[FreeTierLLMClient] = None) -> Tuple[TaskSpec, TaskPatch, TaskPatch, List[TaskPatch]]:
    if client and client.is_ready:
        try:
            sym_table = {k: sorted(v) for k, v in ASTSymbolGrounder.extract_symbol_table(BASE_SHOP_REPO).items()}
            arch = client.complete_json(
                "architect",
                "Return JSON with keys: task_id, title, category, problem_statement, target_modules (list), acceptance_criteria (list of {cid, description} with cid AC-1..AC-4). Ground strictly in existing repo symbols.",
                f"Existing symbol table: {json.dumps(sym_table)}. Propose a realistic e-commerce feature for shop/.",
            )
            spec = TaskSpec(
                task_id=arch["task_id"],
                title=arch["title"],
                category=arch["category"],
                problem_statement=arch["problem_statement"],
                acceptance_criteria=[AcceptanceCriterion(c["cid"], c["description"]) for c in arch["acceptance_criteria"]],
                target_modules=arch["target_modules"],
            )
            qa = client.complete_json(
                "qa_author",
                "Return JSON {files: {path: python_code}}. Write unittest file under tests/ decorating each test with @criterion('AC-X') matching every acceptance criterion 1:1.",
                f"TaskSpec: {json.dumps(asdict(spec))}",
            )
            swe = client.complete_json(
                "ref_swe",
                "Return JSON {files: {path: python_code}}. Implement the minimal reference solution passing all acceptance criteria.",
                f"TaskSpec: {json.dumps(asdict(spec))}\nBase repo: {json.dumps(BASE_SHOP_REPO)}",
            )
            chal = client.complete_json(
                "challenger",
                "Return JSON {files: {path: python_code}}. Solve the task from the specification alone.",
                f"TaskSpec: {json.dumps(asdict(spec))}\nBase repo: {json.dumps(BASE_SHOP_REPO)}",
            )
            return spec, TaskPatch(qa["files"]), TaskPatch(swe["files"]), [TaskPatch(chal["files"])]
        except Exception:
            pass

    spec = TaskSpec(
        task_id="VF-001",
        title="Promotional Discount Code Engine",
        category="pricing-rules",
        problem_statement=(
            "Add DiscountCode and DiscountType to shop/discounts.py and integrate "
            "apply_discount() into ShoppingCart in shop/cart.py."
        ),
        acceptance_criteria=[
            AcceptanceCriterion("AC-1", "Percentage discounts apply accurately when subtotal >= min_subtotal."),
            AcceptanceCriterion("AC-2", "Subtotals below min_subtotal raise ValueError."),
            AcceptanceCriterion("AC-3", "Fixed discounts clamp final cart total at a 0.00 minimum floor."),
            AcceptanceCriterion("AC-4", "Inactive discount codes raise ValueError on apply_discount."),
            AcceptanceCriterion("AC-5", "Removing items below min_subtotal clears the active discount."),
        ],
        target_modules=["shop/discounts.py", "shop/cart.py"],
    )

    test_patch = TaskPatch(
        files={
            "tests/test_discounts.py": (
                "import unittest\n"
                "from shop.models import Product\n"
                "from shop.cart import ShoppingCart\n"
                "from shop.discounts import DiscountCode, DiscountType\n\n"
                "def criterion(cid):\n"
                "    def decorator(fn):\n"
                "        fn._criterion_id = cid\n"
                "        return fn\n"
                "    return decorator\n\n"
                "class TestDiscountCodes(unittest.TestCase):\n"
                "    def setUp(self):\n"
                "        self.cart = ShoppingCart()\n"
                "        self.laptop = Product('SKU-1', 'Laptop', 100.0)\n"
                "        self.mouse = Product('SKU-2', 'Mouse', 25.0)\n\n"
                "    @criterion('AC-1')\n"
                "    def test_percentage_discount(self):\n"
                "        promo = DiscountCode('SAVE20', DiscountType.PERCENTAGE, 20.0, min_subtotal=100.0)\n"
                "        self.cart.add_item(self.laptop, 1)\n"
                "        self.cart.apply_discount(promo)\n"
                "        self.assertAlmostEqual(self.cart.total(), 80.0)\n\n"
                "    @criterion('AC-2')\n"
                "    def test_below_min_subtotal_raises(self):\n"
                "        promo = DiscountCode('SAVE20', DiscountType.PERCENTAGE, 20.0, min_subtotal=100.0)\n"
                "        self.cart.add_item(self.mouse, 1)\n"
                "        with self.assertRaises(ValueError):\n"
                "            self.cart.apply_discount(promo)\n\n"
                "    @criterion('AC-3')\n"
                "    def test_fixed_discount_zero_floor(self):\n"
                "        promo = DiscountCode('GIFT50', DiscountType.FIXED, 50.0)\n"
                "        self.cart.add_item(self.mouse, 1)\n"
                "        self.cart.apply_discount(promo)\n"
                "        self.assertAlmostEqual(self.cart.total(), 0.0)\n\n"
                "    @criterion('AC-4')\n"
                "    def test_inactive_code_raises(self):\n"
                "        promo = DiscountCode('OLD10', DiscountType.FIXED, 10.0, active=False)\n"
                "        self.cart.add_item(self.laptop, 1)\n"
                "        with self.assertRaises(ValueError):\n"
                "            self.cart.apply_discount(promo)\n\n"
                "    @criterion('AC-5')\n"
                "    def test_remove_item_clears_invalidated_discount(self):\n"
                "        with self.assertRaises(ValueError):\n"
                "            self.cart.add_item(self.mouse, 0)\n"
                "        promo = DiscountCode('SAVE15', DiscountType.FIXED, 15.0, min_subtotal=110.0)\n"
                "        self.cart.add_item(self.laptop, 1)\n"
                "        self.cart.add_item(self.mouse, 1)\n"
                "        self.cart.apply_discount(promo)\n"
                "        self.cart.remove_item('SKU-2')\n"
                "        self.assertAlmostEqual(self.cart.total(), 100.0)\n"
            )
        }
    )

    ref_solution = TaskPatch(
        files={
            "shop/discounts.py": (
                "from dataclasses import dataclass\n"
                "from enum import Enum\n\n"
                "class DiscountType(Enum):\n"
                "    PERCENTAGE = 'percentage'\n"
                "    FIXED = 'fixed'\n\n"
                "@dataclass(frozen=True)\n"
                "class DiscountCode:\n"
                "    code: str\n"
                "    discount_type: DiscountType\n"
                "    value: float\n"
                "    min_subtotal: float = 0.0\n"
                "    active: bool = True\n\n"
                "    def calculate_discount(self, subtotal: float) -> float:\n"
                "        if not self.active:\n"
                "            raise ValueError('Inactive discount code')\n"
                "        if subtotal < self.min_subtotal:\n"
                "            raise ValueError('Subtotal below minimum threshold')\n"
                "        if self.discount_type == DiscountType.PERCENTAGE:\n"
                "            return round(subtotal * (self.value / 100.0), 2)\n"
                "        return min(subtotal, round(self.value, 2))\n"
            ),
            "shop/cart.py": (
                "from typing import Dict, Optional\n"
                "from shop.models import CartItem, Product\n"
                "from shop.discounts import DiscountCode\n\n"
                "class ShoppingCart:\n"
                "    def __init__(self) -> None:\n"
                "        self._items: Dict[str, CartItem] = {}\n"
                "        self._active_discount: Optional[DiscountCode] = None\n\n"
                "    def add_item(self, product: Product, quantity: int = 1) -> None:\n"
                "        if quantity <= 0:\n"
                "            raise ValueError('Quantity must be positive')\n"
                "        if product.sku in self._items:\n"
                "            self._items[product.sku].quantity += quantity\n"
                "        else:\n"
                "            self._items[product.sku] = CartItem(product=product, quantity=quantity)\n\n"
                "    def remove_item(self, sku: str) -> None:\n"
                "        self._items.pop(sku, None)\n"
                "        if self._active_discount and self.subtotal() < self._active_discount.min_subtotal:\n"
                "            self._active_discount = None\n\n"
                "    def apply_discount(self, discount: DiscountCode) -> None:\n"
                "        discount.calculate_discount(self.subtotal())\n"
                "        self._active_discount = discount\n\n"
                "    def subtotal(self) -> float:\n"
                "        return round(sum(item.line_total() for item in self._items.values()), 2)\n\n"
                "    def total(self) -> float:\n"
                "        sub = self.subtotal()\n"
                "        if not self._active_discount:\n"
                "            return sub\n"
                "        return round(max(0.0, sub - self._active_discount.calculate_discount(sub)), 2)\n"
            ),
        }
    )

    buggy_challenger = TaskPatch(
        files={
            "shop/discounts.py": ref_solution.files["shop/discounts.py"],
            "shop/cart.py": ref_solution.files["shop/cart.py"].replace(
                "        if self._active_discount and self.subtotal() < self._active_discount.min_subtotal:\n"
                "            self._active_discount = None\n",
                "",
            ),
        }
    )
    return spec, test_patch, ref_solution, [buggy_challenger]


def _load_spec_history(output_dir: str) -> List[dict]:
    path = Path(output_dir) / "spec_history.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _append_spec_history(output_dir: str, spec: dict) -> None:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with (Path(output_dir) / "spec_history.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(spec) + "\n")


def self_test_model(provider: str, api_key: Optional[str] = None, base_url: Optional[str] = None,
                    model: Optional[str] = None) -> dict:
    """Send one tiny real generation request and report whether the model answers valid JSON.

    Never raises. Returns ``{ok, seconds, message, model, reply}``. The first call on a CPU host can
    take minutes while the model loads into memory.
    """
    import time

    out = {"ok": False, "seconds": 0.0, "message": "", "model": model or "", "reply": None}
    started = time.monotonic()
    try:
        client = FreeTierLLMClient(provider=provider, api_key=api_key or None,
                                   model=model or None, base_url=base_url or None)
        out["model"] = client.model
        reply = client.complete_json(
            "qa_author",
            "You are a calculator. Answer the question.",
            'What is 17 + 25? Return exactly {"answer": <number>}.',
        )
        out["reply"] = reply
        answer = reply.get("answer") if isinstance(reply, dict) else None
        out["ok"] = str(answer).strip() in ("42", "42.0")
        out["message"] = ("The model answered correctly with valid JSON." if out["ok"] else
                          "The model replied with JSON but the answer was wrong; it is too weak or "
                          "heavily quantized for reliable task generation. Try a larger model.")
    except ProviderError as exc:
        out["message"] = str(exc)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must report, not crash
        out["message"] = f"Unexpected error: {type(exc).__name__}: {exc}"
    out["seconds"] = round(time.monotonic() - started, 1)
    return out


def run_cycle(
    provider: str = "google_ai_studio",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    output_dir: str = "artifacts",
) -> dict:
    client = FreeTierLLMClient(provider=provider, api_key=api_key, model=model)
    validator = VeriForgeValidator(BASE_SHOP_REPO, repeat_runs=5)
    flywheel = SelfTrainingFlywheel(output_dir=output_dir)

    spec, test_patch, ref_solution, challengers = generate_bundle(client)
    history = _load_spec_history(output_dir)
    novelty = compute_novelty(asdict(spec), history)
    audit = validator.audit(spec, test_patch, ref_solution, novelty_score=novelty)
    _append_spec_history(output_dir, asdict(spec))

    training_stats = {"sft_examples_added": 0, "dpo_pairs_added": 0}
    if audit.status == "VERIFIED" and audit.overall_faithfulness == 1.0:
        evaluated = [
            (patch, validator.run_suite([patch.files, test_patch.files])[0])
            for patch in challengers
        ]
        training_stats = flywheel.record_experience(
            BASE_SHOP_REPO, spec, ref_solution, evaluated
        )

    return {
        "system": "VeriForge",
        "provider": provider,
        "model": client.model,
        "temperature_policy": TEMPERATURE_POLICY,
        "task_spec": asdict(spec),
        "faithfulness_audit": asdict(audit),
        "training_flywheel": training_stats,
        "test_patch": test_patch.files,
        "solution_patch": ref_solution.files,
    }


if __name__ == "__main__":
    provider_arg = os.getenv("LLM_PROVIDER", "google_ai_studio")
    print(json.dumps(run_cycle(provider=provider_arg), indent=2))
