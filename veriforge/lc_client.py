"""LangChain chat-model backend for ``FreeTierLLMClient.complete_json``.

* ``ollama``  -> ``langchain_ollama.ChatOllama`` talking to Ollama's native API. This matters: the
  OpenAI-style ``/v1`` endpoint cannot set the context window, and Ollama's default (a few thousand
  tokens) silently truncates the repository we put in the prompt. ChatOllama sends ``num_ctx`` and
  ``format="json"`` with every request.
* everything else (Google AI Studio, Hugging Face, vLLM / llama.cpp / LM Studio)
  -> ``langchain_openai.ChatOpenAI`` pointed at the provider's OpenAI-compatible base URL.

Failures are converted to the same actionable ``ProviderError`` messages the urllib backend gives
(connection refused, wrong key, model not installed, timeout ...), so the UI does not change.
"""
import email.message
import io
import os
import socket
import urllib.error
import urllib.parse
from typing import Any, Optional

from veriforge.engine import (
    PROVIDER_NAMES,
    TEMPERATURE_POLICY,
    ProviderError,
    _safe_url,
    extract_json,
    translate_provider_error,
)

DEFAULT_NUM_CTX = 8192


def _num_ctx() -> int:
    try:
        return max(2048, int(os.getenv("OLLAMA_NUM_CTX", str(DEFAULT_NUM_CTX))))
    except ValueError:
        return DEFAULT_NUM_CTX


def _ollama_origin(chat_url: str) -> str:
    parts = urllib.parse.urlsplit(chat_url)
    return f"{parts.scheme}://{parts.netloc}"


def _openai_base_url(chat_url: str) -> str:
    return chat_url[: -len("/chat/completions")] if chat_url.endswith("/chat/completions") else chat_url


def build_chat_model(client: Any, temperature: float, seed: Optional[int]):
    """Create the LangChain chat model for this client's provider. Imports are lazy and explicit."""
    timeout = client._timeout()
    top_p = 0.95 if temperature > 0 else 1.0
    if client.provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise ProviderError(
                "langchain-ollama is not installed. Run: pip install langchain-ollama "
                "(or set VERIFORGE_LLM_BACKEND=urllib to use the built-in client).",
                kind="config", provider=client.provider,
            ) from exc
        kwargs = dict(
            model=client.model,
            base_url=_ollama_origin(client.base_url),
            temperature=temperature,
            top_p=top_p,
            num_ctx=_num_ctx(),
            format="json",
            client_kwargs={"timeout": timeout},
        )
        if seed is not None:
            kwargs["seed"] = seed
        return ChatOllama(**kwargs)

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ProviderError(
            "langchain-openai is not installed. Run: pip install langchain-openai "
            "(or set VERIFORGE_LLM_BACKEND=urllib to use the built-in client).",
            kind="config", provider=client.provider,
        ) from exc
    kwargs = dict(
        model=client.model,
        base_url=_openai_base_url(client.base_url),
        api_key=client.api_key or "not-needed",  # local servers ignore it; the SDK requires a value
        temperature=temperature,
        top_p=top_p,
        timeout=timeout,
        max_retries=0,  # retries are decided by us, never silently
    )
    if seed is not None:
        kwargs["seed"] = seed
    if client.provider != "openai_compatible":  # llama.cpp / vLLM builds differ on json mode
        kwargs["model_kwargs"] = {"response_format": {"type": "json_object"}}
    return ChatOpenAI(**kwargs)


def _chain_text(exc: BaseException) -> str:
    parts, seen = [], set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        parts.append(f"{type(exc).__name__}: {exc}")
        exc = exc.__cause__ or exc.__context__
    return " | ".join(parts).lower()


def to_provider_error(exc: BaseException, client: Any, timeout: float) -> ProviderError:
    """Map httpx / openai / ollama exceptions onto the project's ProviderError messages."""
    if isinstance(exc, ProviderError):
        return exc
    url = client.base_url
    status = getattr(exc, "status_code", None)
    if isinstance(status, int) and status >= 100:
        response = getattr(exc, "response", None)
        body = getattr(response, "text", None) or getattr(exc, "error", None) or str(exc)
        http_error = urllib.error.HTTPError(
            url, status, str(exc), email.message.Message(), io.BytesIO(str(body).encode("utf-8"))
        )
        return translate_provider_error(http_error, client.provider, url, client.model, timeout)

    text = _chain_text(exc)
    name = type(exc).__name__
    if "timeout" in name.lower() or "timed out" in text or isinstance(exc, TimeoutError):
        reason: BaseException = TimeoutError("timed out")
    elif "refused" in text or isinstance(exc, ConnectionRefusedError):
        reason = ConnectionRefusedError("connection refused")
    elif "name or service not known" in text or "nodename nor servname" in text \
            or "getaddrinfo" in text or "temporary failure in name resolution" in text:
        reason = socket.gaierror("name resolution failed")
    elif isinstance(exc, (ConnectionError, OSError)) or "connect" in name.lower() or "failed to connect" in text:
        # ollama-python raises a plain ConnectionError("Failed to connect to Ollama ...")
        reason = ConnectionRefusedError("connection refused") if client.provider == "ollama" else OSError(str(exc))
    else:
        return ProviderError(
            f"Unexpected error talking to {PROVIDER_NAMES.get(client.provider, client.provider)} "
            f"at {_safe_url(url)}: {name}: {exc}",
            kind="error", provider=client.provider, url=_safe_url(url),
        )
    return translate_provider_error(urllib.error.URLError(reason), client.provider, url, client.model, timeout)


def _message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):  # content blocks
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return str(content)


def langchain_complete_json(
    client: Any, role: str, system_prompt: str, user_prompt: str, seed: Optional[int] = None
) -> dict:
    """Same contract as the urllib path: one JSON object back, one retry for malformed output only."""
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as exc:
        raise ProviderError(
            "langchain-core is not installed. Run: pip install -r requirements.txt "
            "(or set VERIFORGE_LLM_BACKEND=urllib).", kind="config", provider=client.provider,
        ) from exc
    temperature = TEMPERATURE_POLICY[role]
    model = build_chat_model(client, temperature, seed)
    messages = [
        SystemMessage(content=system_prompt + "\nRespond with a single JSON object only."),
        HumanMessage(content=user_prompt),
    ]
    timeout = client._timeout()
    last_error: Optional[Exception] = None
    for _ in range(2):
        try:
            reply = model.invoke(messages)
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - every SDK has its own exception tree
            raise to_provider_error(exc, client, timeout) from exc
        try:
            return extract_json(_message_text(reply))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:  # JSONDecodeError is a ValueError
            last_error = exc
    raise ProviderError(
        f"Model did not return valid JSON: {last_error}. Small local models often struggle "
        "with this; try a larger or code-tuned model.",
        kind="bad_json", provider=client.provider, url=_safe_url(client.base_url),
    )
