"""Optional LLM integrations: generated answers and image-diagram captions.

devrag works without this module (answers are then extractive). Two providers
are supported, each behind its own optional extra:

* Claude: ``uv sync --extra llm``, credentials in ``ANTHROPIC_API_KEY``.
* Gemini: ``uv sync --extra gemini``, credentials in ``GEMINI_API_KEY``.

Credentials are resolved by the provider's SDK from the environment; devrag
never reads or stores them.
"""

from __future__ import annotations

import base64
import importlib.util
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_TIMEOUT, DEFAULT_MODEL, Settings

_CAPTION_SYSTEM = "You describe software architecture diagrams precisely."
# Server-side Gemini errors worth a short retry. 504 is not one of them: it means the
# request ran into the time limit devrag itself set, so a retry would wait just as long.
_GEMINI_TRANSIENT = frozenset({500, 502, 503})
# HTTP-library errors (httpx and its forks) for a connection dropped before a reply.
_DROPPED_CONNECTION = frozenset({"RemoteProtocolError", "ConnectError", "ReadError", "WriteError"})
# Gemini finish reasons that mean the model withheld its answer.
_GEMINI_DECLINED = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE"}
)
# Models that accept the server-side refusal fallback (see README, "Using Claude").
_FALLBACK_MODELS = frozenset(
    {
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
        "claude-fable-5-2",
        "claude-fable-5-1",
    }
)
_FALLBACK_BETA = "server-side-fallback-2026-07-01"
_MEDIA_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
                ".webp": "image/webp", ".gif": "image/gif"}  # fmt: skip
_CAPTION_PROMPT = (
    "Describe this architecture diagram so it can be found by a search index. "
    "First list every component by its label. Then list every connection on its own line as "
    "'Source -> Target: label'. Then list groupings or boundaries and any notable annotations. "
    "Use only what is visible in the image. Plain text, no preamble."
)


class LLMError(RuntimeError):
    """The model call failed or was declined. Callers fall back to extractive answers."""


@dataclass
class Completion:
    text: str
    truncated: bool = False


class LLMClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> Completion: ...


class ClaudeClient:
    provider = "claude"

    def __init__(
        self,
        model: str,
        effort: str = "medium",
        max_tokens: int = 16000,
        refusal_fallback: bool = True,
        client: Any | None = None,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise LLMError(
                "Claude support needs an optional dependency. From a clone of the repository "
                'run: uv sync --extra llm (or: pip install -e ".[llm]")'
            ) from exc
        self._anthropic = anthropic
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.refusal_fallback = refusal_fallback and model in _FALLBACK_MODELS
        try:
            self._client = client or anthropic.Anthropic()
        except anthropic.AnthropicError as exc:
            raise LLMError(f"Could not create the Claude client: {exc}") from exc

    def complete(self, system: str, user: str) -> Completion:
        return self._run(system, [{"type": "text", "text": user}])

    def describe_image(self, path: Path) -> Completion:
        media_type = _MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None:
            raise LLMError(f"Unsupported image type: {path.suffix}")
        data = base64.standard_b64encode(path.read_bytes()).decode("ascii")
        image = {
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": data},
        }
        return self._run(_CAPTION_SYSTEM, [image, {"type": "text", "text": _CAPTION_PROMPT}])

    def _run(self, system: str, content: list[dict[str, Any]]) -> Completion:
        anthropic = self._anthropic
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": self.effort},
        }
        try:
            if self.refusal_fallback:
                # If a safety classifier declines the request, the API re-runs it on a
                # fallback model inside the same call instead of returning nothing.
                stream = self._client.beta.messages.stream(
                    betas=[_FALLBACK_BETA], fallbacks="default", **request
                )
            else:
                stream = self._client.messages.stream(**request)
            with stream as events:
                message = events.get_final_message()
        except anthropic.AuthenticationError as exc:
            raise LLMError("Claude rejected the credentials. Check ANTHROPIC_API_KEY.") from exc
        except anthropic.PermissionDeniedError as exc:
            raise LLMError(f"The credentials cannot use model '{self.model}'.") from exc
        except anthropic.NotFoundError as exc:
            raise LLMError(f"Model '{self.model}' was not found. Check DEVRAG_MODEL.") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError("Claude rate limit reached. Try again shortly.") from exc
        except anthropic.BadRequestError as exc:
            raise LLMError(f"Claude rejected the request: {exc.message}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Claude API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError("Could not reach the Claude API. Check the network connection.") from exc
        except anthropic.AnthropicError as exc:
            raise LLMError(f"Claude call failed: {exc}") from exc

        if message.stop_reason == "refusal":
            raise LLMError("Claude declined to answer this request.")
        text = "".join(block.text for block in message.content if block.type == "text").strip()
        if not text:
            raise LLMError("Claude returned no text.")
        return Completion(text, truncated=message.stop_reason == "max_tokens")


class GeminiClient:
    """Google Gemini through the ``google-genai`` SDK (Gemini Developer API)."""

    provider = "gemini"

    def __init__(
        self,
        model: str,
        max_tokens: int = 16000,
        client: Any | None = None,
        retries: int = 2,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = DEFAULT_GEMINI_TIMEOUT,
    ) -> None:
        self.retries = retries
        # Zero or less would mean "no limit" to the SDK, which is the hang this prevents.
        self.timeout = timeout if timeout > 0 else DEFAULT_GEMINI_TIMEOUT
        self._sleep = sleep
        try:
            from google import genai
            from google.genai import errors, types
        except ImportError as exc:
            raise LLMError(
                "Gemini support needs an optional dependency. From a clone of the repository "
                'run: uv sync --extra gemini (or: pip install -e ".[gemini]")'
            ) from exc
        self._errors = errors
        self._types = types
        self.model = model
        self.max_tokens = max_tokens
        try:
            # Reads GEMINI_API_KEY (or GOOGLE_API_KEY) from the environment.
            self._client = client or genai.Client()
        except (ValueError, errors.APIError) as exc:
            raise LLMError(f"Could not create the Gemini client: {exc}") from exc

    def complete(self, system: str, user: str) -> Completion:
        return self._run(system, [user])

    def describe_image(self, path: Path) -> Completion:
        media_type = _MEDIA_TYPES.get(path.suffix.lower())
        if media_type is None:
            raise LLMError(f"Unsupported image type: {path.suffix}")
        image = self._types.Part.from_bytes(data=path.read_bytes(), mime_type=media_type)
        return self._run(_CAPTION_SYSTEM, [image, _CAPTION_PROMPT])

    def _run(self, system: str, contents: list[Any]) -> Completion:
        config = self._types.GenerateContentConfig(
            system_instruction=system,
            max_output_tokens=self.max_tokens,
            # The SDK sets no time limit of its own, so a stalled request would block
            # the caller forever. The SDK takes the limit in milliseconds.
            http_options=self._types.HttpOptions(timeout=int(self.timeout * 1000)),
        )
        slow = (
            f"Gemini did not answer within {self.timeout:g} seconds. Try again, "
            "or raise DEVRAG_GEMINI_TIMEOUT."
        )
        response = None
        for attempt in range(self.retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
                break
            except self._errors.APIError as exc:
                if exc.code in _GEMINI_TRANSIENT and attempt < self.retries:
                    # "Model is overloaded" and other server-side blips usually clear in
                    # seconds, so wait briefly (2s, then 8s) and try again.
                    self._sleep(2.0 * (attempt + 1) ** 2)
                    continue
                if exc.code in (401, 403):
                    raise LLMError("Gemini rejected the API key. Check GEMINI_API_KEY.") from exc
                if exc.code == 404:
                    raise LLMError(
                        f"Model '{self.model}' was not found. Check DEVRAG_MODEL."
                    ) from exc
                if exc.code == 429:
                    raise LLMError(
                        "Gemini rate limit or quota reached. Try again shortly."
                    ) from exc
                if exc.code == 503:
                    raise LLMError(
                        f"Gemini model '{self.model}' is overloaded (tried {attempt + 1} times). "
                        "Try again in a minute, or set DEVRAG_MODEL to another Gemini model."
                    ) from exc
                if exc.code == 504:
                    raise LLMError(slow) from exc
                raise LLMError(f"Gemini API error {exc.code}: {exc.message}") from exc
            except Exception as exc:
                # Transport failures (DNS, TLS, timeouts) surface as the HTTP library's own
                # exceptions. Whatever the cause, the caller can still answer extractively.
                if isinstance(exc, TimeoutError) or "Timeout" in type(exc).__name__:
                    raise LLMError(slow) from exc
                if type(exc).__name__ in _DROPPED_CONNECTION and attempt < self.retries:
                    # A connection cut before any reply (seen live on a flaky network)
                    # usually works on the next try, like an overloaded model.
                    self._sleep(2.0 * (attempt + 1) ** 2)
                    continue
                raise LLMError(f"Could not reach the Gemini API: {type(exc).__name__}") from exc

        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and getattr(feedback, "block_reason", None):
            raise LLMError("Gemini declined to answer this request.")
        candidate = (getattr(response, "candidates", None) or [None])[0]
        finish = getattr(candidate, "finish_reason", None)
        finish_name = getattr(finish, "name", None) or str(finish or "")
        text = (response.text or "").strip()
        if not text:
            if finish_name in _GEMINI_DECLINED:
                raise LLMError("Gemini declined to answer this request.")
            raise LLMError("Gemini returned no text.")
        return Completion(text, truncated=finish_name == "MAX_TOKENS")


class VisionCaptioner:
    """Turns image diagrams (PNG, JPEG, WebP, GIF) into searchable text with a vision model."""

    def __init__(self, client: ClaudeClient | GeminiClient) -> None:
        self._client = client
        self.name = f"{client.provider}:{client.model}"

    def caption(self, path: Path) -> str:
        return self._client.describe_image(path).text


def claude_available() -> bool:
    """True when the Anthropic SDK is installed and credentials are in the environment."""
    if importlib.util.find_spec("anthropic") is None:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def gemini_available() -> bool:
    """True when the Google Gen AI SDK is installed and an API key is in the environment."""
    try:
        installed = importlib.util.find_spec("google.genai") is not None
    except ModuleNotFoundError:
        installed = False
    return installed and bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def build_llm(settings: Settings) -> ClaudeClient | GeminiClient | None:
    """Create the client named by ``settings.llm``: auto, claude, gemini or off.

    ``auto`` picks whichever provider has credentials in the environment, preferring
    Claude when both do, and stays extractive when neither does.
    """
    choice = settings.llm
    if choice == "auto":
        choice = "claude" if claude_available() else "gemini" if gemini_available() else "off"
    if choice == "off":
        return None
    if choice == "claude":
        return ClaudeClient(
            settings.model or DEFAULT_MODEL,
            settings.effort,
            refusal_fallback=settings.refusal_fallback,
        )
    if choice == "gemini":
        return GeminiClient(settings.model or DEFAULT_GEMINI_MODEL, timeout=settings.gemini_timeout)
    raise ValueError(f"DEVRAG_LLM must be auto, claude, gemini or off (got '{settings.llm}').")
