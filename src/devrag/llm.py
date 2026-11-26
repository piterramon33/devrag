"""Optional Claude integration: generated answers and image-diagram captions.

devrag works without this module (answers are then extractive). Install the
``llm`` extra with ``uv sync --extra llm``. Credentials are resolved by the
Anthropic SDK from the environment; devrag never reads or stores them.
"""

from __future__ import annotations

import base64
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .config import Settings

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
        return self._run(
            "You describe software architecture diagrams precisely.",
            [image, {"type": "text", "text": _CAPTION_PROMPT}],
        )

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


class ClaudeImageCaptioner:
    """Turns image diagrams (PNG, JPEG, WebP, GIF) into searchable text with Claude vision."""

    def __init__(self, client: ClaudeClient) -> None:
        self._client = client
        self.name = f"claude:{client.model}"

    def caption(self, path: Path) -> str:
        return self._client.describe_image(path).text


def claude_available() -> bool:
    """True when the SDK is installed and credentials are present in the environment."""
    if importlib.util.find_spec("anthropic") is None:
        return False
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


def build_llm(settings: Settings) -> ClaudeClient | None:
    """Create the Claude client according to ``settings.llm`` (auto, claude or off)."""
    if settings.llm == "off":
        return None
    if settings.llm == "auto" and not claude_available():
        return None
    if settings.llm not in {"auto", "claude"}:
        raise ValueError(f"DEVRAG_LLM must be auto, claude or off (got '{settings.llm}').")
    return ClaudeClient(settings.model, settings.effort, refusal_fallback=settings.refusal_fallback)
