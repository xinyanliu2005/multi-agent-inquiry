"""LLM access. Graph nodes depend on the `LLMClient` protocol; `GeminiClient` implements it.

History contents are Gemini `Content` dicts in JSON mode, exactly as stored in state:
    {"role": "user" | "model", "parts": [{"text": ...}, {"function_call": ...,
     "thought_signature": "<base64>"}, {"function_response": {...}}, ...]}
They are passed to the SDK unchanged, so thought signatures round-trip byte-for-byte.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar, cast

import httpx
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from inquiry.config import Settings, ThinkingLevel

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

Outcome = Literal["ok", "max_tokens", "blocked", "error"]
ToolMode = Literal["AUTO", "NONE"]

_THINKING: dict[str, types.ThinkingLevel] = {
    "minimal": types.ThinkingLevel.MINIMAL,
    "low": types.ThinkingLevel.LOW,
    "medium": types.ThinkingLevel.MEDIUM,
    "high": types.ThinkingLevel.HIGH,
}

# Finish reasons that mean "the model declined / content was filtered".
_BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "MODEL_ARMOR"}
# Finish reasons that indicate a broken turn. MISSING_THOUGHT_SIGNATURE means our history
# handling is wrong and must be treated as a bug.
_ERRORS = {
    "MALFORMED_FUNCTION_CALL",
    "UNEXPECTED_TOOL_CALL",
    "TOO_MANY_TOOL_CALLS",
    "MISSING_THOUGHT_SIGNATURE",
    "MALFORMED_RESPONSE",
    "LANGUAGE",
    "OTHER",
}


class LLMError(Exception):
    """A failed LLM call, classified so callers can pick a user-facing message."""

    def __init__(
        self,
        kind: Literal["quota", "unavailable", "bad_request", "config", "bad_output"],
        detail: str,
    ) -> None:
        super().__init__(f"{kind}: {detail}")
        self.kind = kind
        self.detail = detail


@dataclass(frozen=True)
class ModelTurn:
    content: dict[str, Any]  # {"role": "model", "parts": [...]}, JSON-mode, ready for state
    finish_reason: str
    outcome: Outcome
    model: str
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def function_calls(self) -> list[dict[str, Any]]:
        return [p["function_call"] for p in self.content.get("parts", []) if "function_call" in p]


class LLMClient(Protocol):
    @property
    def configured(self) -> bool: ...

    async def stream_turn(
        self,
        *,
        label: str,
        model: str,
        system: str,
        tools: Sequence[dict[str, Any]],
        contents: list[dict[str, Any]],
        thinking: ThinkingLevel,
        on_text: Callable[[str], None],
        tool_mode: ToolMode = "AUTO",
    ) -> ModelTurn: ...

    async def generate_json(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        schema: type[T],
        thinking: ThinkingLevel,
    ) -> T: ...


class PartAccumulator:
    """Builds one model Content from streamed chunks without damaging thought signatures.

    Rules (from the Gemini thought-signature docs): never merge a part that carries a
    `thought_signature` with any other part, and never drop one, even if its text is empty
    (the signature often arrives on a final empty-text part). Adjacent plain text parts with
    no signature are concatenated, which is what a non-streamed response would contain.
    """

    def __init__(self) -> None:
        self.parts: list[dict[str, Any]] = []

    @staticmethod
    def _plain_text(part: dict[str, Any]) -> bool:
        return "text" in part and set(part) <= {"text", "thought"}

    def add(self, part: dict[str, Any]) -> None:
        if self._plain_text(part) and part["text"] == "":
            return  # empty, unsigned: carries nothing
        if (
            self.parts
            and self._plain_text(part)
            and self._plain_text(self.parts[-1])
            and bool(self.parts[-1].get("thought")) == bool(part.get("thought"))
        ):
            prev = self.parts[-1]
            self.parts[-1] = {**prev, "text": prev["text"] + part["text"]}
        else:
            self.parts.append(part)

    @property
    def empty(self) -> bool:
        return not self.parts


def _strip_titles(schema: Any) -> Any:
    """Pydantic adds `title` everywhere; Gemini only needs the structural keywords."""
    if isinstance(schema, dict):
        return {k: _strip_titles(v) for k, v in schema.items() if k != "title"}
    if isinstance(schema, list):
        return [_strip_titles(v) for v in schema]
    return schema


def _as_sdk(contents: list[dict[str, Any]]) -> types.ContentListUnionDict:
    """Our stored dicts are valid ContentDicts; the SDK's TypedDicts just can't see that."""
    return cast(types.ContentListUnionDict, contents)


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    return _strip_titles(model.model_json_schema())


class GeminiClient:
    """`LLMClient` backed by the official google-genai SDK (generateContent API).

    - One SDK client per process (created lazily so the app can boot without a key).
    - SDK-level retries for 408/5xx; 429 is NOT retried in place (free-tier daily quotas
      don't recover in seconds) but retried once on `fallback_model`.
    - Automatic function calling is disabled: the graph owns the tool loop.
    """

    def __init__(
        self,
        *,
        api_key: str | None,
        fallback_model: str = "",
        max_output_tokens: int = 16384,
        timeout_s: float = 90.0,
        retry_attempts: int = 3,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key
        self._fallback_model = fallback_model
        self._max_output_tokens = max_output_tokens
        self._http_options = types.HttpOptions(
            timeout=int(timeout_s * 1000),
            retry_options=types.HttpRetryOptions(
                attempts=retry_attempts, http_status_codes=[408, 500, 502, 503, 504]
            ),
            httpx_async_client=http_client,
        )
        self._client: genai.Client | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> GeminiClient:
        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
        return cls(
            api_key=key,
            fallback_model=settings.model_fallback,
            max_output_tokens=settings.llm_max_output_tokens,
            timeout_s=settings.llm_timeout_s,
            retry_attempts=settings.llm_retry_attempts,
        )

    @property
    def configured(self) -> bool:
        return bool(self._api_key)

    def _sdk(self) -> genai.Client:
        if not self._api_key:
            raise LLMError("config", "GEMINI_API_KEY is not set (see .env.example)")
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key, http_options=self._http_options)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aio.aclose()

    # -- calls -------------------------------------------------------------------------

    async def stream_turn(
        self,
        *,
        label: str,
        model: str,
        system: str,
        tools: Sequence[dict[str, Any]],
        contents: list[dict[str, Any]],
        thinking: ThinkingLevel,
        on_text: Callable[[str], None],
        tool_mode: ToolMode = "AUTO",
    ) -> ModelTurn:
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[
                types.Tool(function_declarations=[types.FunctionDeclaration(**t) for t in tools])
            ]
            if tools
            else None,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode(tool_mode)
                )
            )
            if tools
            else None,
            thinking_config=types.ThinkingConfig(thinking_level=_THINKING[thinking]),
            max_output_tokens=self._max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        async def attempt(use_model: str) -> ModelTurn:
            acc = PartAccumulator()
            finish = "FINISH_REASON_UNSPECIFIED"
            usage: dict[str, Any] = {}
            prompt_blocked = False
            stream = await self._sdk().aio.models.generate_content_stream(
                model=use_model, contents=_as_sdk(contents), config=config
            )
            async for chunk in stream:
                if chunk.prompt_feedback and chunk.prompt_feedback.block_reason:
                    prompt_blocked = True
                if chunk.usage_metadata:
                    usage = chunk.usage_metadata.model_dump(mode="json", exclude_none=True)
                if not chunk.candidates:
                    continue
                cand = chunk.candidates[0]
                if cand.content and cand.content.parts:
                    for part in cand.content.parts:
                        acc.add(part.model_dump(mode="json", exclude_none=True))
                        if part.text and not part.thought:
                            on_text(part.text)
                if cand.finish_reason:
                    finish = cand.finish_reason.value
            outcome: Outcome = "ok"
            if prompt_blocked or finish in _BLOCKED:
                outcome = "blocked"
            elif finish in _ERRORS or acc.empty:
                outcome = "error"
            elif finish == "MAX_TOKENS":
                outcome = "max_tokens"
            log.info(
                "llm.turn label=%s model=%s finish=%s outcome=%s prompt=%s cached=%s out=%s",
                label,
                use_model,
                finish,
                outcome,
                usage.get("prompt_token_count"),
                usage.get("cached_content_token_count"),
                usage.get("candidates_token_count"),
            )
            return ModelTurn(
                content={"role": "model", "parts": acc.parts},
                finish_reason=finish,
                outcome=outcome,
                model=use_model,
                usage=usage,
            )

        return await self._with_fallback(label, model, attempt)

    async def generate_json(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        schema: type[T],
        thinking: ThinkingLevel,
    ) -> T:
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            response_json_schema=json_schema_for(schema),
            thinking_config=types.ThinkingConfig(thinking_level=_THINKING[thinking]),
            max_output_tokens=4096,
        )

        async def attempt(use_model: str) -> T:
            resp = await self._sdk().aio.models.generate_content(
                model=use_model, contents=_as_sdk(contents), config=config
            )
            text = resp.text
            if not text:
                raise LLMError("bad_output", f"{label}: empty structured response")
            try:
                return schema.model_validate_json(text)
            except ValidationError as e:
                raise LLMError(
                    "bad_output", f"{label}: schema mismatch: {e.error_count()} errors"
                ) from e

        return await self._with_fallback(label, model, attempt)

    async def _with_fallback[R](
        self, label: str, model: str, attempt: Callable[[str], Awaitable[R]]
    ) -> R:
        try:
            try:
                return await attempt(model)
            except errors.ClientError as e:
                fb = self._fallback_model
                if e.code == 429 and fb and fb != model:
                    log.warning("llm.quota label=%s model=%s -> fallback %s", label, model, fb)
                    return await attempt(fb)
                raise
        # Most specific first: quota, other 4xx, 5xx (after SDK retries), transport.
        except errors.ClientError as e:
            if e.code == 429:
                raise LLMError("quota", f"{label}: {e.status}") from e
            log.error("llm.bad_request label=%s code=%s msg=%s", label, e.code, e.message)
            raise LLMError("bad_request", f"{label}: {e.code} {e.status}") from e
        except errors.ServerError as e:
            raise LLMError("unavailable", f"{label}: {e.code} {e.status}") from e
        except httpx.TransportError as e:
            raise LLMError("unavailable", f"{label}: {type(e).__name__}") from e
