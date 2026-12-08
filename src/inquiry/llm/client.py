"""LLM access. Graph nodes depend on the `LLMClient` protocol; `GeminiClient` implements it.

History contents are Gemini `Content` dicts in JSON mode, exactly as stored in state:
    {"role": "user" | "model", "parts": [{"text": ...}, {"function_call": ...,
     "thought_signature": "<base64>"}, {"function_response": {...}}, ...]}
They are passed to the SDK unchanged, so thought signatures round-trip byte-for-byte.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import re
import statistics
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, TypeVar, cast

import httpx

try:  # The SDK's default transport is `httpx2`, whose exceptions don't subclass httpx's.
    import httpx2

    _TIMEOUTS: tuple[type[Exception], ...] = (
        httpx.TimeoutException,
        httpx2.TimeoutException,
        TimeoutError,  # our own asyncio deadlines
    )
    _TRANSPORT: tuple[type[Exception], ...] = (httpx.TransportError, httpx2.TransportError)
except ImportError:  # pragma: no cover - depends on the installed SDK
    _TIMEOUTS = (httpx.TimeoutException, TimeoutError)
    _TRANSPORT = (httpx.TransportError,)
from google import genai
from google.auth import exceptions as auth_errors
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from inquiry.config import Settings, ThinkingLevel
from inquiry.db.model_usage import UsageRecorder

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

Outcome = Literal["ok", "max_tokens", "blocked", "error"]
# ANY = must call one of `allowed_tools`; VALIDATED = may answer in text or call one of
# `allowed_tools` (used to keep a tool out of one call without forcing any call).
ToolMode = Literal["AUTO", "NONE", "ANY", "VALIDATED"]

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


OVERLOAD_COOLDOWN_S = 600.0  # move a model to the back of the chain this long after a 5xx/timeout
STREAM_TOTAL_S = 180.0  # hard cap on one streamed turn
QUOTA_COOLDOWN_S = 600.0  # ... and this long after a 429
FALLBACK_BUDGET_S = 75.0  # don't start another model in the chain after this much waiting
# Hedging: if a model hasn't started answering (first chunk; a whole reply for non-streamed
# calls) by about its own 90th-percentile time, the next model starts alongside it and the
# first to answer wins. Measured 2026-11-28 on the free tier: gemini-3.8-flash queued for
# 52-280 s before its first chunk (thinking was only 150-600 tokens), while Flash-Lite
# answered in 1.2-2.6 s; waiting out a 30 s first-chunk deadline before falling back was
# most of a slow turn.
HEDGE_MIN_SAMPLES = 5  # below this, use the configured default delay
HEDGE_FLOOR_S = 2.0  # never hedge sooner than this
HEDGE_P90_FACTOR = 1.25
HEDGE_WINDOW = 30  # recent start latencies kept per (model, kind)
SLOW_COOLDOWN_S = 120.0  # a model that lost a race goes to the back of the chain this long
MAX_QUOTA_COOLDOWN_S = 26 * 3600.0  # never trust a RetryInfo beyond a day and a bit


def quota_of(e: BaseException) -> tuple[float | None, bool, int | None]:
    """(retry after seconds, per-day quota?, the quota's limit) from a 429's google.rpc
    details. Seen 2026-11-29 on the free tier: a QuotaFailure with quotaId
    "GenerateRequestsPerDayPerProjectPerModel-FreeTier", quotaValue "20", and a RetryInfo
    of "69063s" (until the Pacific-midnight reset)."""
    details = getattr(e, "details", None)
    err = details.get("error", details) if isinstance(details, dict) else {}
    retry, per_day, limit = None, False, None
    for d in (err or {}).get("details") or []:
        kind = str(d.get("@type", ""))
        if kind.endswith("RetryInfo"):
            match = re.fullmatch(r"\s*([\d.]+)s\s*", str(d.get("retryDelay", "")))
            retry = float(match.group(1)) if match else None
        elif kind.endswith("QuotaFailure"):
            for v in d.get("violations") or []:
                per_day = per_day or "PerDay" in str(v.get("quotaId", ""))
                with contextlib.suppress(TypeError, ValueError):
                    limit = int(v.get("quotaValue"))
    return retry, per_day, limit


class _Superseded(Exception):
    """Another model answered first; this attempt's result is discarded."""


Claim = Callable[[], bool]  # an attempt calls it when it starts answering; False = it lost


class _RetryableResult(Exception):
    """A usable but failed result (empty or malformed turn): try the next model in the
    chain, and return this result only if every model fails."""

    def __init__(self, result: object, reason: str) -> None:
        super().__init__(reason)
        self.result = result
        self.reason = reason


class LLMError(Exception):
    """A failed LLM call, classified so callers can pick a user-facing message."""

    def __init__(
        self,
        kind: Literal["quota", "unavailable", "bad_request", "config", "bad_output", "blocked"],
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


@dataclass(frozen=True)
class UploadedFile:
    """A file ready to attach to a request. On the Gemini API it is a Files API upload,
    which expires (48 h), so callers persist `uri`, `name` and `expires_at`. Vertex AI has
    no Files API, so there it is the bytes themselves, sent inline (`data`; `name` empty,
    nothing to persist or delete). Either way it only goes into stateless side calls,
    never into the shared history."""

    uri: str
    name: str  # resource name, e.g. "files/abc123", needed to delete it ("" when inline)
    mime_type: str
    expires_at: datetime | None
    data: bytes | None = None

    @classmethod
    def inline(cls, data: bytes, mime_type: str) -> UploadedFile:
        return cls(uri="", name="", mime_type=mime_type, expires_at=None, data=data)

    def part(self) -> dict[str, Any]:
        if self.data is not None:
            return {"inline_data": {"data": self.data, "mime_type": self.mime_type}}
        return {"file_data": {"file_uri": self.uri, "mime_type": self.mime_type}}


class LLMClient(Protocol):
    @property
    def configured(self) -> bool: ...

    @property
    def files_api(self) -> bool:
        """True when uploads are Files API references (Gemini API), False when they are
        sent inline (Vertex AI)."""
        ...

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
        allowed_tools: Sequence[str] = (),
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
        max_output_tokens: int | None = None,
    ) -> T: ...

    async def generate_text(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        thinking: ThinkingLevel,
    ) -> str: ...

    async def upload_file(
        self, *, data: bytes, mime_type: str, display_name: str
    ) -> UploadedFile: ...

    async def delete_file(self, name: str) -> None: ...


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

    @property
    def answerless(self) -> bool:
        """No function call and no visible text: nothing for the graph or the patient (for
        example a lone signed empty-text part finishing STOP). Defensive, not observed: such
        a turn counts as an error, so the next model is tried or the canned reply ends the
        turn, instead of a blank message."""
        for part in self.parts:
            if "function_call" in part:
                return False
            if str(part.get("text", "")).strip() and not part.get("thought"):
                return False
        return True


def _simplify(node: Any, defs: dict[str, Any], *, in_properties: bool = False) -> Any:
    """Inline `$ref`s to `$defs` and drop Pydantic's `title` keywords (but never a *field*
    that happens to be named "title"), leaving the plain structural JSON Schema."""
    if isinstance(node, list):
        return [_simplify(v, defs) for v in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node and not in_properties:
        target = defs[node["$ref"].rsplit("/", 1)[-1]]
        merged = {**target, **{k: v for k, v in node.items() if k != "$ref"}}
        return _simplify(merged, defs)
    out: dict[str, Any] = {}
    for key, value in node.items():
        if key == "$defs":
            continue
        if key == "title" and not in_properties and isinstance(value, str):
            continue
        out[key] = _simplify(value, defs, in_properties=(key == "properties"))
    return out


async def _with_deadlines[C](
    stream: AsyncIterator[C], *, first_s: float, idle_s: float, total_s: float
) -> AsyncIterator[C]:
    """Yield from `stream`, raising TimeoutError if the first chunk takes longer than
    `first_s`, any later gap exceeds `idle_s`, or the whole stream exceeds `total_s`.
    (httpx's read timeout alone is defeated by keep-alive bytes on a stalled stream.)"""
    it = aiter(stream)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_s
    wait = first_s
    while True:
        remaining = deadline - loop.time()
        if remaining <= 0:
            raise TimeoutError("stream exceeded its total deadline")
        try:
            chunk = await asyncio.wait_for(anext(it), timeout=min(wait, remaining))
        except StopAsyncIteration:
            return
        yield chunk
        wait = idle_s


def _as_sdk(contents: list[dict[str, Any]]) -> types.ContentListUnionDict:
    """Our stored dicts are valid ContentDicts; the SDK's TypedDicts just can't see that."""
    return cast(types.ContentListUnionDict, contents)


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    return _simplify(schema, schema.get("$defs", {}))


class GeminiClient:
    """`LLMClient` backed by the official google-genai SDK (generateContent API).

    - One SDK client per process (created lazily so the app can boot without a key).
    - SDK-level retries for 408/500/502/504. Quota (429), overload (503) and timeouts are
      not retried on the same model: the call moves down the `fallback_models` chain, one
      try per model, as long as no text has been streamed yet (see `_with_fallback`).
    - Automatic function calling is disabled: the graph owns the tool loop.
    """

    def __init__(
        self,
        *,
        api_key: str | None,
        vertex_project: str = "",
        vertex_location: str = "global",
        vertex_credentials: Any = None,  # None = Application Default Credentials
        fallback_models: Sequence[str] = (),
        max_output_tokens: int = 16384,
        timeout_s: float = 40.0,
        first_chunk_timeout_s: float = 30.0,
        retry_attempts: int = 1,
        http_client: httpx.AsyncClient | None = None,
        hedge_after_s: float = 8.0,
    ) -> None:
        self._api_key = api_key
        # Vertex AI when a project is given (Application Default Credentials, no key).
        self._vertex = (vertex_project, vertex_location) if vertex_project else None
        self._vertex_credentials = vertex_credentials
        # Hard deadlines on top of httpx's per-read timeout: a queued request on an
        # overloaded model can keep the connection alive for minutes without answering.
        self._timeout_s = timeout_s
        self._first_chunk_timeout_s = first_chunk_timeout_s
        self._fallbacks = tuple(m for m in fallback_models if m)
        self._max_output_tokens = max_output_tokens
        self._http_options = types.HttpOptions(
            timeout=int(timeout_s * 1000),
            retry_options=types.HttpRetryOptions(
                # 503 (high demand) and 429 are NOT retried on the same model: we go
                # straight to the next model in the chain instead (see _with_fallback).
                attempts=retry_attempts,
                http_status_codes=[408, 500, 502, 504],
            ),
            httpx_async_client=http_client,
        )
        self._client: genai.Client | None = None
        # Circuit breaker: model -> monotonic time until which it goes to the back of the
        # chain (an overloaded model can take 10-40 s just to answer 503).
        self._cooldown_until: dict[str, float] = {}
        # Hedging: default delay before a backup model starts (0 disables), and recent
        # start latencies per (model, "stream" | "call") to learn each model's normal.
        self._hedge_after_s = hedge_after_s
        self._starts: dict[tuple[str, str], deque[float]] = {}
        self._usage: UsageRecorder | None = None  # db/model_usage.py, wired in the lifespan
        # Per-minute limits learned from 429s, and this process's recent sends per model:
        # a model already at its limit this minute goes to the back of the chain rather
        # than being sent a request that would 429 (free-tier limits are a few a minute).
        self._rpm_limit: dict[str, int] = {}
        self._sent: dict[str, deque[float]] = {}

    def attach_usage(self, recorder: UsageRecorder) -> None:
        self._usage = recorder

    def mark_exhausted(self, model: str, until: datetime) -> None:
        """Skip `model` (back of the chain) until `until`: its daily quota is gone, as
        another worker or an earlier run of this one recorded."""
        left = (until - datetime.now(UTC)).total_seconds()
        if left > 0:
            self._cooldown_until[model] = max(
                self._cooldown_until.get(model, 0), time.monotonic() + left
            )

    @classmethod
    def from_settings(cls, settings: Settings) -> GeminiClient:
        vertex = settings.gemini_backend == "vertex"
        key = settings.gemini_api_key.get_secret_value() if settings.gemini_api_key else None
        return cls(
            api_key=None if vertex else key,
            vertex_project=settings.vertex_project if vertex else "",
            vertex_location=settings.vertex_location,
            fallback_models=settings.fallback_models,
            max_output_tokens=settings.llm_max_output_tokens,
            timeout_s=settings.llm_timeout_s,
            first_chunk_timeout_s=settings.llm_first_chunk_timeout_s,
            retry_attempts=settings.llm_retry_attempts,
            hedge_after_s=settings.llm_hedge_after_s,
        )

    @property
    def configured(self) -> bool:
        return bool(self._api_key or self._vertex)

    @property
    def files_api(self) -> bool:
        return self._vertex is None

    def _sdk(self) -> genai.Client:
        if self._client is None:
            if self._vertex:
                project, location = self._vertex
                self._client = genai.Client(
                    vertexai=True,
                    project=project,
                    location=location,
                    credentials=self._vertex_credentials,
                    http_options=self._http_options,
                )
            elif self._api_key:
                self._client = genai.Client(api_key=self._api_key, http_options=self._http_options)
            else:
                raise LLMError(
                    "config",
                    "GEMINI_API_KEY is not set (or GEMINI_BACKEND=vertex with VERTEX_PROJECT)",
                )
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
        allowed_tools: Sequence[str] = (),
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
                    mode=types.FunctionCallingConfigMode(tool_mode),
                    allowed_function_names=list(allowed_tools)
                    if tool_mode in ("ANY", "VALIDATED") and allowed_tools
                    else None,
                )
            )
            if tools
            else None,
            thinking_config=types.ThinkingConfig(thinking_level=_THINKING[thinking]),
            max_output_tokens=self._max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        emitted = False

        def emit(text: str) -> None:
            nonlocal emitted
            emitted = True
            on_text(text)

        async def attempt(use_model: str, claim: Claim) -> ModelTurn:
            acc = PartAccumulator()
            finish = "FINISH_REASON_UNSPECIFIED"
            started = False
            usage: dict[str, Any] = {}
            prompt_blocked = False
            async with asyncio.timeout(self._first_chunk_timeout_s):
                stream = await self._sdk().aio.models.generate_content_stream(
                    model=use_model, contents=_as_sdk(contents), config=config
                )
            chunks = _with_deadlines(
                stream,
                first_s=self._first_chunk_timeout_s,
                idle_s=self._first_chunk_timeout_s,
                total_s=STREAM_TOTAL_S,
            )
            async for chunk in chunks:
                if chunk.prompt_feedback and chunk.prompt_feedback.block_reason:
                    prompt_blocked = True
                if chunk.usage_metadata:
                    usage = chunk.usage_metadata.model_dump(mode="json", exclude_none=True)
                if not chunk.candidates:
                    continue
                if not started:
                    # Only the attempt that starts first may stream text to the patient.
                    if not claim():
                        raise _Superseded
                    started = True
                cand = chunk.candidates[0]
                if cand.content and cand.content.parts:
                    for part in cand.content.parts:
                        acc.add(part.model_dump(mode="json", exclude_none=True))
                        if part.text and not part.thought:
                            emit(part.text)
                if cand.finish_reason:
                    finish = cand.finish_reason.value
            outcome: Outcome = "ok"
            if prompt_blocked or finish in _BLOCKED:
                outcome = "blocked"
            elif finish in _ERRORS or acc.answerless:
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
            turn = ModelTurn(
                content={"role": "model", "parts": acc.parts},
                finish_reason=finish,
                outcome=outcome,
                model=use_model,
                usage=usage,
            )
            if outcome == "error" and not emitted:
                # Empty or malformed (e.g. MALFORMED_FUNCTION_CALL) with nothing shown yet:
                # another model may well succeed.
                raise _RetryableResult(turn, finish)
            return turn

        return await self._with_fallback(
            label, model, attempt, can_fallback=lambda: not emitted, kind="stream"
        )

    async def generate_json(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        schema: type[T],
        thinking: ThinkingLevel,
        max_output_tokens: int | None = None,
    ) -> T:
        """`max_output_tokens` defaults to 4,096 (short structured answers); thinking tokens
        count toward it, so long outputs (library pages) pass a larger budget."""
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            response_json_schema=json_schema_for(schema),
            thinking_config=types.ThinkingConfig(thinking_level=_THINKING[thinking]),
            max_output_tokens=max_output_tokens or 4096,
        )

        async def attempt(use_model: str, claim: Claim) -> T:
            async with asyncio.timeout(self._timeout_s):
                resp = await self._sdk().aio.models.generate_content(
                    model=use_model, contents=_as_sdk(contents), config=config
                )
            text = resp.text
            if not text:
                raise LLMError("bad_output", f"{label}: empty structured response")
            try:
                result = schema.model_validate_json(text)
            except ValidationError as e:
                raise LLMError(
                    "bad_output", f"{label}: schema mismatch: {e.error_count()} errors"
                ) from e
            if not claim():
                raise _Superseded
            return result

        return await self._with_fallback(label, model, attempt)

    async def generate_text(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        thinking: ThinkingLevel,
    ) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system,
            thinking_config=types.ThinkingConfig(thinking_level=_THINKING[thinking]),
            max_output_tokens=self._max_output_tokens,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        async def attempt(use_model: str, claim: Claim) -> str:
            async with asyncio.timeout(self._timeout_s):
                resp = await self._sdk().aio.models.generate_content(
                    model=use_model, contents=_as_sdk(contents), config=config
                )
            cand = resp.candidates[0] if resp.candidates else None
            finish = cand.finish_reason.value if cand and cand.finish_reason else ""
            if (resp.prompt_feedback and resp.prompt_feedback.block_reason) or finish in _BLOCKED:
                raise LLMError("blocked", f"{label}: {finish or 'prompt blocked'}")
            text = (
                "".join(p.text for p in (cand.content.parts or []) if p.text and not p.thought)
                if cand and cand.content
                else ""
            )
            if not text.strip():
                raise LLMError("bad_output", f"{label}: empty response")
            if not claim():
                raise _Superseded
            return text

        return await self._with_fallback(label, model, attempt)

    async def upload_file(self, *, data: bytes, mime_type: str, display_name: str) -> UploadedFile:
        if self._vertex:  # no Files API on Vertex AI: the bytes ride inline in each request
            self._sdk()  # same config error as a model call when nothing is configured
            return UploadedFile.inline(data, mime_type)

        async def go() -> UploadedFile:
            sdk = self._sdk()
            f = await sdk.aio.files.upload(
                file=io.BytesIO(data),
                config=types.UploadFileConfig(mime_type=mime_type, display_name=display_name),
            )
            for _ in range(60):  # PDFs are usually ACTIVE immediately; poll briefly if not
                if f.state != types.FileState.PROCESSING or not f.name:
                    break
                await asyncio.sleep(1)
                f = await sdk.aio.files.get(name=f.name)
            if f.state == types.FileState.FAILED or not f.uri or not f.name:
                raise LLMError("bad_output", f"file processing failed: {f.state}")
            return UploadedFile(
                uri=f.uri,
                name=f.name,
                mime_type=f.mime_type or mime_type,
                expires_at=f.expiration_time,
            )

        return await self._mapped("files.upload", go)

    async def delete_file(self, name: str) -> None:
        if self._vertex:  # nothing was uploaded; Gemini API uploads expire on their own
            return

        async def go() -> None:
            await self._sdk().aio.files.delete(name=name)

        await self._mapped("files.delete", go)

    def _at_rate_limit(self, model: str, now: float) -> bool:
        limit = self._rpm_limit.get(model)
        sent = self._sent.get(model)
        if not limit or not sent:
            return False
        while sent and now - sent[0] > 60:
            sent.popleft()
        return len(sent) >= limit

    def chain(self, model: str) -> list[str]:
        """Models to try, in order: the requested one, then the fallbacks. Models cooling
        down after a recent failure, or already at their learned per-minute limit, go to
        the back (soonest-recovering first) instead of being dropped, so one blip on the
        only healthy model can't fail the turn."""
        models = list(dict.fromkeys([model, *self._fallbacks]))
        now = time.monotonic()
        ready = [
            m
            for m in models
            if self._cooldown_until.get(m, 0) <= now and not self._at_rate_limit(m, now)
        ]
        cooling = sorted(
            (m for m in models if m not in ready), key=lambda m: self._cooldown_until.get(m, 0)
        )
        return ready + cooling

    def hedge_delay(self, model: str, kind: str) -> float:
        """How long to give `model` to start answering before a backup starts alongside
        it: 1.25 x its recent 90th-percentile start time once there are enough samples
        (never under 2 s, so a run of fast replies can't make it trigger-happy), else the
        configured default; never past the first-chunk deadline."""
        samples = self._starts.get((model, kind))
        if samples is not None and len(samples) >= HEDGE_MIN_SAMPLES:
            p90 = statistics.quantiles(samples, n=10)[-1]
            base = max(p90 * HEDGE_P90_FACTOR, HEDGE_FLOOR_S)
        else:
            base = self._hedge_after_s
        return min(base, self._first_chunk_timeout_s)

    def _record_start(self, model: str, kind: str, seconds: float) -> None:
        window = self._starts.setdefault((model, kind), deque(maxlen=HEDGE_WINDOW))
        window.append(seconds)

    async def _with_fallback[R](
        self,
        label: str,
        model: str,
        attempt: Callable[[str, Claim], Coroutine[Any, Any, R]],
        *,
        can_fallback: Callable[[], bool] = lambda: True,
        kind: str = "call",
    ) -> R:
        """Answer with the first model in `chain(model)` that works, racing a backup when
        the current model is slow to start.

        - 429 / 5xx / timeouts put a model in cooldown and move on; empty or malformed
          output moves on without a cooldown; anything else (400, blocked) is final.
        - Hedging: if the only running attempt hasn't started answering within
          `hedge_delay`, the next model starts alongside it. The first to start (its
          first streamed chunk, or a complete valid reply) claims the turn; the other is
          cancelled and, if it was the slower one, sent to the back of the chain for
          `SLOW_COOLDOWN_S`. At most two attempts run at once.
        - Stops once text has been streamed (`can_fallback`) or `FALLBACK_BUDGET_S` has
          passed."""

        async def go() -> R:
            chain = self.chain(model)
            began = time.monotonic()
            tried: list[str] = []
            running: dict[asyncio.Task[R], tuple[str, float]] = {}
            winner: list[str] = []
            failure: BaseException | None = None
            reason = ""

            def claim(use: str, t0: float) -> bool:
                if winner:
                    return winner[0] == use
                winner.append(use)
                self._record_start(use, kind, time.monotonic() - t0)
                for task, (other, _) in running.items():
                    if other != use:  # lost the race: cancel it and prefer the winner
                        task.cancel()
                        self._cooldown_until[other] = max(
                            self._cooldown_until.get(other, 0),
                            time.monotonic() + SLOW_COOLDOWN_S,
                        )
                        log.info("llm.hedge_won label=%s winner=%s loser=%s", label, use, other)
                return True

            def launch() -> None:
                use = chain[len(tried)]
                tried.append(use)
                self._sent.setdefault(use, deque(maxlen=1000)).append(time.monotonic())
                if self._usage is not None:
                    self._usage.request(use)
                t0 = time.monotonic()
                task = asyncio.create_task(attempt(use, lambda: claim(use, t0)))
                running[task] = (use, t0)

            launch()
            try:
                while True:
                    hedge_in: float | None = None
                    if (
                        self._hedge_after_s > 0
                        and not winner
                        and len(running) == 1
                        and len(tried) < len(chain)
                        and can_fallback()
                        and time.monotonic() - began < FALLBACK_BUDGET_S
                    ):
                        ((use, t0),) = running.values()
                        hedge_in = max(0.0, t0 + self.hedge_delay(use, kind) - time.monotonic())
                    done, _ = await asyncio.wait(
                        running, timeout=hedge_in, return_when=asyncio.FIRST_COMPLETED
                    )
                    if not done:
                        ((slow, t0),) = running.values()
                        log.info(
                            "llm.hedge label=%s model=%s after=%.1fs -> %s",
                            label,
                            slow,
                            time.monotonic() - t0,
                            chain[len(tried)],
                        )
                        launch()
                        continue
                    for task in done:
                        use, _ = running.pop(task)
                        if task.cancelled():
                            continue  # lost the race
                        exc = task.exception()
                        if exc is None:
                            return task.result()
                        if isinstance(exc, _Superseded):
                            continue
                        if isinstance(exc, _RetryableResult):
                            failure, reason = exc, exc.reason
                        elif isinstance(exc, LLMError) and exc.kind == "bad_output":
                            failure, reason = exc, "bad_output"
                        elif isinstance(
                            exc, (errors.ClientError, errors.ServerError, *_TIMEOUTS, *_TRANSPORT)
                        ) and not (isinstance(exc, errors.ClientError) and exc.code != 429):
                            quota = isinstance(exc, errors.ClientError)
                            wait = OVERLOAD_COOLDOWN_S
                            if quota:
                                # The 429 says when it resets: a per-minute limit
                                # recovers in seconds, a daily one at Pacific midnight.
                                retry, per_day, limit = quota_of(exc)
                                wait = min(retry or QUOTA_COOLDOWN_S, MAX_QUOTA_COOLDOWN_S)
                                if limit and not per_day:
                                    self._rpm_limit[use] = limit
                                if per_day:
                                    log.warning(
                                        "llm.quota_exhausted model=%s limit=%s resets_in_h=%.1f",
                                        use,
                                        limit,
                                        wait / 3600,
                                    )
                                if self._usage is not None:
                                    self._usage.limited(
                                        use, per_day=per_day, limit=limit, retry_after_s=retry
                                    )
                            self._cooldown_until[use] = time.monotonic() + wait
                            failure, reason = (
                                exc,
                                str(getattr(exc, "code", None) or type(exc).__name__),
                            )
                        else:
                            raise exc  # final: 400, blocked, config, unexpected
                        if winner and winner[0] == use:
                            winner.clear()  # the model that started failed before any text
                    if running:
                        continue  # the other attempt is still going
                    assert failure is not None
                    out_of_time = time.monotonic() - began > FALLBACK_BUDGET_S
                    if len(tried) == len(chain) or out_of_time or not can_fallback():
                        log.warning(
                            "llm.exhausted label=%s tried=%s reason=%s",
                            label,
                            ",".join(tried),
                            reason,
                        )
                        if isinstance(failure, _RetryableResult):
                            return cast(R, failure.result)
                        failure.add_note(f"tried {' -> '.join(tried)}")
                        raise failure
                    log.warning(
                        "llm.fallback label=%s model=%s reason=%s -> %s",
                        label,
                        tried[-1],
                        reason,
                        chain[len(tried)],
                    )
                    launch()
            finally:
                for task in running:
                    task.cancel()

        return await self._mapped(label, go)

    async def _mapped[R](self, label: str, call: Callable[[], Awaitable[R]]) -> R:
        """Map SDK/transport errors to LLMError, most specific first: quota, other 4xx,
        5xx (after SDK retries), transport. The detail names the models tried."""

        def detail(e: BaseException, what: object) -> str:
            notes = "; ".join(getattr(e, "__notes__", ()))
            return f"{label}: {what}" + (f" ({notes})" if notes else "")

        try:
            return await call()
        except LLMError as e:
            e.detail = detail(e, e.detail.removeprefix(f"{label}: "))
            raise
        except errors.ClientError as e:
            if e.code == 429:
                raise LLMError("quota", detail(e, e.status)) from e
            # The API's message names fields, not content; capped in case that changes.
            log.error("llm.bad_request label=%s code=%s msg=%.200s", label, e.code, e.message)
            raise LLMError("bad_request", detail(e, f"{e.code} {e.status}")) from e
        except errors.ServerError as e:
            raise LLMError("unavailable", detail(e, f"{e.code} {e.status}")) from e
        except (*_TRANSPORT, TimeoutError) as e:
            raise LLMError("unavailable", detail(e, type(e).__name__)) from e
        except auth_errors.GoogleAuthError as e:  # Vertex AI: no or expired credentials
            log.error("llm.credentials label=%s error=%s", label, type(e).__name__)
            raise LLMError(
                "config", detail(e, f"Google Cloud credentials: {type(e).__name__}")
            ) from e
