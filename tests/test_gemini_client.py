"""GeminiClient against the real google-genai SDK with a mocked HTTP transport.

Includes the history contract test: across consecutive turns, each agent's request must
carry the previous request's contents (plus the model reply) byte-identically, with
identical system instruction and tools. That is what keeps thought signatures valid and
implicit prompt caching effective.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from conftest import cfg, ctx, turn_input
from inquiry.graph.builder import build_graph
from inquiry.graph.supervisor import RouteDecision
from inquiry.llm.client import GeminiClient, LLMError, PartAccumulator

Handler = Callable[[httpx.Request], httpx.Response]


def sse(*chunks: dict[str, Any]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\r\n\r\n" for c in chunks)
    return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def text_stream(*pieces: str, signature: str = "c2lnLTE=", finish: str = "STOP") -> httpx.Response:
    chunks: list[dict[str, Any]] = [
        {"candidates": [{"content": {"role": "model", "parts": [{"text": p}]}}]} for p in pieces
    ]
    chunks.append(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "", "thoughtSignature": signature}],
                    },
                    "finishReason": finish,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 50,
                "candidatesTokenCount": 5,
                "cachedContentTokenCount": 32,
            },
        }
    )
    return sse(*chunks)


def route_json(agent: str, risk: str = "medium") -> httpx.Response:
    text = json.dumps({"agent": agent, "risk_level": risk, "reason": "test"})
    return httpx.Response(
        200,
        json={
            "candidates": [
                {"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}
            ]
        },
    )


class Recorder:
    def __init__(self, responder: Callable[[str, dict[str, Any]], httpx.Response]) -> None:
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.responder = responder

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append((str(request.url), body))
        return self.responder(str(request.url), body)

    def bodies(self, url_part: str) -> list[dict[str, Any]]:
        return [b for u, b in self.requests if url_part in u]


def client_for(handler: Handler, **kw: Any) -> GeminiClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GeminiClient(api_key="test-key", http_client=http, retry_attempts=1, **kw)


# --- PartAccumulator ------------------------------------------------------------------


def test_accumulator_merges_plain_text_and_keeps_signed_parts_intact():
    acc = PartAccumulator()
    for p in [
        {"text": "你好"},
        {"text": "，请问"},
        {"text": ""},
        {"text": "", "thought_signature": "c2ln"},
        {"text": "尾"},
    ]:
        acc.add(p)
    assert acc.parts == [
        {"text": "你好，请问"},
        {"text": "", "thought_signature": "c2ln"},
        {"text": "尾"},
    ]


def test_accumulator_never_merges_into_or_out_of_signed_parts():
    acc = PartAccumulator()
    acc.add({"text": "a", "thought_signature": "s1"})
    acc.add({"text": "b"})
    acc.add({"function_call": {"name": "handoff", "args": {}}, "thought_signature": "s2"})
    acc.add({"text": "c"})
    assert [list(p) for p in acc.parts] == [
        ["text", "thought_signature"],
        ["text"],
        ["function_call", "thought_signature"],
        ["text"],
    ]


# --- stream_turn / generate_json -------------------------------------------------------


async def test_stream_turn_wire_format_and_result():
    rec = Recorder(lambda u, b: text_stream("你好", "，请问"))
    tokens: list[str] = []
    history = [
        {"role": "user", "parts": [{"text": "hi"}]},
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {"id": "c1", "name": "handoff", "args": {"reason": "x"}},
                    "thought_signature": "YWJj",
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {"function_response": {"id": "c1", "name": "handoff", "response": {"output": "ok"}}}
            ],
        },
    ]
    turn = await client_for(rec).stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="SYS",
        contents=history,
        thinking="medium",
        tools=[
            {
                "name": "handoff",
                "description": "d",
                "parameters_json_schema": {"type": "object", "properties": {}},
            }
        ],
        on_text=tokens.append,
    )
    assert tokens == ["你好", "，请问"]
    assert turn.outcome == "ok" and turn.finish_reason == "STOP"
    assert turn.content == {
        "role": "model",
        "parts": [{"text": "你好，请问"}, {"text": "", "thought_signature": "c2lnLTE="}],
    }
    assert turn.usage["cached_content_token_count"] == 32

    url, body = rec.requests[0]
    assert url.endswith("/models/gemini-3.8-flash:streamGenerateContent?alt=sse")
    assert body["contents"][1]["parts"][0]["thoughtSignature"] == "YWJj"
    assert body["contents"][2]["parts"][0]["functionResponse"]["response"] == {"output": "ok"}
    assert body["systemInstruction"]["parts"] == [{"text": "SYS"}]
    assert body["generationConfig"]["thinkingConfig"] == {"thinking_level": "MEDIUM"}
    assert body["toolConfig"]["functionCallingConfig"]["mode"] == "AUTO"
    assert "temperature" not in body["generationConfig"]


@pytest.mark.parametrize(
    ("finish", "outcome"),
    [("SAFETY", "blocked"), ("MAX_TOKENS", "max_tokens"), ("MISSING_THOUGHT_SIGNATURE", "error")],
)
async def test_finish_reason_classification(finish: str, outcome: str):
    rec = Recorder(lambda u, b: text_stream("x", finish=finish))
    turn = await client_for(rec).stream_turn(
        label="t",
        model="m",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )
    assert turn.outcome == outcome


async def test_quota_429_retries_once_on_fallback_model():
    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if "gemini-3.8-flash" in url:
            return httpx.Response(
                429,
                json={"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}},
            )
        return text_stream("ok")

    rec = Recorder(respond)
    turn = await client_for(rec, fallback_models=["gemini-3.5-flash-lite"]).stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )
    assert turn.model == "gemini-3.5-flash-lite"
    assert [u.split("/models/")[1].split(":")[0] for u, _ in rec.requests] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]


async def test_quota_without_fallback_raises_quota_error():
    rec = Recorder(
        lambda u, b: httpx.Response(
            429, json={"error": {"code": 429, "message": "q", "status": "RESOURCE_EXHAUSTED"}}
        )
    )
    with pytest.raises(LLMError) as ei:
        await client_for(rec).stream_turn(
            label="t",
            model="m",
            system="s",
            tools=[],
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            thinking="low",
            on_text=lambda _: None,
        )
    assert ei.value.kind == "quota"


async def test_server_error_and_bad_request_are_classified():
    for status, kind in [(503, "unavailable"), (400, "bad_request")]:
        rec = Recorder(
            lambda u, b, s=status: httpx.Response(
                s, json={"error": {"code": s, "message": "x", "status": "X"}}
            )
        )
        with pytest.raises(LLMError) as ei:
            await client_for(rec).generate_json(
                label="r",
                model="m",
                system="s",
                schema=RouteDecision,
                thinking="low",
                contents=[{"role": "user", "parts": [{"text": "q"}]}],
            )
        assert ei.value.kind == kind


async def test_generate_json_uses_structured_output():
    rec = Recorder(lambda u, b: route_json("knowledge"))
    decision = await client_for(rec).generate_json(
        label="r",
        model="gemini-3.5-flash-lite",
        system="ROUTER",
        schema=RouteDecision,
        thinking="low",
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
    )
    assert decision.agent == "knowledge"
    body = rec.requests[0][1]
    gen = body["generationConfig"]
    assert gen["responseMimeType"] == "application/json"
    schema = gen["responseJsonSchema"]
    assert schema["properties"]["agent"]["enum"] == [
        "inquiry",
        "knowledge",
        "report",
        "nutrition",
        "general",
    ]
    assert "title" not in json.dumps(schema)


async def test_missing_api_key_is_a_config_error():
    with pytest.raises(LLMError) as ei:
        await GeminiClient(api_key=None).generate_json(
            label="r",
            model="m",
            system="s",
            schema=RouteDecision,
            thinking="low",
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
        )
    assert ei.value.kind == "config"


# --- history contract (real graph + real SDK, mocked network) ---------------------------


async def test_history_contract_prefix_is_byte_identical_across_turns(settings):
    replies = iter(
        [
            text_stream("请问持续多久了？", signature="c2lnLUE="),
            text_stream("建议神经内科就诊。", signature="c2lnLUI="),
        ]
    )

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if ":generateContent" in url:
            return route_json("inquiry")
        return next(replies)

    rec = Recorder(respond)
    graph = build_graph(client_for(rec), settings).compile(
        checkpointer=InMemorySaver(), store=InMemoryStore()
    )
    await graph.ainvoke(turn_input("我头疼"), cfg(), context=ctx())
    await graph.ainvoke(turn_input("两天了"), cfg(), context=ctx())

    first, second = rec.bodies(":streamGenerateContent")
    n = len(first["contents"])
    # Turn 2 = turn 1 contents + turn 1 model reply (signature intact) + new user turn.
    assert second["contents"][:n] == first["contents"]
    assert second["contents"][n] == {
        "role": "model",
        "parts": [{"text": "请问持续多久了？"}, {"text": "", "thoughtSignature": "c2lnLUE="}],
    }
    assert second["contents"][n + 1] == {"role": "user", "parts": [{"text": "两天了"}]}
    assert second["systemInstruction"] == first["systemInstruction"]
    assert second["tools"] == first["tools"]
    # The router is a separate model with its own frozen prompt. Turn 2 answers the Care
    # Navigator's own question, so it stays there without a router call.
    routers = rec.bodies(":generateContent")
    assert len(routers) == 1


@pytest.mark.parametrize("failure", ["overloaded_503", "timeout"])
async def test_overload_and_timeout_fall_back_before_any_text(failure: str):
    """Real-world case (2026-11-21): gemini-3.8-flash returned 503 'high demand' or hung."""

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if "gemini-3.8-flash" in url:
            if failure == "timeout":
                raise httpx.ReadTimeout("model hung")
            return httpx.Response(
                503,
                json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}},
            )
        return text_stream("Fallback answer.")

    rec = Recorder(respond)
    turn = await client_for(rec, fallback_models=["gemini-3.5-flash-lite"]).stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )
    assert turn.model == "gemini-3.5-flash-lite"
    assert turn.content["parts"][0]["text"] == "Fallback answer."


async def test_overloaded_model_is_skipped_during_cooldown():
    calls: list[str] = []

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        model = url.split("/models/")[1].split(":")[0]
        calls.append(model)
        if model == "gemini-3.8-flash":
            return httpx.Response(
                503,
                json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}},
            )
        return text_stream("ok")

    client = client_for(Recorder(respond), fallback_models=["gemini-3.5-flash-lite"])
    for _ in range(2):
        await client.stream_turn(
            label="t",
            model="gemini-3.8-flash",
            system="s",
            tools=[],
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            thinking="low",
            on_text=lambda _: None,
        )
    # The second turn goes straight to the fallback without waiting on the primary.
    assert calls == ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]


async def test_sdk_default_transport_timeouts_also_fall_back():
    """Production bug (2026-11-22): the SDK's default transport raises httpx2.ReadTimeout,
    which is not an httpx exception; it crashed the turn instead of using the fallback."""
    import httpx2

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if "gemini-3.8-flash" in url:
            raise httpx2.ReadTimeout("model hung")
        return text_stream("Fallback answer.")

    client = client_for(Recorder(respond), fallback_models=["gemini-3.5-flash-lite"])
    turn = await client.stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )
    assert turn.model == "gemini-3.5-flash-lite"


async def test_httpx2_transport_error_without_fallback_is_unavailable():
    import httpx2

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        raise httpx2.ConnectError("no route")

    with pytest.raises(LLMError) as ei:
        await client_for(Recorder(respond)).generate_json(
            label="r",
            model="m",
            system="s",
            schema=RouteDecision,
            thinking="low",
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
        )
    assert ei.value.kind == "unavailable"


async def test_stream_that_never_starts_hits_the_first_chunk_deadline():
    """A queued request can keep the connection open without answering; the first-chunk
    deadline must trigger the fallback instead of waiting for minutes."""
    import asyncio as aio

    class Stalled(httpx.AsyncByteStream):
        async def __aiter__(self):
            await aio.sleep(30)
            yield b""

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if "gemini-3.8-flash" in url:
            return httpx.Response(
                200, stream=Stalled(), headers={"content-type": "text/event-stream"}
            )
        return text_stream("Fallback answer.")

    http = httpx.AsyncClient(transport=httpx.MockTransport(Recorder(respond)))
    client = GeminiClient(
        api_key="k",
        http_client=http,
        retry_attempts=1,
        fallback_models=["gemini-3.5-flash-lite"],
        first_chunk_timeout_s=0.2,
    )
    turn = await aio.wait_for(
        client.stream_turn(
            label="t",
            model="gemini-3.8-flash",
            system="s",
            tools=[],
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            thinking="low",
            on_text=lambda _: None,
        ),
        timeout=5,
    )
    assert turn.model == "gemini-3.5-flash-lite"


async def test_stream_that_stalls_midway_is_cut_off():
    """Seen live: a fallback stream started, then stalled for minutes."""
    import asyncio as aio
    import json as _json

    class StallsAfterFirstChunk(httpx.AsyncByteStream):
        async def __aiter__(self):
            first = {"candidates": [{"content": {"role": "model", "parts": [{"text": ""}]}}]}
            yield f"data: {_json.dumps(first)}\r\n\r\n".encode()
            await aio.sleep(30)

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        return httpx.Response(
            200, stream=StallsAfterFirstChunk(), headers={"content-type": "text/event-stream"}
        )

    http = httpx.AsyncClient(transport=httpx.MockTransport(Recorder(respond)))
    client = GeminiClient(
        api_key="k", http_client=http, retry_attempts=1, first_chunk_timeout_s=0.2
    )
    with pytest.raises(LLMError) as ei:
        await aio.wait_for(
            client.stream_turn(
                label="t",
                model="m",
                system="s",
                tools=[],
                contents=[{"role": "user", "parts": [{"text": "q"}]}],
                thinking="low",
                on_text=lambda _: None,
            ),
            timeout=5,
        )
    assert ei.value.kind == "unavailable"


async def test_required_tool_call_wire_format():
    rec = Recorder(lambda u, b: text_stream("x"))
    await client_for(rec).stream_turn(
        label="t",
        model="m",
        system="s",
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
        tool_mode="ANY",
        allowed_tools=["search_medlineplus", "handoff"],
        tools=[
            {
                "name": "search_medlineplus",
                "description": "d",
                "parameters_json_schema": {"type": "object", "properties": {}},
            }
        ],
    )
    fcc = rec.requests[0][1]["toolConfig"]["functionCallingConfig"]
    assert fcc["mode"] == "ANY" and fcc["allowedFunctionNames"] == ["search_medlineplus", "handoff"]


async def test_validated_mode_sends_the_allowed_tools_without_forcing_a_call():
    """Answer in text or call one of these (the Librarian after a prefetch): the API accepts
    VALIDATED with allowedFunctionNames (checked live 2026-12-04)."""
    rec = Recorder(lambda u, b: text_stream("x"))
    await client_for(rec).stream_turn(
        label="t",
        model="m",
        system="s",
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
        tool_mode="VALIDATED",
        allowed_tools=["get_health_record", "handoff"],
        tools=[
            {
                "name": n,
                "description": "d",
                "parameters_json_schema": {"type": "object", "properties": {}},
            }
            for n in ("search_medlineplus", "get_health_record", "handoff")
        ],
    )
    fcc = rec.requests[0][1]["toolConfig"]["functionCallingConfig"]
    assert fcc == {"mode": "VALIDATED", "allowedFunctionNames": ["get_health_record", "handoff"]}


# --- Fallback chain (2026-11-22: "breaks after 3 tries") ---------------------------------

CHAIN = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def model_of(url: str) -> str:
    return url.split("/models/")[1].split(":")[0]


def overloaded() -> httpx.Response:
    return httpx.Response(
        503, json={"error": {"code": 503, "status": "UNAVAILABLE", "message": "high demand"}}
    )


async def turn_on(client: GeminiClient, model: str = "gemini-3.8-flash"):
    return await client.stream_turn(
        label="t",
        model=model,
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )


async def test_chain_tries_each_model_once_in_order():
    calls: list[str] = []

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        calls.append(model_of(url))
        return text_stream("ok") if model_of(url) == "gemini-3.1-flash-lite" else overloaded()

    turn = await turn_on(client_for(Recorder(respond), fallback_models=CHAIN))
    assert turn.model == "gemini-3.1-flash-lite"
    assert calls == ["gemini-3.8-flash", *CHAIN]


async def test_a_blip_on_the_only_healthy_model_no_longer_fails_the_turn():
    """The live failure: the primary was cooling down after a 503, so the old client gave
    the fallback a single try, and one 503 from it ended the turn. Cooling models now go
    to the back of the chain instead of being dropped."""
    calls: list[str] = []
    lite_blip = iter([False, True])  # turn 1 fine, turn 2 one 503

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        model = model_of(url)
        calls.append(model)
        if model == "gemini-3.8-flash" and len(calls) == 1:
            return overloaded()  # puts the primary in cooldown
        if model == "gemini-3.5-flash-lite" and next(lite_blip):
            return overloaded()
        return text_stream("ok")

    client = client_for(Recorder(respond), fallback_models=CHAIN[:1])
    assert (await turn_on(client)).model == "gemini-3.5-flash-lite"
    assert (await turn_on(client)).model == "gemini-3.8-flash"  # cooling, but last resort
    assert calls == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",  # turn 2 starts on the healthy model ...
        "gemini-3.8-flash",  # ... and the cooling primary is still tried before giving up
    ]


async def test_malformed_or_empty_turn_moves_to_the_next_model():
    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if model_of(url) == "gemini-3.8-flash":
            return sse({"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL"}]})
        return text_stream("ok")

    turn = await turn_on(client_for(Recorder(respond), fallback_models=CHAIN))
    assert turn.model == "gemini-3.5-flash-lite" and turn.outcome == "ok"


async def test_malformed_everywhere_returns_the_error_turn():
    rec = Recorder(lambda u, b: sse({"candidates": [{"finishReason": "MALFORMED_FUNCTION_CALL"}]}))
    turn = await turn_on(client_for(rec, fallback_models=CHAIN))
    assert turn.outcome == "error" and turn.finish_reason == "MALFORMED_FUNCTION_CALL"
    assert len(rec.requests) == 3


async def test_exhausted_chain_error_names_every_model_tried():
    with pytest.raises(LLMError) as ei:
        await turn_on(client_for(Recorder(lambda u, b: overloaded()), fallback_models=CHAIN))
    assert ei.value.kind == "unavailable"
    assert ei.value.detail == (
        "t: 503 UNAVAILABLE "
        "(tried gemini-3.8-flash -> gemini-3.5-flash-lite -> gemini-3.1-flash-lite)"
    )


async def test_bad_request_is_final_and_not_retried_elsewhere():
    rec = Recorder(
        lambda u, b: httpx.Response(
            400, json={"error": {"code": 400, "message": "bad", "status": "INVALID_ARGUMENT"}}
        )
    )
    with pytest.raises(LLMError) as ei:
        await turn_on(client_for(rec, fallback_models=CHAIN))
    assert ei.value.kind == "bad_request" and len(rec.requests) == 1


async def test_router_gets_a_backup_and_bad_json_moves_on():
    """The router runs on the first fallback model, so before the chain it had no backup."""

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if model_of(url) == "gemini-3.5-flash-lite":
            return httpx.Response(
                200, json={"candidates": [{"content": {"parts": [{"text": "{not json"}]}}]}
            )
        return route_json("inquiry")

    rec = Recorder(respond)
    decision = await client_for(rec, fallback_models=CHAIN).generate_json(
        label="supervisor",
        model="gemini-3.5-flash-lite",
        system="s",
        schema=RouteDecision,
        thinking="low",
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
    )
    assert decision.agent == "inquiry"
    assert [model_of(u) for u, _ in rec.requests] == CHAIN


def test_fallback_setting_is_a_comma_separated_chain():
    from inquiry.config import Settings

    s = Settings(model_fallback=" gemini-3.5-flash-lite, ,gemini-3.1-flash-lite ")
    assert s.fallback_models == ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
    assert Settings(model_fallback="").fallback_models == ()


async def test_compacted_request_on_the_wire_keeps_later_turns_byte_identical(settings):
    """After compaction, the request starts with one synthetic user Content (summary +
    the window's first patient turn); every later Content, thought signatures included,
    is exactly what the API returned. Gemini validates signatures only from the latest
    patient turn on, so the folded turns' signatures aren't needed."""
    replies = iter(
        text_stream(f"reply {n}", signature=base64.b64encode(f"sig-{n}".encode()).decode())
        for n in range(3)
    )

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        if ":generateContent" in url:
            system = body["systemInstruction"]["parts"][0]["text"]
            if system.startswith("You condense"):
                return httpx.Response(
                    200,
                    json={
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "Concerns: headache for two days."}],
                                },
                                "finishReason": "STOP",
                            }
                        ]
                    },
                )
            return route_json("inquiry")
        return next(replies)

    rec = Recorder(respond)
    tuned = settings.model_copy(update={"context_compact_tokens": 40, "context_keep_turns": 2})
    graph = build_graph(client_for(rec), tuned).compile(
        checkpointer=InMemorySaver(), store=InMemoryStore()
    )
    for text in ("我头疼", "两天了", "还有点发烧"):
        await graph.ainvoke(turn_input(text), cfg(), context=ctx())

    first, second, third = rec.bodies(":streamGenerateContent")
    assert len(second["contents"]) == 3  # nothing to fold yet
    head, *rest = third["contents"]
    assert head["role"] == "user"
    assert head["parts"][0] == first["contents"][0]["parts"][0]  # <patient_context> kept
    assert head["parts"][1]["text"].startswith("<conversation_summary>")
    assert "Concerns: headache for two days." in head["parts"][1]["text"]
    assert head["parts"][2:] == second["contents"][2]["parts"]  # turn 2, as sent before
    assert rest[0] == {
        "role": "model",
        "parts": [{"text": "reply 1"}, {"text": "", "thoughtSignature": "c2lnLTE="}],
    }
    assert rest[1] == {"role": "user", "parts": [{"text": "还有点发烧"}]}
    assert third["systemInstruction"] == first["systemInstruction"]
    assert third["tools"] == first["tools"]


async def test_a_turn_with_only_a_signature_is_not_an_answer():
    """Defensive: a turn with nothing but a signed empty part would be a blank reply, so it
    counts as an error: the next model answers, and with no next model the graph's canned
    reply ends the turn."""
    blank = sse(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [{"text": "", "thoughtSignature": "c2ln"}],
                    },
                    "finishReason": "STOP",
                }
            ]
        }
    )

    def respond(url: str, body: dict[str, Any]) -> httpx.Response:
        return blank if "gemini-3.8-flash" in url else text_stream("A real answer.")

    turn = await client_for(
        Recorder(respond), fallback_models=["gemini-3.5-flash-lite"]
    ).stream_turn(
        label="t",
        model="gemini-3.8-flash",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )
    assert turn.model == "gemini-3.5-flash-lite" and turn.outcome == "ok"
    alone = await client_for(Recorder(lambda u, b: blank)).stream_turn(
        label="t",
        model="m",
        system="s",
        tools=[],
        contents=[{"role": "user", "parts": [{"text": "q"}]}],
        thinking="low",
        on_text=lambda _: None,
    )
    assert alone.outcome == "error"  # call_model turns this into the canned fallback reply
