"""Live checks against the real Gemini API. Opt-in: `uv run pytest -m live`.

These cover what the mocked tests cannot prove: that the real API accepts our history
exactly as stored (thought signatures, function call/response pairs) and that one shared
history can be sent under DIFFERENT system prompts (hub-and-spoke handoff). About 8 calls;
synthetic content only.
"""

from __future__ import annotations

import pytest

from inquiry.config import get_settings
from inquiry.graph.supervisor import ROUTER_PROMPT, RouteDecision
from inquiry.llm.client import GeminiClient
from inquiry.tools.handoff import HANDOFF

pytestmark = pytest.mark.live

S = get_settings()
if not S.gemini_api_key:
    pytest.skip("GEMINI_API_KEY not set", allow_module_level=True)

AGENT_A = "You are agent A. If the user asks about the weather, call the handoff tool."
AGENT_B = "You are agent B, a friendly general assistant. Answer briefly."


def user(text: str) -> dict:
    return {"role": "user", "parts": [{"text": text}]}


@pytest.fixture
async def llm():
    client = GeminiClient.from_settings(S)
    yield client
    await client.aclose()


async def test_router_structured_output(llm: GeminiClient):
    d = await llm.generate_json(
        label="live-router",
        model=S.model_for("supervisor"),
        system=ROUTER_PROMPT,
        contents=[user("<current_message>\n我头疼两天了\n</current_message>")],
        schema=RouteDecision,
        thinking=S.thinking_for("supervisor"),
    )
    assert d.agent == "inquiry"


async def test_function_call_roundtrip_and_cross_agent_history(llm: GeminiClient):
    tools = [HANDOFF.declaration()]
    history = [user("What's the weather like on Mars? Use the handoff tool.")]
    first = await llm.stream_turn(
        label="live-a",
        model=S.model_default,
        system=AGENT_A,
        tools=tools,
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert first.outcome == "ok", first
    calls = first.function_calls
    assert calls and calls[0]["name"] == "handoff"
    history.append(first.content)
    fr = {"name": "handoff", "response": {"output": "handed off"}}
    if calls[0].get("id"):
        fr["id"] = calls[0]["id"]
    history.append({"role": "user", "parts": [{"function_response": fr}]})

    # Same history, different system prompt (agent B): must not 400 on signatures.
    second = await llm.stream_turn(
        label="live-b",
        model=S.model_default,
        system=AGENT_B,
        tools=tools,
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert second.outcome == "ok", second
    history.append(second.content)

    # And a follow-up turn on the full transcript (implicit caching is informational).
    history.append(user("Thanks! One more short sentence about Mars, please."))
    third = await llm.stream_turn(
        label="live-b2",
        model=S.model_default,
        system=AGENT_B,
        tools=tools,
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert third.outcome == "ok", third
    print("usage turn 3:", third.usage)
