from __future__ import annotations

import pytest

from inquiry.graph.state import append_only
from inquiry.llm.history import (
    HistoryError,
    render_for_agent,
    render_for_ui,
    transcript_for_router,
)

MSGS = [
    {"role": "user", "parts": [{"text": "<patient_context>x</patient_context>"}, {"text": "头疼"}]},
    {
        "role": "model",
        "parts": [{"function_call": {"name": "handoff", "args": {}}, "thought_signature": "c2ln"}],
    },
    {
        "role": "user",
        "parts": [{"function_response": {"name": "handoff", "response": {"output": "ok"}}}],
    },
    {"role": "model", "parts": [{"text": "持续多久了？"}, {"text": "", "thought_signature": "c2"}]},
    {"role": "user", "parts": [{"text": "两天"}]},
]
META = [
    {"agent": None, "kind": "user", "text": "头疼"},
    {"agent": "general", "kind": "model"},
    {"agent": "general", "kind": "tool"},
    {"agent": "inquiry", "kind": "model"},
    {"agent": None, "kind": "user", "text": "两天"},
]


def test_append_only_reducer():
    assert append_only(None, {"a": 1}) == [{"a": 1}]
    assert append_only([1], [2, 3]) == [1, 2, 3]
    assert append_only([1], None) == [1]


def test_render_for_agent_is_identity_copy():
    out = render_for_agent(MSGS)
    assert out == MSGS and out is not MSGS
    assert all(a is b for a, b in zip(out, MSGS, strict=True))  # no deep rewrite


@pytest.mark.parametrize(
    "bad", [{"role": "system", "parts": [{"text": "x"}]}, {"role": "user", "parts": []}]
)
def test_render_for_agent_rejects_bad_shapes(bad):
    with pytest.raises(HistoryError):
        render_for_agent([bad])


def test_ui_hides_context_and_tool_traffic():
    assert render_for_ui(MSGS, META) == [
        {"role": "user", "text": "头疼"},
        {"role": "assistant", "agent": "inquiry", "kind": "model", "text": "持续多久了？"},
        {"role": "user", "text": "两天"},
    ]


def test_router_transcript_excludes_current_turn():
    assert transcript_for_router(MSGS, META) == "Patient: 头疼\nAssistant[inquiry]: 持续多久了？"
