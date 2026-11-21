"""Emergency node: fixed template, no LLM call (invariant 9)."""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from inquiry.graph.state import InquiryState, RunContext, add_message
from inquiry.llm.history import last_user_text
from inquiry.safety import templates


async def emergency(state: InquiryState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    route = state.get("route") or {}
    text = templates.render(
        route.get("category") or "general",
        last_user_text(state.get("message_meta", [])),
        emergency_number=runtime.context.emergency_number,
        crisis_hotline=runtime.context.crisis_hotline,
    )
    runtime.stream_writer({"type": "token", "agent": "emergency", "text": text})
    return add_message(
        {"role": "model", "parts": [{"text": text}]}, agent="emergency", kind="emergency"
    ) | {"last_finish": "done", "active_agent": "emergency"}
