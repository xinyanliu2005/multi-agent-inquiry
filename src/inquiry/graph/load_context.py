"""First node of every run: reset per-turn counters and compose the user turn."""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from inquiry.graph.state import InquiryState, RunContext, add_message
from inquiry.memory.long_term import render_patient_context


async def load_context(state: InquiryState, runtime: Runtime[RunContext]) -> dict[str, Any]:
    update: dict[str, Any] = {
        "hops": 0,
        "tool_rounds": 0,
        "handoff_reason": None,
        "confirmations": None,
        "last_finish": None,
        "route": None,
        "turn_input": None,
    }
    turn = state.get("turn_input")
    if not turn:
        return update

    # One user Content per turn keeps history strictly alternating user/model. On the
    # first turn of a thread, long-term memory rides along as an extra (tagged) part.
    parts: list[dict[str, Any]] = []
    if not state.get("context_loaded"):
        context = await render_patient_context(runtime.store, runtime.context.user_id)
        if context:
            parts.append({"text": context})
        update["context_loaded"] = True
    parts.append({"text": turn["text"]})

    update["pending_attachments"] = list(turn.get("attachments") or [])
    update |= add_message(
        {"role": "user", "parts": parts}, agent=None, kind="user", text=turn["text"]
    )
    return update
