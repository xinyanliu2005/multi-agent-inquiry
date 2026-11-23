"""First node of every run: reset per-turn counters and compose the user turn."""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime

from inquiry.graph.state import Attachment, InquiryState, RunContext, add_message
from inquiry.memory.long_term import (
    changed_sections,
    list_entries,
    record_seen,
    record_update_note,
    render_patient_context,
)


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
    # first turn of a thread, long-term memory rides along as an extra (tagged) part; on
    # later turns, a short note says which record sections the patient has since changed
    # (the model then fetches them with get_health_record).
    parts: list[dict[str, Any]] = []
    store, user = runtime.store, runtime.context.user_id
    if not state.get("context_loaded"):
        context, seen = await render_patient_context(store, user)
        if context:
            parts.append({"text": context})
        update |= {"context_loaded": True, "record_seen": seen}
    elif store is not None:
        entries = await list_entries(store, user)
        seen = state.get("record_seen") or {}
        changed = changed_sections(entries, seen, runtime.context.session_id)
        if changed:
            parts.append({"text": record_update_note(changed)})
        if changed or record_seen(entries) != seen:
            update["record_seen"] = record_seen(entries)
    attachments = list(turn.get("attachments") or [])
    if attachments:
        parts.append({"text": attachment_note(attachments)})
    parts.append({"text": turn["text"]})

    update["pending_attachments"] = [a["id"] for a in attachments]
    update["requested_agent"] = turn.get("agent")
    update |= add_message(
        {"role": "user", "parts": parts}, agent=None, kind="user", text=turn["text"]
    )
    if attachments:
        update["message_meta"][0]["attachments"] = [
            {"id": a["id"], "filename": a["filename"]} for a in attachments
        ]
    return update


def attachment_note(attachments: list[Attachment]) -> str:
    """Tell the model which documents came with this message. Filenames are user-controlled
    (sanitized at upload) and presented as data inside tags."""
    lines = [f'- id={a["id"]} file="{a["filename"]}" pages={a["pages"]}' for a in attachments]
    return (
        "<attached_documents>\nThe patient attached these documents to this message. "
        "Read them with get_report (and ask_report for details):\n"
        + "\n".join(lines)
        + "\n</attached_documents>"
    )
