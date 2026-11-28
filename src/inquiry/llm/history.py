"""History helpers.

`render_for_agent` is the ONLY function that prepares shared history for a model request.
With Gemini it is deliberately an identity transform: thought signatures must be resent
exactly as received, so nothing is stripped, merged, reordered or rewritten. It validates
shape and returns a shallow copy so the request can never alias checkpointed state.

The other helpers build *new* content (router transcript, UI view) and never feed back
into `state["messages"]`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

ROLES = {"user", "model"}


class HistoryError(ValueError):
    pass


def render_for_agent(messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    for i, m in enumerate(messages):
        if m.get("role") not in ROLES:
            raise HistoryError(f"message {i}: role must be user|model, got {m.get('role')!r}")
        if not m.get("parts"):
            raise HistoryError(f"message {i}: empty parts")
    return list(messages)


def model_text(content: dict[str, Any]) -> str:
    """Visible text of a model Content (thought summaries excluded)."""
    return "".join(
        p["text"] for p in content.get("parts", []) if "text" in p and not p.get("thought")
    )


def last_user_text(meta: Sequence[dict[str, Any]]) -> str:
    for m in reversed(meta):
        if m.get("kind") == "user":
            return m.get("text") or ""
    return ""


def transcript_for_router(
    messages: Sequence[dict[str, Any]],
    meta: Sequence[dict[str, Any]],
    *,
    max_lines: int = 8,
    max_chars: int = 400,
) -> str:
    """Compact text transcript of the recent conversation (excluding the current turn)."""
    lines: list[str] = []
    for content, m in zip(messages, meta, strict=True):
        if m.get("kind") == "user":
            lines.append(f"Patient: {_clip(m.get('text') or '', max_chars)}")
        elif content.get("role") == "model":
            text = model_text(content)
            if text:
                lines.append(f"Assistant[{m.get('agent')}]: {_clip(text, max_chars)}")
    # The last user line is the current turn; the router prompt shows it separately.
    if lines and lines[-1].startswith("Patient: "):
        lines = lines[:-1]
    return "\n".join(lines[-max_lines:])


def render_for_ui(
    messages: Sequence[dict[str, Any]], meta: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """User/assistant text with agent attribution; tool traffic and context hidden."""
    out: list[dict[str, Any]] = []
    for content, m in zip(messages, meta, strict=True):
        if m.get("kind") == "user":
            item: dict[str, Any] = {"role": "user", "text": m.get("text") or ""}
            if m.get("attachments"):
                item["attachments"] = m["attachments"]
            out.append(item)
        elif content.get("role") == "model":
            text = model_text(content)
            if text:
                out.append(
                    {
                        "role": "assistant",
                        "agent": m.get("agent"),
                        "kind": m.get("kind"),
                        "text": text,
                    }
                )
    return out


def message_key(index: int, text: str) -> str:
    """A reply's stable id within a conversation's UI view. Position + text, so a
    regenerated reply (same position, new text) gets a new key and no stale rating."""
    return hashlib.sha256(f"{index}\x00{text}".encode()).hexdigest()[:16]


def with_keys(ui: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {**m, "key": message_key(i, m["text"])} if m["role"] == "assistant" else m
        for i, m in enumerate(ui)
    ]


def _clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"
