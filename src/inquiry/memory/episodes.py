"""Past conversations: titles and episode summaries (light-model side calls run after a
turn), plus recall by recency or meaning.

    ("patients", user_id, "episodes")  key = session id
        {summary, topic, title, agent, message_count, ended_at, search_text}

Only `search_text` is embedded (see llm/embeddings.index_config). Summaries are data
written by a model from patient text, so they are presented inside tags and never reach a
system instruction (invariant 8).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from langgraph.store.base import BaseStore
from pydantic import BaseModel

from inquiry import prompts
from inquiry.config import Settings
from inquiry.llm.client import LLMClient
from inquiry.memory.long_term import episodes_ns, settings_ns

log = logging.getLogger(__name__)

TITLE_PROMPT = prompts.load("title", with_safety=False)
EPISODE_PROMPT = prompts.load("episode", with_safety=False)
MIN_MESSAGES = 4  # two exchanges before a conversation is worth remembering
# Cosine similarity a summary needs to count as a match. Calibrated 2026-11-23 on
# gemini-embedding-001 at 768 dims: related queries scored 0.80-0.85, unrelated summaries
# 0.67-0.74 (synthetic set). Re-check if the embedding model or dimensions change.
MIN_SCORE = 0.77
MAX_TRANSCRIPT_CHARS = 8000


class TitleOut(BaseModel):
    title: str


class EpisodeOut(BaseModel):
    summary: str
    topic: str


def transcript(ui_messages: Sequence[dict[str, Any]]) -> str:
    """Patient/assistant text only (the UI rendering: no tool traffic or context parts)."""
    lines = []
    for m in ui_messages:
        who = "Patient" if m["role"] == "user" else "Assistant"
        text = " ".join(str(m.get("text", "")).split())[:1200]
        lines.append(f"{who}: {text}")
    text = "\n".join(lines)
    if len(text) > MAX_TRANSCRIPT_CHARS:  # keep the start (the complaint) and the end
        half = MAX_TRANSCRIPT_CHARS // 2
        text = text[:half] + "\n…\n" + text[-half:]
    return text.replace("<", "‹").replace(">", "›")


def _contents(ui_messages: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "parts": [{"text": f"<conversation>\n{transcript(ui_messages)}\n</conversation>"}],
        }
    ]


async def make_title(llm: LLMClient, settings: Settings, ui: Sequence[dict[str, Any]]) -> str:
    out = await llm.generate_json(
        label="title",
        model=settings.model_for("summary"),
        system=TITLE_PROMPT,
        contents=_contents(ui),
        schema=TitleOut,
        thinking=settings.thinking_for("summary"),
    )
    title = " ".join(out.title.split()).strip(" .")
    return title[:60]


async def summarize(llm: LLMClient, settings: Settings, ui: Sequence[dict[str, Any]]) -> EpisodeOut:
    return await llm.generate_json(
        label="episode",
        model=settings.model_for("summary"),
        system=EPISODE_PROMPT,
        contents=_contents(ui),
        schema=EpisodeOut,
        thinking=settings.thinking_for("summary"),
    )


# --- the patient's switch ----------------------------------------------------------------


async def memory_enabled(store: BaseStore, user_id: str) -> bool:
    """Conversation memory (summaries) is on unless the patient turned it off."""
    item = await store.aget(settings_ns(user_id), "privacy")
    return bool(item.value.get("conversation_memory", True)) if item else True


async def set_memory_enabled(store: BaseStore, user_id: str, enabled: bool) -> int:
    """Turn conversation memory on or off. Turning it off also deletes every summary
    already saved (stored-but-unused memory would contradict the choice). Returns how
    many summaries were deleted."""
    await store.aput(
        settings_ns(user_id),
        "privacy",
        {"conversation_memory": enabled, "updated_at": datetime.now(UTC).isoformat()},
        index=False,
    )
    if enabled:
        return 0
    deleted = 0
    while items := await store.asearch(episodes_ns(user_id), limit=200):
        for item in items:
            await store.adelete(episodes_ns(user_id), item.key)
            deleted += 1
    return deleted


def needs_summary(message_count: int, existing: dict[str, Any] | None) -> bool:
    """At 4 messages, then each time the conversation doubles (8, 16, ...): fresh enough
    for recall without a model call after every turn on the free tier."""
    if message_count < MIN_MESSAGES:
        return False
    return existing is None or message_count >= 2 * int(existing.get("message_count", 0))


async def save_episode(
    store: BaseStore,
    user_id: str,
    session_id: str,
    episode: EpisodeOut,
    *,
    title: str | None,
    agent: str | None,
    message_count: int,
) -> dict[str, Any]:
    summary = " ".join(episode.summary.split())[:600]
    topic = " ".join(episode.topic.split())[:80]
    value = {
        "summary": summary,
        "topic": topic,
        "title": title or topic,
        "agent": agent,
        "message_count": message_count,
        "ended_at": datetime.now(UTC).isoformat(),
        "search_text": f"{topic}. {summary}",
    }
    await store.aput(episodes_ns(user_id), session_id, value)
    return value


async def get_episode(store: BaseStore, user_id: str, session_id: str) -> dict[str, Any] | None:
    item = await store.aget(episodes_ns(user_id), session_id)
    return item.value if item else None


async def delete_episode(store: BaseStore, user_id: str, session_id: str) -> None:
    await store.adelete(episodes_ns(user_id), session_id)


async def recent_episodes(
    store: BaseStore, user_id: str, *, limit: int = 3, exclude: str | None = None
) -> list[dict[str, Any]]:
    items = await store.asearch(episodes_ns(user_id), limit=200)
    episodes = [{"session_id": i.key, **i.value} for i in items if i.key != exclude]
    episodes.sort(key=lambda e: e.get("ended_at", ""), reverse=True)
    return episodes[:limit]


_WORD = re.compile(r"[\w']+")


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if len(w) > 2}


async def search_episodes(
    store: BaseStore, user_id: str, query: str, *, limit: int = 3, exclude: str | None = None
) -> tuple[list[dict[str, Any]], str]:
    """By meaning when the store has a vector index (only summaries above MIN_SCORE),
    else by shared words. With no match, the most recent conversations, labeled as such.
    Returns (episodes, how) with how in {"meaning", "words", "recent"}."""
    if getattr(store, "index_config", None):
        try:
            items = await store.asearch(episodes_ns(user_id), query=query, limit=limit + 1)
            close = [
                {"session_id": i.key, **i.value}
                for i in items
                if i.key != exclude and (i.score or 0) >= MIN_SCORE
            ]
            if close:
                return close[:limit], "meaning"
        except Exception:  # embedding quota or outage: fall back below
            log.warning("semantic episode search failed; using keyword match", exc_info=True)
    pool = await recent_episodes(store, user_id, limit=200, exclude=exclude)
    q = _words(query)
    scored = [(len(q & _words(e.get("search_text", ""))), e) for e in pool]
    matched = [e for score, e in sorted(scored, key=lambda t: -t[0]) if score > 0]
    if matched and not getattr(store, "index_config", None):
        return matched[:limit], "words"
    return pool[:limit], "recent"


def render_episodes(episodes: Sequence[dict[str, Any]]) -> str:
    lines = []
    for e in episodes:
        when = str(e.get("ended_at", ""))[:10]
        text = str(e.get("summary", "")).replace("<", "‹").replace(">", "›")
        lines.append(f"- {when} ({e.get('topic', '')}): {text}")
    return "\n".join(lines)
