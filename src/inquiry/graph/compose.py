"""`compose`: append the patient's turn once the supervisor has chosen who answers it.

    START → load_context → supervisor → compose → {specialist | emergency}

load_context prepares the turn (context parts and the patient's text) without appending
it, so routing can happen first. compose then:

1. **compacts** a long thread: when the previous specialist request exceeded
   `CONTEXT_COMPACT_TOKENS`, older patient turns are summarized (light model) and the
   compaction window moves forward (see `llm/history.render_for_agent`);
2. **prefetches** the routed agent's data into the same user Content, so its first model
   call can answer instead of spending a round trip on a lookup: the AI Nutrition
   Coach's 7-day log (it used to be forced to call get_nutrition_log first), on a turn
   with attachments the Results Guide's report extractions, and for the Health Librarian
   the MedlinePlus results for the search terms the router chose;
3. appends ONE user Content (history stays strictly alternating) and goes to the agent.

A handoff re-enters the supervisor with the turn already appended and goes straight to
the next specialist, so compose runs once per turn.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langgraph.runtime import Runtime
from langgraph.store.base import BaseStore
from langgraph.types import Command

from inquiry import prompts
from inquiry.config import Settings
from inquiry.graph.state import ContextWindow, InquiryState, PendingTurn, RunContext, add_message
from inquiry.llm.client import LLMClient, LLMError
from inquiry.llm.history import render_for_ui
from inquiry.memory.episodes import transcript
from inquiry.tools.medlineplus import medlineplus_results_part
from inquiry.tools.nutrition import nutrition_log_part
from inquiry.tools.reports import attached_reports_part

log = logging.getLogger(__name__)

COMPACTION_PROMPT = prompts.load("compaction", with_safety=False)
SUMMARY_CHARS = 3000

Prefetch = Callable[[BaseStore, str, PendingTurn, dict[str, Any]], Awaitable[str | None]]


async def _nutrition(
    store: BaseStore, user: str, turn: PendingTurn, route: dict[str, Any]
) -> str | None:
    return await nutrition_log_part(store, user)


async def _report(
    store: BaseStore, user: str, turn: PendingTurn, route: dict[str, Any]
) -> str | None:
    ids = [a["id"] for a in turn["attachments"]]
    return await attached_reports_part(store, user, ids) if ids else None


async def _knowledge(
    store: BaseStore, user: str, turn: PendingTurn, route: dict[str, Any]
) -> str | None:
    """The router already read the question and chose English search terms; run the
    MedlinePlus search now so the Librarian's first call can answer and cite. With no
    terms (a requested route, a checklist question) or no results, nothing is added and
    the Librarian's forced first search happens as before."""
    terms = str(route.get("search_terms") or "")
    return await medlineplus_results_part(terms) if terms else None


PREFETCH: dict[str, Prefetch] = {
    "nutrition": _nutrition,
    "report": _report,
    "knowledge": _knowledge,
}


def compaction_start(meta: list[dict[str, Any]], keep: int) -> int | None:
    """Index of the oldest patient turn to keep verbatim, counting the turn about to be
    appended as one of `keep`. None if there aren't enough turns to compact."""
    patient_turns = [i for i, m in enumerate(meta) if m.get("kind") == "user"]
    if len(patient_turns) < keep:
        return None
    start = patient_turns[-(keep - 1)]
    return start if start > 0 else None


async def compact(state: InquiryState, llm: LLMClient, settings: Settings) -> ContextWindow | None:
    """A new compaction window, or None (not needed, nothing new to fold, or the summary
    call failed, in which case the whole thread is sent and the next turn tries again)."""
    budget = settings.context_compact_tokens
    if budget <= 0 or state.get("last_prompt_tokens", 0) < budget:
        return None
    messages, meta = state.get("messages", []), state.get("message_meta", [])
    start = compaction_start(meta, settings.context_keep_turns)
    current = state.get("window")
    begin = current["start"] if current else 0
    if start is None or start <= begin:
        return None
    segment = render_for_ui(messages[begin:start], meta[begin:start])
    previous = current["summary"] if current else ""
    text = (
        f"<previous_summary>\n{previous.replace('<', '‹').replace('>', '›')}\n"
        f"</previous_summary>\n\n<conversation>\n{transcript(segment)}\n</conversation>"
    )
    try:
        summary = await llm.generate_text(
            label="compaction",
            model=settings.model_for("summary"),
            system=COMPACTION_PROMPT,
            contents=[{"role": "user", "parts": [{"text": text}]}],
            thinking=settings.thinking_for("summary"),
        )
    except LLMError as e:
        log.warning("compaction failed kind=%s (sending the whole thread)", e.kind)
        return None
    summary = summary.strip()[:SUMMARY_CHARS]
    if not summary:
        return None
    folded = sum(1 for m in meta[begin:start] if m.get("kind") == "user")
    log.info(
        "compacted thread start=%d folded_turns=%d prompt_tokens=%d",
        start,
        folded,
        state.get("last_prompt_tokens", 0),
    )
    return {
        "start": start,
        "summary": summary,
        "turns": (current["turns"] if current else 0) + folded,
    }


def make_compose(llm: LLMClient, settings: Settings):
    async def compose(state: InquiryState, runtime: Runtime[RunContext]) -> Command[str]:
        route = state.get("route") or {}
        dest = str(route.get("agent") or "general")
        turn = state.get("pending_turn")
        if not turn:  # nothing pending (e.g. a checkpoint written before compose existed)
            return Command(goto=dest)
        update: dict[str, Any] = {"pending_turn": None, "prefetched": None}
        store, user = runtime.store, runtime.context.user_id

        if dest != "emergency":
            window = await compact(state, llm, settings)
            if window is not None:
                update["window"] = window

        parts = list(turn["parts"])
        prefetch = PREFETCH.get(dest)
        if prefetch is not None and store is not None:
            try:
                extra = await prefetch(store, user, turn, route)
            except Exception:  # the agent can still look it up with its tool
                log.exception("prefetch failed agent=%s", dest)
                extra = None
            if extra:
                parts.append({"text": extra})
                update["prefetched"] = dest
        parts.append({"text": turn["text"]})

        update |= add_message(
            {"role": "user", "parts": parts}, agent=None, kind="user", text=turn["text"]
        )
        if turn["attachments"]:
            update["message_meta"][0]["attachments"] = turn["attachments"]
        return Command(goto=dest, update=update)

    return compose
