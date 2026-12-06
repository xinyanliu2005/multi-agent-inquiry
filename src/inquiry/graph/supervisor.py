"""Supervisor (hub): deterministic rules first, then a structured-output LLM router.

On a new turn the patient's message is still staged (`pending_turn`); the supervisor
routes it and hands over to `compose`, which appends it with the routed agent's
prefetched data. On a handoff re-entry the message is already in history: a handoff that
names its target goes there directly (no router call), otherwise the router decides."""

from __future__ import annotations

import logging
import re
from typing import Any, Literal, cast

from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import BaseModel, Field

from inquiry import prompts
from inquiry.config import Settings
from inquiry.graph.state import InquiryState, RunContext
from inquiry.llm.client import LLMClient, LLMError
from inquiry.llm.history import last_user_text, model_text, transcript_for_router
from inquiry.safety import red_flags

log = logging.getLogger(__name__)

Destination = Literal["emergency", "inquiry", "knowledge", "report", "nutrition", "general"]
DESTINATIONS: tuple[str, ...] = (
    "emergency",
    "inquiry",
    "knowledge",
    "report",
    "nutrition",
    "general",
)
SPECIALISTS: tuple[str, ...] = ("inquiry", "knowledge", "report", "nutrition", "general")
NEXT: tuple[str, ...] = (*DESTINATIONS, "compose")

# A short reply to a specialist's own question stays with that specialist, without a
# router call (the router prompt already says follow-up answers belong to the asker).
# Red flags still run first; words that suggest things are escalating send it to the
# router anyway, so its model-based risk check still sees those turns.
STICKY: tuple[str, ...] = ("inquiry", "knowledge", "report", "nutrition")
FOLLOW_UP_MAX_CHARS = 160
ESCALATION = re.compile(
    r"(?i)\b(worse|worsening|severe|sudden(ly)?|can'?t breathe|faint(ed|ing)?|passed out|"
    r"unconscious|bleed(ing)?|emergency|911|help|chest|numb|slurred|seizure|suicid\w*|pills?"
    r"|tablets?|overdos\w*|swell\w*|floppy|goodbye|pregnan\w*|vision|point anymore)\b"
    r"|加重|更严重|厉害|突然|晕|出血|急救|喘不|胸|麻木|抽搐|想死|自杀|药|肿|怀孕|遗书|没意思"
)

ROUTER_PROMPT = prompts.load("supervisor", with_safety=False)


class RouteDecision(BaseModel):
    agent: Literal["inquiry", "knowledge", "report", "nutrition", "general"]
    risk_level: Literal["low", "medium", "high", "emergency"]
    reason: str = Field(description="One short sentence")
    search_terms: str = Field(
        default="",
        description="Only when agent is 'knowledge': 1-3 English words naming the health "
        "topic, for a MedlinePlus search (e.g. 'statins', 'migraine'); otherwise empty.",
    )


def current_text(state: InquiryState) -> str:
    """The patient's message for this turn: still staged on a new turn, already in
    history on a handoff re-entry."""
    pending = state.get("pending_turn")
    return pending["text"] if pending else last_user_text(state.get("message_meta", []))


def follow_up(state: InquiryState) -> str | None:
    """The specialist whose last reply asked the patient a question, if this message is
    a short, calm answer to it; else None (the router decides)."""
    meta, messages = state.get("message_meta", []), state.get("messages", [])
    if not meta or meta[-1].get("kind") != "model" or meta[-1].get("agent") not in STICKY:
        return None
    asked = model_text(messages[-1]).rstrip(" \n*_)")
    if not asked.endswith(("?", "？")):
        return None
    text = current_text(state)
    if not text.strip() or len(text) > FOLLOW_UP_MAX_CHARS or ESCALATION.search(text):
        return None
    return str(meta[-1]["agent"])


def router_input(state: InquiryState) -> list[dict[str, Any]]:
    """A fresh single-message request: frozen system prompt + this rendered user turn."""
    meta = state.get("message_meta", [])
    history = transcript_for_router(state.get("messages", []), meta)
    sections = [
        f"<recent_conversation>\n{history or '(none)'}\n</recent_conversation>",
        f"<current_message>\n{current_text(state)}\n</current_message>",
    ]
    if state.get("hops", 0) > 0:
        sections.append(
            f'<handoff from="{state.get("active_agent")}">\n'
            f"{state.get('handoff_reason') or ''}\n</handoff>"
        )
    return [{"role": "user", "parts": [{"text": "\n\n".join(sections)}]}]


# No return annotation: an inferred type keeps the `runtime` parameter name LangGraph needs.
def make_supervisor(llm: LLMClient, settings: Settings):
    async def supervisor(state: InquiryState, runtime: Runtime[RunContext]) -> Command[str]:
        hops = state.get("hops", 0)

        def go(dest: Destination, **route: Any) -> Command[str]:
            route = {"agent": dest, **route}
            # A staged turn is appended by compose (with dest's prefetch) on the way.
            target = "compose" if state.get("pending_turn") else dest
            return Command(goto=target, update={"route": route})

        if hops == 0:
            # 1. Deterministic safety: red flags on the current message, before any LLM.
            hit = red_flags.match(current_text(state))
            if hit:
                return go(
                    "emergency", risk_level="emergency", reason="red_flag", category=hit.category
                )
            # 2. Deterministic: a turn carrying new documents goes to the report agent.
            if state.get("pending_attachments"):
                return go("report", risk_level="unknown", reason="attachment")
            # 2b. Deterministic: the UI asked for a specific specialist (e.g. the weight
            # page's "Plan tomorrow" goes to the AI Nutrition Coach).
            requested = state.get("requested_agent")
            if requested in SPECIALISTS:
                return go(cast(Destination, requested), risk_level="unknown", reason="requested")
            # 2c. A short answer to the specialist's own question: no router call.
            if settings.router_skip_follow_ups and (asker := follow_up(state)):
                return go(cast(Destination, asker), risk_level="unknown", reason="follow_up")

        def router_down(reason: str) -> Command[str]:
            """Without a router, a patient mid-conversation (e.g. answering the Care
            Navigator's questions) stays with the specialist they were talking to; a new
            conversation or a handoff goes to the front desk."""
            prev = state.get("active_agent")
            if hops == 0 and prev in SPECIALISTS:
                return go(cast(Destination, prev), risk_level="unknown", reason=reason)
            return go("general", risk_level="unknown", reason=reason)

        # 3. Loop guard: too many handoffs this turn.
        if hops >= settings.max_hops:
            return go("general", risk_level="unknown", reason="hop_limit")

        # 3b. A handoff that names a different specialist goes there without a router
        # call. The router already assessed this message's risk at hop 0 (and red flags
        # ran), so nothing is skipped for safety; the risk level carries over.
        target = state.get("handoff_to")
        if hops > 0 and target in SPECIALISTS and target != state.get("active_agent"):
            risk = (state.get("route") or {}).get("risk_level", "unknown")
            return go(cast(Destination, target), risk_level=risk, reason="handoff")

        # 4. LLM router (structured output).
        try:
            decision = await llm.generate_json(
                label="supervisor",
                model=settings.model_for("supervisor"),
                system=ROUTER_PROMPT,
                contents=router_input(state),
                schema=RouteDecision,
                thinking=settings.thinking_for("supervisor"),
            )
        except LLMError as e:
            log.warning("router unavailable kind=%s detail=%s", e.kind, e.detail)
            return router_down(f"router_unavailable:{e.kind}")
        except Exception:
            log.exception("router crashed")
            return router_down("router_unavailable:error")

        if decision.risk_level == "emergency":
            return go(
                "emergency", risk_level="emergency", reason=decision.reason, category="llm_risk"
            )
        dest: Destination = decision.agent
        if hops > 0 and dest == state.get("active_agent"):
            dest = "general"  # never bounce straight back to the agent that handed off
        route: dict[str, Any] = {"risk_level": decision.risk_level, "reason": decision.reason}
        terms = " ".join(decision.search_terms.split())[:120]
        if dest == "knowledge" and terms:
            route["search_terms"] = terms  # compose runs the search before the Librarian
        return go(dest, **route)

    return supervisor
