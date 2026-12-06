"""医学知识: general medical Q&A.
Tools: handoff, get_health_record, get_preventive_checklist (MyHealthfinder, HHS),
search_medlineplus (NIH MedlinePlus health topics;
Google Search grounding is unavailable on the Gemini free tier and has no domain
allow-list)."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.health_record import GET_HEALTH_RECORD
from inquiry.tools.medlineplus import SEARCH_MEDLINEPLUS
from inquiry.tools.past_conversations import SEARCH_PAST_CONVERSATIONS
from inquiry.tools.preventive import GET_PREVENTIVE_CHECKLIST

KNOWLEDGE = AgentConfig(
    name="knowledge",
    system_prompt=prompts.load("knowledge"),
    tools=(
        HANDOFF,
        SEARCH_MEDLINEPLUS,
        GET_PREVENTIVE_CHECKLIST,
        GET_HEALTH_RECORD,
        SEARCH_PAST_CONVERSATIONS,
    ),
    # Always look it up (or hand off) before answering, so answers can cite a source.
    must_start_with=("search_medlineplus", "get_preventive_checklist", "handoff"),
    # With MedlinePlus results already in the turn (compose), its first call may not search
    # again: live, 2 of 12 first calls re-ran the same search (and 1 of an earlier 10 went
    # to past conversations instead) before answering (2026-12-04).
    prefetch_excludes=("search_medlineplus", "search_past_conversations"),
)
