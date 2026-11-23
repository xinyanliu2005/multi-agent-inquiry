"""医学知识: general medical Q&A.
Tools: handoff, get_health_record, search_medlineplus (NIH MedlinePlus health topics;
Google Search grounding is unavailable on the Gemini free tier and has no domain
allow-list)."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.health_record import GET_HEALTH_RECORD
from inquiry.tools.medlineplus import SEARCH_MEDLINEPLUS
from inquiry.tools.past_conversations import SEARCH_PAST_CONVERSATIONS

KNOWLEDGE = AgentConfig(
    name="knowledge",
    system_prompt=prompts.load("knowledge"),
    tools=(HANDOFF, SEARCH_MEDLINEPLUS, GET_HEALTH_RECORD, SEARCH_PAST_CONVERSATIONS),
    # Always look it up (or hand off) before answering, so answers can cite MedlinePlus.
    must_start_with=("search_medlineplus", "handoff"),
)
