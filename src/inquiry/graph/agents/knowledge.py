"""医学知识: general medical Q&A.
Tools: handoff, search_medlineplus (NIH MedlinePlus health topics; Google Search grounding
is unavailable on the Gemini free tier and has no domain allow-list)."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.medlineplus import SEARCH_MEDLINEPLUS

KNOWLEDGE = AgentConfig(
    name="knowledge", system_prompt=prompts.load("knowledge"), tools=(HANDOFF, SEARCH_MEDLINEPLUS)
)
