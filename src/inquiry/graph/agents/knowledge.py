"""医学知识: general medical Q&A.
Phase 3 adds a search tool (see docs/architecture.md §7: Google Search grounding is
unavailable on the Gemini free tier and has no domain allow-list)."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF

KNOWLEDGE = AgentConfig(name="knowledge", system_prompt=prompts.load("knowledge"), tools=(HANDOFF,))
