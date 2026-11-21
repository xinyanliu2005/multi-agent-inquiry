"""通用客服: greetings, service FAQ, off-topic handling, and the fallback route."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF

GENERAL = AgentConfig(name="general", system_prompt=prompts.load("general"), tools=(HANDOFF,))
