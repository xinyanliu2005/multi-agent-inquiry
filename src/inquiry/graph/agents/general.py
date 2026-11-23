"""通用客服: greetings, service FAQ, off-topic handling, and the fallback route.
Tools: handoff, get_health_record."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.health_record import GET_HEALTH_RECORD

GENERAL = AgentConfig(
    name="general", system_prompt=prompts.load("general"), tools=(HANDOFF, GET_HEALTH_RECORD)
)
