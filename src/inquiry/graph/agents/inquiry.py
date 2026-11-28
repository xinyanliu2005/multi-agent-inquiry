"""问诊: multi-turn symptom collection, triage level, department suggestion.
Tools: handoff, save_patient_info (consent-gated via interrupt()), get_health_record,
get_tracker_log."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.health_record import GET_HEALTH_RECORD
from inquiry.tools.past_conversations import SEARCH_PAST_CONVERSATIONS
from inquiry.tools.patient_info import SAVE_PATIENT_INFO
from inquiry.tools.trackers import GET_TRACKER_LOG

INQUIRY = AgentConfig(
    name="inquiry",
    system_prompt=prompts.load("inquiry"),
    tools=(
        HANDOFF,
        SAVE_PATIENT_INFO,
        GET_HEALTH_RECORD,
        GET_TRACKER_LOG,
        SEARCH_PAST_CONVERSATIONS,
    ),
)
