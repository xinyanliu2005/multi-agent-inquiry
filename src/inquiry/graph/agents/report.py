"""AI Results Guide: explains lab and exam reports.
Tools: get_report, ask_report, get_lab_history, save_patient_info, get_health_record, handoff."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.health_record import GET_HEALTH_RECORD
from inquiry.tools.labs import GET_LAB_HISTORY
from inquiry.tools.past_conversations import SEARCH_PAST_CONVERSATIONS
from inquiry.tools.patient_info import SAVE_PATIENT_INFO
from inquiry.tools.reports import ASK_REPORT, GET_REPORT

REPORT = AgentConfig(
    name="report",
    system_prompt=prompts.load("report"),
    tools=(
        GET_REPORT,
        ASK_REPORT,
        GET_LAB_HISTORY,
        SAVE_PATIENT_INFO,
        GET_HEALTH_RECORD,
        HANDOFF,
        SEARCH_PAST_CONVERSATIONS,
    ),
)
