"""AI Results Guide: explains lab and exam reports.
Tools: get_report, ask_report, save_patient_info, handoff."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.patient_info import SAVE_PATIENT_INFO
from inquiry.tools.reports import ASK_REPORT, GET_REPORT

REPORT = AgentConfig(
    name="report",
    system_prompt=prompts.load("report"),
    tools=(GET_REPORT, ASK_REPORT, SAVE_PATIENT_INFO, HANDOFF),
)
