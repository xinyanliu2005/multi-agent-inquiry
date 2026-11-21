"""报告解读: explains lab/exam reports.
Tools: handoff, save_patient_info. Phase 4 adds get_report / ask_report."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.patient_info import SAVE_PATIENT_INFO

REPORT = AgentConfig(
    name="report", system_prompt=prompts.load("report"), tools=(HANDOFF, SAVE_PATIENT_INFO)
)
