"""问诊: multi-turn symptom collection, triage level, department suggestion.
Tools: handoff, save_patient_info (consent-gated via interrupt())."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF
from inquiry.tools.patient_info import SAVE_PATIENT_INFO

INQUIRY = AgentConfig(
    name="inquiry", system_prompt=prompts.load("inquiry"), tools=(HANDOFF, SAVE_PATIENT_INFO)
)
