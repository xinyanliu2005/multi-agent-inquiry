"""问诊: multi-turn symptom collection, triage level, department suggestion.
Phase 3 adds `save_patient_info` (consent-gated via interrupt())."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF

INQUIRY = AgentConfig(name="inquiry", system_prompt=prompts.load("inquiry"), tools=(HANDOFF,))
