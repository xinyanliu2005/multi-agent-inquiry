"""报告解读: explains lab/exam reports.
Phase 4 adds `get_report` / `ask_report` backed by stored extractions and PDFs."""

from inquiry import prompts
from inquiry.graph.agents.base import AgentConfig
from inquiry.tools.handoff import HANDOFF

REPORT = AgentConfig(name="report", system_prompt=prompts.load("report"), tools=(HANDOFF,))
