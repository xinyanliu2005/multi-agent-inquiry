"""`handoff`: a specialist returns the turn to the supervisor (hub-and-spoke)."""

from __future__ import annotations

from typing import Any

from langgraph.runtime import Runtime
from pydantic import BaseModel, ConfigDict, Field

from inquiry.graph.state import InquiryState, RunContext
from inquiry.tools.base import Tool, ToolResult


class HandoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(
        description="Why this request is outside your scope and what the patient needs next."
    )


async def _handoff(args: Any, state: InquiryState, runtime: Runtime[RunContext]) -> ToolResult:
    return ToolResult(output="Returned to the coordinator for re-routing.", handoff=args.reason)


HANDOFF = Tool(
    name="handoff",
    description=(
        "Return this conversation turn to the coordinator when the patient's request is "
        "outside your role (for example a knowledge question while you are collecting "
        "symptoms, or a report to interpret). Do not answer the out-of-scope part yourself."
    ),
    args_model=HandoffArgs,
    handler=_handoff,
)
