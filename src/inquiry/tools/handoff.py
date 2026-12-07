"""`handoff`: a specialist returns the turn to the supervisor (hub-and-spoke).

Naming the next specialist (`to`) lets the supervisor route without another router call;
"unsure" (the default) leaves it to the router."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from inquiry.tools.base import Tool, ToolContext, ToolResult


class HandoffArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    reason: str = Field(
        description="Why this request is outside your scope and what the patient needs next."
    )
    to: Literal["inquiry", "knowledge", "report", "nutrition", "general", "unsure"] = Field(
        default="unsure",
        description="Who should take it: 'inquiry' (AI Care Navigator: the patient's own "
        "symptoms, where to get care, their tracker readings), 'knowledge' (AI Health "
        "Librarian: general health questions, screenings and vaccines), 'report' (AI "
        "Results Guide: lab or exam reports, lab trends), 'nutrition' (AI Nutrition Coach: "
        "weight, calories, meal plans), 'general' (AI Front Desk: service questions, "
        "anything else), or 'unsure'.",
    )


async def _handoff(args: Any, ctx: ToolContext) -> ToolResult:
    target = None if args.to == "unsure" else args.to
    return ToolResult(
        output="Returned to the coordinator for re-routing.", handoff=args.reason, handoff_to=target
    )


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
