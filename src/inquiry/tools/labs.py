"""`get_lab_history`: the same test across the patient's uploaded reports, oldest to newest,
with each point's report and page (AI Results Guide). Read-only; built from the stored
extractions in the caller's own `reports` namespace (RunContext)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from inquiry.labs import lab_series, render_series
from inquiry.tools.base import Tool, ToolContext, ToolResult


class GetLabHistoryArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no user id: always the caller's own reports
    test: str = Field(
        default="",
        max_length=80,
        description="Part of a test name as printed, e.g. 'LDL' or 'hemoglobin'. Empty for "
        "every test.",
    )


async def _get(args: Any, ctx: ToolContext) -> ToolResult:
    store = ctx.runtime.store
    if store is None:
        return ToolResult(error="Lab results are not available right now.")
    series = await lab_series(store, ctx.runtime.context.user_id)
    return ToolResult(output=render_series(series, args.test))


GET_LAB_HISTORY = Tool(
    name="get_lab_history",
    description=(
        "Read how the patient's lab results changed across all their uploaded reports: for "
        "each test, every value with its date, flag, report id and page. Use it when the "
        "patient asks whether a result went up or down, or to compare with earlier reports. "
        "Read-only."
    ),
    args_model=GetLabHistoryArgs,
    handler=_get,
)
