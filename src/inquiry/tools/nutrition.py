"""`get_nutrition_log`: the patient's weight plan and recent daily log, with the energy math
already done (AI Nutrition Coach). Read-only; the namespace comes from RunContext."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from inquiry.nutrition.log import day_date, entries_between, get_plan, render_log, summaries
from inquiry.tools.base import Tool, ToolContext, ToolResult


class GetNutritionLogArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")  # no user id: always the caller's own log
    days: int = Field(default=7, ge=1, le=30, description="How many recent days, 1 to 30.")


async def _get(args: Any, ctx: ToolContext) -> ToolResult:
    store = ctx.runtime.store
    if store is None:
        return ToolResult(error="The weight log is not available right now.")
    user = ctx.runtime.context.user_id
    plan = await get_plan(store, user)
    # The patient's local date isn't known here; allow one day ahead of the server's.
    today = date.today()
    recent = await entries_between(
        store, user, today - timedelta(days=args.days), today + timedelta(days=1)
    )
    end = max([today, *(day_date(e["day"]) for e in recent)])
    days = await summaries(store, user, plan, end - timedelta(days=args.days - 1), end)
    return ToolResult(output=render_log(plan, days, end))


GET_NUTRITION_LOG = Tool(
    name="get_nutrition_log",
    description=(
        "Read the patient's weight plan and recent daily log: weights, meals with calories, "
        "exercise, baseline burn, suggested intake, and each day's balance (eaten minus "
        "burnt), all already calculated. Read-only."
    ),
    args_model=GetNutritionLogArgs,
    handler=_get,
)
