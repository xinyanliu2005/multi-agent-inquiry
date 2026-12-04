"""Weight plan and daily log: weight, food (AI-estimated calories, editable), exercise
(AI-identified activity, calories from MET at the patient's weight).

GET    /api/me/weight?day=&days=            plan, the day in detail, and a trend
PUT    /api/me/weight/plan                  set up or change the plan (safety-checked)
PUT    /api/me/weight/days/{day}/weight     log the day's weight;  DELETE to remove it
POST   /api/me/weight/days/{day}/food       {meal, text, kcal?}: estimate unless kcal given
POST   /api/me/weight/days/{day}/exercise   {text, kcal?}: estimate unless kcal given
PATCH  /api/me/weight/entries/{entry_id}    edit {text?, kcal?, meal?}
DELETE /api/me/weight/entries/{entry_id}
DELETE /api/me/weight                       the plan and the whole log
"""

from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field, field_validator

from inquiry.api.deps import Deps, User, rate_limited
from inquiry.llm.client import LLMError
from inquiry.memory.long_term import clean_text
from inquiry.nutrition.energy import ACTIVITY_LABELS, Activity, Sex, min_goal_kg, plan_problems
from inquiry.nutrition.estimate import MAX_MEAL_KCAL, estimate_exercise, estimate_food
from inquiry.nutrition.log import (
    Meal,
    WeightPlan,
    add_entry,
    delete_all,
    delete_entry,
    delete_weight,
    exercise_kcal_at,
    get_plan,
    latest_by,
    save_plan,
    set_weight,
    summaries,
    update_entry,
    weight_on_or_before,
    weights_until,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/me/weight", tags=["weight plan"])

ESTIMATE_FAILED = (
    "Couldn't estimate the calories right now. Enter the calories yourself, or try again "
    "in a minute."
)


class PlanIn(BaseModel):
    height_cm: float = Field(ge=100, le=250)
    birth_year: int = Field(ge=1900, le=2100)
    sex: Sex
    activity: Activity
    goal_kg: float = Field(ge=30, le=300)
    pace_kg_week: float = Field(ge=0, le=1.0)
    units: str = Field(default="imperial", pattern="^(imperial|metric)$")
    screening_ok: bool


class WeightIn(BaseModel):
    weight_kg: float = Field(ge=25, le=350)


class _Text(BaseModel):
    text: str = Field(max_length=300)

    @field_validator("text")
    @classmethod
    def _clean(cls, v: str) -> str:
        v = clean_text(v)
        if not v:
            raise ValueError("text must not be empty")
        return v


class FoodIn(_Text):
    meal: Meal
    kcal: int | None = Field(default=None, ge=0, le=MAX_MEAL_KCAL)


class ExerciseIn(_Text):
    kcal: int | None = Field(default=None, ge=0, le=3000)


class EntryPatch(BaseModel):
    text: str | None = Field(default=None, max_length=300)
    kcal: int | None = Field(default=None, ge=0, le=MAX_MEAL_KCAL)
    meal: Meal | None = None


def _check_day(day: date) -> date:
    today = date.today()
    if not today - timedelta(days=366) <= day <= today + timedelta(days=1):
        raise HTTPException(422, "Pick a date within the last year.")
    return day


@router.get("")
async def overview(
    deps: Deps,
    user: User,
    day: date | None = None,
    days: int = Query(default=30, ge=7, le=90),
) -> dict[str, Any]:
    day = _check_day(day or date.today())
    plan = await get_plan(deps.store, user)
    weights = await weights_until(deps.store, user, day)  # one query for all three lookups
    trend = await summaries(deps.store, user, plan, day - timedelta(days=days - 1), day, weights)
    today = trend[-1]
    week_ago = latest_by(weights, day - timedelta(days=7))
    latest = latest_by(weights, day)
    return {
        "plan": plan.model_dump() if plan else None,
        "min_goal_kg": round(min_goal_kg(plan.height_cm), 1) if plan else None,
        "activity_labels": ACTIVITY_LABELS,
        "day": today.public(),
        "latest_weight": {"date": latest[0].isoformat(), "kg": latest[1]} if latest else None,
        "change_7d_kg": round(latest[1] - week_ago[1], 2) if latest and week_ago else None,
        "trend": [
            {k: v for k, v in d.public().items() if k not in ("food", "exercise", "energy")}
            for d in trend
        ],
    }


@router.put("/plan")
async def put_plan(body: PlanIn, deps: Deps, user: User) -> dict[str, Any]:
    problems = plan_problems(
        birth_year=body.birth_year,
        height_cm=body.height_cm,
        goal_kg=body.goal_kg,
        pace_kg_week=body.pace_kg_week,
        screening_ok=body.screening_ok,
        today=date.today(),
    )
    if problems:
        raise HTTPException(422, " ".join(problems))
    plan = await save_plan(deps.store, user, WeightPlan(**body.model_dump()))
    return plan.model_dump()


@router.put("/days/{day}/weight", status_code=204)
async def put_weight(day: date, body: WeightIn, deps: Deps, user: User) -> Response:
    await set_weight(deps.store, user, _check_day(day), body.weight_kg)
    return Response(status_code=204)


@router.delete("/days/{day}/weight", status_code=204)
async def remove_weight(day: date, deps: Deps, user: User) -> Response:
    if not await delete_weight(deps.store, user, day):
        raise HTTPException(404, "no weight logged that day")
    return Response(status_code=204)


@router.post("/days/{day}/food", status_code=201, dependencies=[rate_limited("estimates")])
async def add_food(day: date, body: FoodIn, deps: Deps, user: User) -> dict[str, Any]:
    _check_day(day)
    if body.kcal is not None:
        return await add_entry(
            deps.store, user, day, "food", meal=body.meal, text=body.text, kcal=body.kcal,
            items=[], source="entered", confidence="", note="",
        )  # fmt: skip
    try:
        est = await estimate_food(deps.llm, deps.settings, body.text)
    except LLMError as e:
        log.warning("food estimate failed kind=%s detail=%s", e.kind, e.detail)
        raise HTTPException(503, ESTIMATE_FAILED) from None
    if not est.is_food or not est.items:
        raise HTTPException(
            422, "That doesn't look like food or drink. Try describing what you ate."
        )
    return await add_entry(
        deps.store, user, day, "food", meal=body.meal, text=body.text, kcal=est.kcal,
        items=[i.model_dump() for i in est.items], source="estimated",
        confidence=est.confidence, note=est.note,
    )  # fmt: skip


@router.post("/days/{day}/exercise", status_code=201, dependencies=[rate_limited("estimates")])
async def add_exercise(day: date, body: ExerciseIn, deps: Deps, user: User) -> dict[str, Any]:
    _check_day(day)
    if body.kcal is not None:
        return await add_entry(
            deps.store, user, day, "exercise", text=body.text, kcal=body.kcal,
            activity="", minutes=0, met=0.0, source="entered", note="",
        )  # fmt: skip
    if await weight_on_or_before(deps.store, user, day) is None:
        raise HTTPException(409, "Log your weight first: exercise calories depend on it.")
    try:
        est = await estimate_exercise(deps.llm, deps.settings, body.text)
    except LLMError as e:
        log.warning("exercise estimate failed kind=%s detail=%s", e.kind, e.detail)
        raise HTTPException(503, ESTIMATE_FAILED) from None
    if not est.is_exercise:
        raise HTTPException(422, "That doesn't look like a physical activity.")
    kcal = await exercise_kcal_at(deps.store, user, day, est.met, est.minutes) or 0
    return await add_entry(
        deps.store, user, day, "exercise", text=body.text, kcal=kcal,
        activity=est.activity, minutes=est.minutes, met=est.met, source="estimated",
        note=est.note,
    )  # fmt: skip


@router.patch("/entries/{entry_id}")
async def edit_entry(entry_id: str, body: EntryPatch, deps: Deps, user: User) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    if body.text is not None:
        text = clean_text(body.text)
        if not text:
            raise HTTPException(422, "text must not be empty")
        changes["text"] = text
    if body.kcal is not None:
        changes |= {"kcal": body.kcal, "source": "entered"}
    if body.meal is not None:
        changes["meal"] = body.meal
    entry = await update_entry(deps.store, user, entry_id, **changes)
    if entry is None:
        raise HTTPException(404, "entry not found")
    return entry


@router.delete("/entries/{entry_id}", status_code=204)
async def remove_entry(entry_id: str, deps: Deps, user: User) -> Response:
    if not await delete_entry(deps.store, user, entry_id):
        raise HTTPException(404, "entry not found")
    return Response(status_code=204)


@router.delete("", status_code=204)
async def remove_all(deps: Deps, user: User) -> Response:
    await delete_all(deps.store, user)
    return Response(status_code=204)
