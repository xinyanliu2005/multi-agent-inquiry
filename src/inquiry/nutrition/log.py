"""The weight plan and daily log, in the long-term store.

    ("patients", user_id, "weight_plan")  key "plan" -> plan settings
    ("patients", user_id, "weight_log")   one item per weight / food / exercise entry:
        w-<day>          {kind: "weight", day, weight_kg, updated_at}
        f-<day>-<hex>    {kind: "food", day, meal, text, items, kcal, source, confidence, note, ...}
        x-<day>-<hex>    {kind: "exercise", day, text, activity, minutes, met, kcal, source, ...}

`day` is the date as an 8-digit number (20261123). Range filters compare it as a number in
the in-memory store and as text in Postgres; a fixed width makes both orders the same.
Namespaces come from the authenticated user (invariant 7).
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from inquiry.nutrition.energy import (
    KG_PER_LB,
    Activity,
    Energy,
    Sex,
    energy,
    exercise_kcal,
)

Meal = Literal["breakfast", "lunch", "dinner", "snack"]
MEALS: tuple[str, ...] = ("breakfast", "lunch", "dinner", "snack")
MAX_ITEMS_PER_QUERY = 2000


class WeightPlan(BaseModel):
    height_cm: float = Field(ge=100, le=250)
    birth_year: int = Field(ge=1900, le=2100)
    sex: Sex
    activity: Activity
    goal_kg: float = Field(ge=30, le=300)
    pace_kg_week: float = Field(ge=0, le=1.0)
    units: Literal["imperial", "metric"] = "imperial"
    screening_ok: bool = False
    updated_at: str = ""


def plan_ns(user_id: str) -> tuple[str, ...]:
    return ("patients", user_id, "weight_plan")


def log_ns(user_id: str) -> tuple[str, ...]:
    return ("patients", user_id, "weight_log")


def day_int(d: date) -> int:
    return d.year * 10000 + d.month * 100 + d.day


def day_date(n: int) -> date:
    return date(n // 10000, n // 100 % 100, n % 100)


def _now() -> str:
    return datetime.now(UTC).isoformat()


# --- plan ------------------------------------------------------------------------------


async def get_plan(store: BaseStore, user_id: str) -> WeightPlan | None:
    item = await store.aget(plan_ns(user_id), "plan")
    return WeightPlan.model_validate(item.value) if item else None


async def save_plan(store: BaseStore, user_id: str, plan: WeightPlan) -> WeightPlan:
    plan = plan.model_copy(update={"updated_at": _now()})
    await store.aput(plan_ns(user_id), "plan", plan.model_dump())
    return plan


async def delete_all(store: BaseStore, user_id: str) -> int:
    n = 0
    for ns in (plan_ns(user_id), log_ns(user_id)):
        while items := await store.asearch(ns, limit=500):
            for item in items:
                await store.adelete(ns, item.key)
                n += 1
    return n


# --- entries ---------------------------------------------------------------------------


async def set_weight(store: BaseStore, user_id: str, day: date, weight_kg: float) -> None:
    n = day_int(day)
    value = {"kind": "weight", "day": n, "weight_kg": round(weight_kg, 2), "updated_at": _now()}
    await store.aput(log_ns(user_id), f"w-{n}", value)


async def delete_weight(store: BaseStore, user_id: str, day: date) -> bool:
    key = f"w-{day_int(day)}"
    if await store.aget(log_ns(user_id), key) is None:
        return False
    await store.adelete(log_ns(user_id), key)
    return True


async def add_entry(
    store: BaseStore, user_id: str, day: date, kind: Literal["food", "exercise"], **value: Any
) -> dict[str, Any]:
    n = day_int(day)
    key = f"{ {'food': 'f', 'exercise': 'x'}[kind] }-{n}-{uuid.uuid4().hex[:10]}"
    record = {"kind": kind, "day": n, **value, "created_at": _now(), "updated_at": _now()}
    await store.aput(log_ns(user_id), key, record)
    return {"id": key, **record}


async def get_entry(store: BaseStore, user_id: str, entry_id: str) -> dict[str, Any] | None:
    item = await store.aget(log_ns(user_id), entry_id)
    return {"id": item.key, **item.value} if item else None


async def update_entry(
    store: BaseStore, user_id: str, entry_id: str, **changes: Any
) -> dict[str, Any] | None:
    current = await get_entry(store, user_id, entry_id)
    if current is None or current["kind"] not in ("food", "exercise"):
        return None
    current.pop("id")
    record = {**current, **changes, "updated_at": _now()}
    await store.aput(log_ns(user_id), entry_id, record)
    return {"id": entry_id, **record}


async def delete_entry(store: BaseStore, user_id: str, entry_id: str) -> bool:
    item = await store.aget(log_ns(user_id), entry_id)
    if item is None or item.value.get("kind") not in ("food", "exercise"):
        return False
    await store.adelete(log_ns(user_id), entry_id)
    return True


async def entries_between(store: BaseStore, user_id: str, start: date, end: date) -> list[dict]:
    items = await store.asearch(
        log_ns(user_id),
        filter={"day": {"$gte": day_int(start), "$lte": day_int(end)}},
        limit=MAX_ITEMS_PER_QUERY,
    )
    return sorted(
        ({"id": i.key, **i.value} for i in items),
        key=lambda e: (e["day"], e.get("created_at", ""), e["id"]),
    )


Weights = list[tuple[int, float]]  # (day as 8-digit int, kg), oldest first


async def weights_until(store: BaseStore, user_id: str, day: date) -> Weights:
    """Every logged weight up to `day`, oldest first: one query that answers any number
    of "latest weight on or before" questions (the overview asks three)."""
    items = await store.asearch(
        log_ns(user_id),
        filter={"kind": "weight", "day": {"$lte": day_int(day)}},
        limit=MAX_ITEMS_PER_QUERY,
    )
    return sorted((int(i.value["day"]), float(i.value["weight_kg"])) for i in items)


def latest_by(weights: Weights, day: date) -> tuple[date, float] | None:
    n = day_int(day)
    found = [w for w in weights if w[0] <= n]
    return (day_date(found[-1][0]), found[-1][1]) if found else None


async def weight_on_or_before(
    store: BaseStore, user_id: str, day: date
) -> tuple[date, float] | None:
    """The most recent logged weight up to `day` (the baseline uses it on days without one)."""
    return latest_by(await weights_until(store, user_id, day), day)


async def exercise_kcal_at(
    store: BaseStore, user_id: str, day: date, met: float, minutes: float
) -> int | None:
    found = await weight_on_or_before(store, user_id, day)
    return exercise_kcal(met, minutes, found[1]) if found else None


# --- daily summaries ------------------------------------------------------------------


@dataclass
class DaySummary:
    day: date
    weight_kg: float | None  # logged that day
    weight_used: float | None  # latest weight up to that day (drives the baseline)
    food: list[dict[str, Any]] = field(default_factory=list)
    exercise: list[dict[str, Any]] = field(default_factory=list)
    energy: Energy | None = None

    @property
    def eaten(self) -> int:
        return sum(int(e.get("kcal") or 0) for e in self.food)

    @property
    def exercised(self) -> int:
        return sum(int(e.get("kcal") or 0) for e in self.exercise)

    @property
    def burnt(self) -> int | None:
        return self.energy.maintenance + self.exercised if self.energy else None

    @property
    def balance(self) -> int | None:
        """Eaten minus burnt; negative is a deficit. None until food is logged."""
        return self.eaten - self.burnt if self.food and self.burnt is not None else None

    def public(self) -> dict[str, Any]:
        e = self.energy
        return {
            "date": self.day.isoformat(),
            "weight_kg": self.weight_kg,
            "weight_used_kg": self.weight_used,
            "food": self.food,
            "exercise": self.exercise,
            "eaten": self.eaten,
            "exercised": self.exercised,
            "maintenance": e.maintenance if e else None,
            "burnt": self.burnt,
            "balance": self.balance,
            "target": e.target if e else None,
            "energy": e.__dict__ if e else None,
        }


async def summaries(
    store: BaseStore,
    user_id: str,
    plan: WeightPlan | None,
    start: date,
    end: date,
    weights: Weights | None = None,
) -> list[DaySummary]:
    """One summary per day. Pass `weights` (from weights_until) when the caller already
    has them, to save a query."""
    entries = await entries_between(store, user_id, start, end)
    before = (
        latest_by(weights, start - timedelta(days=1))
        if weights is not None
        else await weight_on_or_before(store, user_id, start - timedelta(days=1))
    )
    current = before[1] if before else None
    out: list[DaySummary] = []
    day = start
    while day <= end:
        n = day_int(day)
        todays = [e for e in entries if e["day"] == n]
        logged = next((e["weight_kg"] for e in todays if e["kind"] == "weight"), None)
        if logged is not None:
            current = float(logged)
        summary = DaySummary(
            day=day,
            weight_kg=float(logged) if logged is not None else None,
            weight_used=current,
            food=[e for e in todays if e["kind"] == "food"],
            exercise=[e for e in todays if e["kind"] == "exercise"],
        )
        if plan and current is not None:
            summary.energy = energy(
                sex=plan.sex,
                height_cm=plan.height_cm,
                birth_year=plan.birth_year,
                activity=plan.activity,
                goal_kg=plan.goal_kg,
                pace_kg_week=plan.pace_kg_week,
                weight_kg=current,
                on=day,
            )
        out.append(summary)
        day += timedelta(days=1)
    return out


# --- what the model sees ---------------------------------------------------------------


def fmt_weight(kg: float, units: str) -> str:
    return f"{kg / KG_PER_LB:.1f} lb" if units == "imperial" else f"{kg:.1f} kg"


def _data(text: str) -> str:
    return str(text).replace("<", "‹").replace(">", "›")


def render_log(plan: WeightPlan | None, days: Sequence[DaySummary], today: date) -> str:
    """Compact text for the AI Nutrition Coach. Numbers are computed here, not by the model."""
    if plan is None:
        return (
            "The patient hasn't set up a weight plan yet. They can do it on the Weight plan "
            "page (sidebar): height, birth year, activity, and goal."
        )
    u = plan.units
    lines = [
        f"Weight plan (patient prefers {'pounds' if u == 'imperial' else 'kilograms'}): "
        f"{plan.sex}, born {plan.birth_year}, height {plan.height_cm:.0f} cm, daily activity "
        f"'{plan.activity}', goal {fmt_weight(plan.goal_kg, u)}, pace "
        f"{fmt_weight(plan.pace_kg_week, u)}/week.",
        f"Latest day in this log: {today.isoformat()} ({today:%A}).",
    ]
    weights = [(d.day, d.weight_kg) for d in days if d.weight_kg is not None]
    if weights:
        first, last = weights[0], weights[-1]
        change = last[1] - first[1]
        sign = "+" if change > 0 else "−" if change < 0 else "±"
        lines.append(
            "Weights: "
            + ", ".join(f"{d:%b %d} {fmt_weight(w, u)}" for d, w in weights[-10:])
            + (
                f" (change since {first[0]:%b %d}: {sign}{fmt_weight(abs(change), u)})"
                if len(weights) > 1
                else ""
            )
        )
    else:
        lines.append("No weight logged in this period.")
    latest_energy = next((d.energy for d in reversed(days) if d.energy), None)
    if latest_energy:
        e = latest_energy
        lines.append(
            f"Baseline burn {e.maintenance} kcal/day (BMR {e.bmr}), suggested intake "
            f"{e.target} kcal/day (deficit {e.deficit})"
            + (", held at the safe minimum" if e.floor_applied else "")
            + f". BMI {e.bmi}."
        )
    lines.append("Days (eaten − burnt = balance; negative is a deficit):")
    for d in days:
        if not d.food and not d.exercise:
            lines.append(f"- {d.day:%a %b %d}: nothing logged")
            continue
        meals = "; ".join(
            f"{m}: "
            + ", ".join(
                f"{_data(e['text'])} {int(e.get('kcal') or 0)}"
                for e in d.food
                if e.get("meal") == m
            )
            for m in MEALS
            if any(e.get("meal") == m for e in d.food)
        )
        ex = ", ".join(f"{_data(e['text'])} {int(e.get('kcal') or 0)}" for e in d.exercise)
        bal = f"{d.balance:+d}" if d.balance is not None else "n/a (no food logged)"
        lines.append(
            f"- {d.day:%a %b %d}: eaten {d.eaten} ({meals or 'no food logged'}); "
            f"exercise {d.exercised}{f' ({ex})' if ex else ''}; burnt {d.burnt}; balance {bal}"
        )
    return "\n".join(lines)
