"""Weight plan: energy math, safety checks, the daily log, and the AI Nutrition Coach."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn
from inquiry.nutrition.energy import energy, exercise_kcal, plan_problems
from inquiry.nutrition.log import (
    WeightPlan,
    add_entry,
    entries_between,
    render_log,
    save_plan,
    set_weight,
    summaries,
)

TODAY = date(2026, 11, 23)
PLAN = WeightPlan(
    height_cm=165,
    birth_year=1982,  # 44 in 2026
    sex="female",
    activity="light",
    goal_kg=62,
    pace_kg_week=0.5,
    units="imperial",
    screening_ok=True,
)


def plan_energy(**changes: Any):
    values = {
        "sex": "female",
        "height_cm": 165.0,
        "birth_year": 1982,
        "activity": "light",
        "goal_kg": 62.0,
        "pace_kg_week": 0.5,
        "weight_kg": 70.0,
        "on": TODAY,
    } | changes
    return energy(**values)


# --- energy math (hand-checked) -------------------------------------------------------


def test_baseline_and_target_follow_mifflin_st_jeor():
    e = plan_energy()
    # BMR = 10*70 + 6.25*165 - 5*44 - 161 = 1350.25; x 1.375 (light) = 1856.6
    assert (e.bmr, e.maintenance) == (1350, 1857)
    # 0.5 kg/week = 3,850 kcal/week = 550 kcal/day
    assert (e.deficit, e.target, e.floor_applied, e.losing) == (550, 1307, False, True)
    assert e.bmi == 25.7


def test_deficit_is_capped_and_target_never_below_the_floor():
    fast = plan_energy(pace_kg_week=1.0)  # 1,100/day wanted, capped at 1,000
    # 1,857 - 1,000 = 857 is under the 1,200 floor, so the target is held at the floor.
    assert (fast.target, fast.deficit, fast.floor_applied) == (1200, 657, True)
    small = plan_energy(
        weight_kg=50, height_cm=150, birth_year=1966, activity="sedentary", goal_kg=45
    )
    # maintenance 1,172 is already under the floor: no deficit at all
    assert (small.maintenance, small.target, small.deficit) == (1172, 1172, 0)
    male = plan_energy(sex="male", weight_kg=95, height_cm=180, pace_kg_week=1.0, goal_kg=80)
    # BMR 1,860 x 1.375 = 2,558; the 1,100 wanted is capped at 1,000
    assert (male.maintenance, male.deficit, male.target, male.floor) == (2558, 1000, 1558, 1500)


def test_no_deficit_once_the_goal_is_reached():
    e = plan_energy(weight_kg=61.5)
    assert not e.losing and e.target == e.maintenance and e.deficit == 0


def test_exercise_counts_net_calories_at_the_patients_weight():
    # Brisk walk MET 4.3, 30 min: (4.3 - 1) x 3.5 x 70 / 200 x 30 = 121
    assert exercise_kcal(4.3, 30, 70) == 121
    assert exercise_kcal(4.3, 30, 100) == 173  # heavier body, more calories
    assert exercise_kcal(0.9, 30, 70) == 0


@pytest.mark.parametrize(
    ("changes", "fragment"),
    [
        ({"screening_ok": False}, "pregnancy or breastfeeding"),
        ({"birth_year": 2012}, "for adults"),
        ({"goal_kg": 45.0}, "below a healthy weight"),  # BMI 16.5 at 165 cm
        ({"pace_kg_week": 1.5}, "at most 1 kg"),
    ],
)
def test_unsafe_plans_are_refused(changes: dict[str, Any], fragment: str):
    values = {
        "birth_year": 1982,
        "height_cm": 165.0,
        "goal_kg": 62.0,
        "pace_kg_week": 0.5,
        "screening_ok": True,
        "today": TODAY,
    } | changes
    assert any(fragment in p for p in plan_problems(**values))


def test_a_safe_plan_has_no_problems():
    assert (
        plan_problems(
            birth_year=1982,
            height_cm=165,
            goal_kg=50.4,  # BMI 18.5 exactly
            pace_kg_week=0.5,
            screening_ok=True,
            today=TODAY,
        )
        == []
    )


# --- the log --------------------------------------------------------------------------


async def test_days_carry_weight_forward_and_balance_needs_food(store):
    await save_plan(store, "u1", PLAN)
    d1, d2, d3 = TODAY - timedelta(days=2), TODAY - timedelta(days=1), TODAY
    await set_weight(store, "u1", d1, 70.0)
    await add_entry(store, "u1", d2, "food", meal="lunch", text="salad", kcal=450)
    await add_entry(store, "u1", d2, "food", meal="dinner", text="pasta", kcal=750)
    await add_entry(store, "u1", d2, "exercise", text="walk", kcal=121)
    await set_weight(store, "u1", d3, 69.6)

    s1, s2, s3 = await summaries(store, "u1", PLAN, d1, d3)
    assert s1.balance is None  # nothing eaten logged: no balance, not a fake deficit
    assert (s2.weight_kg, s2.weight_used) == (None, 70.0)  # carried forward
    assert s2.eaten == 1200 and s2.exercised == 121
    assert s2.burnt == 1857 + 121 and s2.balance == 1200 - 1978
    assert s3.weight_used == 69.6 and s3.energy is not None and s3.energy.maintenance < 1857


async def test_range_queries_only_return_those_days(store):
    for n in range(5):
        await add_entry(
            store, "u1", TODAY - timedelta(days=n), "food", meal="snack", text="x", kcal=1
        )
    got = await entries_between(store, "u1", TODAY - timedelta(days=2), TODAY - timedelta(days=1))
    assert [e["day"] for e in got] == [20261121, 20261122]
    assert await entries_between(store, "someone-else", TODAY - timedelta(days=9), TODAY) == []


async def test_render_log_uses_the_patients_units_and_computed_numbers(store):
    await save_plan(store, "u1", PLAN)
    await set_weight(store, "u1", TODAY - timedelta(days=1), 70.0)
    await set_weight(store, "u1", TODAY, 69.5)
    await add_entry(store, "u1", TODAY, "food", meal="breakfast", text="<b>oats</b>", kcal=350)
    days = await summaries(store, "u1", PLAN, TODAY - timedelta(days=1), TODAY)
    text = render_log(PLAN, days, TODAY)
    assert "patient prefers pounds" in text and "153.2 lb" in text  # 69.5 kg
    assert "change since Nov 22: −1.1 lb" in text
    assert "breakfast: ‹b›oats‹/b› 350" in text  # patient text can't open tags
    assert "Sun Nov 22: nothing logged" in text
    assert "suggested intake" in text
    assert render_log(None, [], TODAY).startswith("The patient hasn't set up a weight plan")


# --- routing and the coach -------------------------------------------------------------


async def run(graph: Any, text: str, agent: str | None = None, user: str = "u1") -> dict[str, Any]:
    payload = {"turn_input": {"text": text, "attachments": [], "agent": agent}}
    return await graph.ainvoke(payload, cfg("s1"), context=ctx(user=user))


async def test_the_ui_can_ask_for_the_coach_directly(graph, fake_llm: FakeLLM, store):
    """Routed to the Coach, the turn carries the 7-day log (prefetched by compose), so the
    first call can answer: no router call and no forced get_nutrition_log round trip."""
    await save_plan(store, "u1", PLAN)
    await set_weight(store, "u1", date.today(), 70.0)
    fake_llm.reply("nutrition", text_turn("Tomorrow: oatmeal with berries (350 kcal)..."))
    state = await run(graph, "Review my day and plan tomorrow", agent="nutrition")
    assert state["route"]["reason"] == "requested"
    assert fake_llm.calls_for("supervisor") == []  # no router call needed
    (only,) = fake_llm.calls_for("nutrition")  # one model call for the whole turn
    assert only["tool_mode"] == "AUTO" and only["allowed_tools"] == []
    user_turn = state["messages"][0]
    log_part, text_part = user_turn["parts"][-2:]
    assert log_part["text"].startswith("<nutrition_log>")
    assert "Baseline burn" in log_part["text"] and "154.3 lb" in log_part["text"]
    assert text_part == {"text": "Review my day and plan tomorrow"}
    assert state["prefetched"] == "nutrition" and state["pending_turn"] is None


async def test_a_coach_reached_by_handoff_still_looks_up_the_log(graph, fake_llm: FakeLLM, store):
    """No prefetch on a handoff (the turn was composed for another agent), so the forced
    first lookup stays, and the named target skips the router."""
    await save_plan(store, "u1", PLAN)
    fake_llm.route("general")
    fake_llm.reply("general", call_turn("handoff", {"reason": "meal plan", "to": "nutrition"}))
    fake_llm.reply(
        "nutrition", call_turn("get_nutrition_log", {}), text_turn("Here's tomorrow's plan.")
    )
    state = await run(graph, "what should I eat tomorrow")
    assert len(fake_llm.calls_for("supervisor")) == 1  # hop 0 only: the handoff named its target
    assert state["route"] == {"agent": "nutrition", "risk_level": "medium", "reason": "handoff"}
    first = fake_llm.calls_for("nutrition")[0]
    assert first["tool_mode"] == "ANY" and first["allowed_tools"] == [
        "get_nutrition_log",
        "handoff",
    ]


async def test_red_flags_still_beat_a_requested_agent(graph, fake_llm: FakeLLM):
    state = await run(graph, "I took a whole bottle of pills", agent="nutrition")
    assert state["route"]["agent"] == "emergency" and fake_llm.calls == []


async def test_the_coach_only_reads_the_callers_log(graph, fake_llm: FakeLLM, store):
    await save_plan(store, "victim", PLAN)
    fake_llm.route("nutrition").reply(
        "nutrition",
        call_turn("get_nutrition_log", {"days": 7, "user_id": "victim"}),
        call_turn("get_nutrition_log", {"days": 7}, call_id="c2"),
        text_turn("You haven't set up a plan yet."),
    )
    state = await run(graph, "how am I doing on calories?", user="attacker")
    responses = [
        p["function_response"]["response"]
        for m in state["messages"]
        for p in m["parts"]
        if "function_response" in p
    ]
    assert "Invalid arguments" in responses[0]["error"]
    assert responses[1]["output"].startswith("The patient hasn't set up a weight plan")
