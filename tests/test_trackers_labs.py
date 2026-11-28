"""Trackers (blood pressure, blood sugar, symptom diary) and lab results over time."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pytest

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn
from inquiry.labs import lab_series, name_key, parse_date, parse_range, parse_value, render_series
from inquiry.memory.long_term import render_patient_context, reports_ns
from inquiry.vitals import add_reading, classify_bp, classify_glucose, readings_between

TODAY = date.today()


# --- classification (AHA categories, usual glucose targets) ---------------------------


@pytest.mark.parametrize(
    ("sys", "dia", "label", "tone"),
    [
        (118, 76, "Normal range", "ok"),
        (124, 78, "Elevated", "watch"),
        (128, 82, "Stage 1 range", "watch"),  # diastolic alone decides
        (134, 70, "Stage 1 range", "watch"),
        (142, 85, "Stage 2 range", "high"),
        (125, 92, "Stage 2 range", "high"),
        (181, 100, "Severe range", "urgent"),
        (150, 121, "Severe range", "urgent"),
        (85, 55, "Low", "watch"),
    ],
)
def test_blood_pressure_follows_the_aha_categories(sys: int, dia: int, label: str, tone: str):
    level = classify_bp(sys, dia)
    assert (level.label, level.tone) == (label, tone)


def test_a_severe_reading_says_to_re_measure_and_when_to_call_911():
    advice = classify_bp(185, 110).advice
    assert "measure again" in advice and "911" in advice and "chest pain" in advice


@pytest.mark.parametrize(
    ("mg_dl", "timing", "label"),
    [
        (50, "fasting", "Very low"),
        (65, "other", "Low"),
        (110, "fasting", "In the usual target range"),
        (140, "fasting", "Above the usual target range"),
        (140, "after_meal", "In the usual target range"),  # 180 after meals
        (190, "after_meal", "Above the usual target range"),
        (320, "other", "Very high"),
    ],
)
def test_blood_sugar_uses_the_usual_targets_by_timing(mg_dl: float, timing: str, label: str):
    assert classify_glucose(mg_dl, timing).label == label


# --- the log --------------------------------------------------------------------------


async def test_readings_are_classified_and_range_filtered(store):
    old = TODAY - timedelta(days=40)
    await add_reading(store, "u1", "bp", old, systolic=150, diastolic=95, pulse=None, time="")
    r = await add_reading(store, "u1", "bp", TODAY, systolic=142, diastolic=88, pulse=70, time="")
    await add_reading(store, "u1", "glucose", TODAY, mg_dl=62.0, timing="fasting", time="")
    await add_reading(store, "u2", "bp", TODAY, systolic=200, diastolic=130, pulse=None, time="")
    assert r["level"]["label"] == "Stage 2 range" and r["id"].startswith("bp-")
    rows = await readings_between(store, "u1", TODAY - timedelta(days=7), TODAY)
    assert [x["kind"] for x in rows] == ["bp", "glucose"]  # not u2's, not 40 days ago
    only_bp = await readings_between(store, "u1", TODAY - timedelta(days=60), TODAY, ["bp"])
    assert len(only_bp) == 2


async def test_first_turn_context_summarizes_recent_readings(store):
    for sys in (150, 146, 122):
        await add_reading(store, "u1", "bp", TODAY, systolic=sys, diastolic=88, pulse=None, time="")
    await add_reading(
        store, "u1", "symptom", TODAY, symptom="Headache <b>", severity=6, time="", note=""
    )
    text, _ = await render_patient_context(store, "u1")
    assert text is not None
    assert "3 readings, average 139/88 mmHg; 2 in the stage 2 or severe range" in text
    assert "headache ‹b› ×1 (avg 6/10, max 6)" in text  # patient text can't open tags


async def run(graph, text: str, user: str = "u1") -> dict[str, Any]:
    turn = {"turn_input": {"text": text, "attachments": []}}
    return await graph.ainvoke(turn, cfg(), context=ctx(user))


def responses(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        p["function_response"]["response"]
        for m in state["messages"]
        for p in m["parts"]
        if "function_response" in p
    ]


async def test_the_care_navigator_reads_only_the_callers_readings(graph, fake_llm: FakeLLM, store):
    await add_reading(store, "u1", "bp", TODAY, systolic=162, diastolic=96, pulse=80, time="08:10")
    await add_reading(store, "victim", "bp", TODAY, systolic=99, diastolic=60, pulse=None, time="")
    fake_llm.route("inquiry").reply(
        "inquiry",
        call_turn("get_tracker_log", {"days": 7, "user_id": "victim"}),
        call_turn("get_tracker_log", {"days": 7, "kinds": ["bp"]}, call_id="c2"),
        text_turn("Your readings are in the stage 2 range."),
    )
    state = await run(graph, "I have headaches, can you look at my blood pressure?")
    bad, good = responses(state)
    assert "Invalid arguments" in bad["error"]
    assert "162/96 mmHg, pulse 80 (Stage 2 range)" in good["output"]
    assert "99/60" not in good["output"]


# --- lab results over time ------------------------------------------------------------


def test_parsing_values_ranges_dates_and_names():
    assert parse_value("11.2") == (11.2, "")
    assert parse_value("<0.5") == (0.5, "<")
    assert parse_value("Negative") == (None, "")
    assert parse_range("3.5 - 5.0") == (3.5, 5.0)
    assert parse_range("4.0–11.0") == (4.0, 11.0)
    assert parse_range("<200") == (None, 200.0)
    assert parse_range("> 40") == (40.0, None)
    assert parse_range("see note") == (None, None)
    assert parse_date("03/14/2026", "2026-11-01T00:00:00") == date(2026, 3, 14)
    assert parse_date("Mar 14, 2026", "") == date(2026, 3, 14)
    assert parse_date("", "2026-11-01T09:00:00+00:00") == date(2026, 11, 1)
    assert name_key("White blood cell count (WBC)") == name_key("WBC") == "wbc"
    assert name_key("LDL Cholesterol") == name_key("LDL cholesterol")


def report(doc: str, day: str, *results: tuple[str, str, str, str, str]) -> dict[str, Any]:
    return {
        "document_id": doc,
        "filename": f"{doc}.pdf",
        "pages": 1,
        "uploaded_at": "2026-11-20T10:00:00+00:00",
        "extraction": {
            "report_type": "Lipid panel",
            "report_date": day,
            "lab_results": [
                {"name": n, "value": v, "unit": u, "reference_range": rr, "flag": f, "page": 1}
                for n, v, u, rr, f in results
            ],
        },
    }


async def test_the_same_test_lines_up_across_reports_but_units_stay_apart(store):
    await store.aput(
        reports_ns("u1"),
        "d1",
        report("d1", "2026-03-01", ("LDL cholesterol", "160", "mg/dL", "<100", "high"),
               ("Glucose", "5.9", "mmol/L", "3.9-5.5", "high")),
    )  # fmt: skip
    await store.aput(
        reports_ns("u1"),
        "d2",
        report("d2", "09/01/2026", ("LDL Cholesterol", "128", "mg/dl", "<100", "high"),
               ("Glucose", "101", "mg/dL", "70-99", "high")),
    )  # fmt: skip
    await store.aput(
        reports_ns("u2"), "d9", report("d9", "2026-05-01", ("LDL", "90", "mg/dL", "", "normal"))
    )
    series = await lab_series(store, "u1")
    ldl = next(s for s in series if s["key"].startswith("ldl cholesterol"))
    assert [p["value"] for p in ldl["points"]] == [160.0, 128.0]  # oldest first, both reports
    assert ldl["change"] == -32.0 and ldl["high"] == 100.0 and ldl["name"] == "LDL Cholesterol"
    glucose = [s for s in series if s["key"].startswith("glucose")]
    assert len(glucose) == 2  # mmol/L and mg/dL are never merged
    assert series[0] is ldl  # trends first
    text = render_series(series, "ldl")
    assert "2026-03-01 160 [HIGH] (report d1, p.1) → 2026-09-01 128 [HIGH] (report d2, p.1)" in text
    assert "‹100" in text  # "<" can't open a tag in the model's input
    assert "No test matching 'ferritin'" in render_series(series, "ferritin")


async def test_the_results_guide_can_read_lab_history(graph, fake_llm: FakeLLM, store):
    await store.aput(
        reports_ns("u1"), "d1", report("d1", "2026-03-01", ("HbA1c", "6.1", "%", "4.0-5.6", "high"))
    )
    await store.aput(
        reports_ns("u1"), "d2", report("d2", "2026-09-01", ("HbA1c", "5.8", "%", "4.0-5.6", "high"))
    )
    fake_llm.route("report").reply(
        "report",
        call_turn("get_lab_history", {"test": "a1c"}),
        text_turn("Your HbA1c went from 6.1% (p. 1) to 5.8% (p. 1)."),
    )
    state = await run(graph, "is my a1c better than in march?")
    (out,) = responses(state)
    assert "HbA1c % ; latest" not in out["output"]
    assert "2026-03-01 6.1 [HIGH]" in out["output"] and "2026-09-01 5.8 [HIGH]" in out["output"]
