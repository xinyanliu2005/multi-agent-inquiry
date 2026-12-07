"""Trackers page (`?view=trackers`): blood pressure, blood sugar, and a symptom diary.

Each reading comes back from the API already classified (inquiry.vitals: AHA blood
pressure categories, usual blood sugar targets), so this page only converts units and
draws. Red is used only for the severe-reading guidance, as everywhere else in the app.
"""

from __future__ import annotations

import html
from datetime import date, datetime, timedelta
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from common import api, error_detail, flash, show_chat
from weight_page import GREEN, LINE, SLATE, _axis_x, _noon, _style

AMBER_MARK = "#D9892B"  # validated with GREEN for CVD separation (weight page)
MG_DL_PER_MMOL = 18.016
TIMING = {
    "fasting": "Fasting",
    "before_meal": "Before a meal",
    "after_meal": "1–2 h after a meal",
    "bedtime": "Bedtime",
    "other": "Other",
}
TONE_PILL = {"ok": "ok", "watch": "wait", "high": "wait", "urgent": "bad"}
DAYS = 30


def fetch(days: int = DAYS) -> list[dict[str, Any]]:
    r = api("GET", "/api/me/trackers", params={"days": days})
    return r.json()["readings"] if r.status_code == 200 else []


def glucose_unit() -> str:
    return st.session_state.get("glucose-unit", "mg/dL")


def show_glucose(mg_dl: float) -> str:
    if glucose_unit() == "mmol/L":
        return f"{mg_dl / MG_DL_PER_MMOL:.1f}"
    return f"{mg_dl:.0f}"


def call(method: str, path: str, done: str, **kw: Any) -> None:
    r = api(method, path, **kw)
    if r.status_code >= 400:
        st.error(error_detail(r, "Couldn't save that. Please check the values and try again."))
        return
    st.session_state.flash = done
    st.rerun()


def when(r: dict[str, Any]) -> str:
    d = date.fromisoformat(r["date"])
    label = "Today" if d == date.today() else f"{d:%a %b} {d.day}"
    return f"{label} {r['time']}" if r.get("time") else label


def pill(level: dict[str, Any] | None) -> str:
    if not level:
        return ""
    tone = TONE_PILL.get(level["tone"], "wait")
    return f'<i class="pill {tone}">{html.escape(level["label"])}</i>'


# --- the severe-reading banner --------------------------------------------------------


def alert(readings: list[dict[str, Any]]) -> None:
    """The most recent blood pressure or blood sugar reading in the severe range, if it was
    logged in the last two days, gets the guidance in red at the top of the page."""
    recent = date.today() - timedelta(days=1)
    for kind in ("bp", "glucose"):
        latest = next((r for r in reversed(readings) if r["kind"] == kind), None)
        if not latest or latest["level"]["tone"] != "urgent":
            continue
        if date.fromisoformat(latest["date"]) < recent:
            continue
        value = (
            f"{latest['systolic']}/{latest['diastolic']} mmHg"
            if kind == "bp"
            else f"{show_glucose(latest['mg_dl'])} {glucose_unit()}"
        )
        st.markdown(
            f'<div class="alarm-card"><b>{html.escape(latest["level"]["label"])}: {value}</b>'
            f"<span>{html.escape(latest['level']['advice'])}</span></div>",
            unsafe_allow_html=True,
        )


# --- stat tiles ------------------------------------------------------------------------


def tiles(readings: list[dict[str, Any]]) -> None:
    since = (date.today() - timedelta(days=13)).isoformat()
    recent = [r for r in readings if r["date"] >= since]

    def tile(label: str, value: str, sub: str) -> str:
        return (
            f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
        )

    bp = [r for r in recent if r["kind"] == "bp"]
    if bp:
        last = bp[-1]
        avg_s = round(sum(r["systolic"] for r in bp) / len(bp))
        avg_d = round(sum(r["diastolic"] for r in bp) / len(bp))
        bp_tile = tile(
            "Blood pressure",
            f"{last['systolic']}/{last['diastolic']}<small>mmHg</small>",
            f"{pill(last['level'])} 14-day average {avg_s}/{avg_d}",
        )
    else:
        bp_tile = tile("Blood pressure", "—", "No readings in the last 14 days")
    sugar = [r for r in recent if r["kind"] == "glucose"]
    if sugar:
        last = sugar[-1]
        sugar_tile = tile(
            "Blood sugar",
            f"{show_glucose(last['mg_dl'])}<small>{glucose_unit()}</small>",
            f"{pill(last['level'])} {TIMING.get(last.get('timing', 'other'), '')}",
        )
    else:
        sugar_tile = tile("Blood sugar", "—", "No readings in the last 14 days")
    symptoms = [r for r in recent if r["kind"] == "symptom"]
    if symptoms:
        counts: dict[str, int] = {}
        for r in symptoms:
            counts[r["symptom"].capitalize()] = counts.get(r["symptom"].capitalize(), 0) + 1
        top = max(counts, key=lambda k: counts[k])
        sym_tile = tile(
            "Symptom diary",
            f"{len(symptoms)}<small>entries</small>",
            f"Most often: {html.escape(top)} ({counts[top]}×)",
        )
    else:
        sym_tile = tile("Symptom diary", "—", "Nothing logged in the last 14 days")
    st.markdown(
        f'<div class="kpis quality">{bp_tile}{sugar_tile}{sym_tile}</div>', unsafe_allow_html=True
    )


# --- one row per reading --------------------------------------------------------------


def reading_row(r: dict[str, Any]) -> None:
    with st.container(key=f"entry-{r['id']}"):
        if r["kind"] == "bp":
            pulse = f" · pulse {r['pulse']}" if r.get("pulse") else ""
            main = f"{r['systolic']}/{r['diastolic']} mmHg{pulse}"
        elif r["kind"] == "glucose":
            main = (
                f"{show_glucose(r['mg_dl'])} {glucose_unit()} · "
                f"{TIMING.get(r.get('timing', 'other'), '').lower()}"
            )
        else:
            main = f"{r['symptom']} · {r['severity']}/10"
        note = f" · {r['note']}" if r.get("note") else ""
        text, drop = st.columns([12, 1], vertical_alignment="center", gap="small")
        text.markdown(
            f'<div class="entry">{html.escape(main)} {pill(r.get("level"))}'
            f"<small>{html.escape(when(r) + note)}</small></div>",
            unsafe_allow_html=True,
        )
        if drop.button(
            ":material/close:", key=f"forget-vital-{r['id']}", type="tertiary", help="Remove"
        ):
            call("DELETE", f"/api/me/trackers/{r['id']}", "Removed")


def readings_list(rows: list[dict[str, Any]], empty: str) -> None:
    if not rows:
        st.markdown(f'<div class="rec-none">{empty}</div>', unsafe_allow_html=True)
        return
    for r in reversed(rows[-12:]):
        reading_row(r)
    if len(rows) > 12:
        st.markdown(
            f'<div class="rec-none">{len(rows) - 12} older readings are in the table below.</div>',
            unsafe_allow_html=True,
        )


# --- forms ----------------------------------------------------------------------------


def _when_inputs(prefix: str, left: Any, right: Any) -> tuple[date, str]:
    today = date.today()
    day = left.date_input(
        "Date",
        today,
        min_value=today - timedelta(days=365),
        max_value=today,
        key=f"{prefix}-day",
        format="MM/DD/YYYY",
    )
    t = right.time_input(
        "Time", datetime.now().time().replace(second=0, microsecond=0), key=f"{prefix}-time"
    )
    picked = day if isinstance(day, date) else today
    return picked, t.strftime("%H:%M") if t else ""


def bp_form() -> None:
    with st.form("add-bp", border=False, clear_on_submit=True):
        a, b, c, d, e = st.columns([1, 1, 1, 1.35, 1], gap="small")
        sys = a.number_input("Top number", 50, 300, None, placeholder="120", help="Systolic")
        dia = b.number_input("Bottom number", 30, 200, None, placeholder="80", help="Diastolic")
        pulse = c.number_input("Pulse", 20, 250, None, placeholder="optional")
        day, t = _when_inputs("bp", d, e)
        note = st.text_input(
            "Note (optional)", max_chars=200, placeholder="e.g. after a walk, left arm"
        )
        if st.form_submit_button("Add reading", type="primary", icon=":material/add:"):
            if not sys or not dia:
                st.error("Enter both numbers.")
                return
            body = {
                "day": day.isoformat(),
                "time": t,
                "systolic": int(sys),
                "diastolic": int(dia),
                "pulse": int(pulse) if pulse else None,
                "note": note,
            }
            call("POST", "/api/me/trackers/bp", "Blood pressure added", json=body)


def glucose_form() -> None:
    unit = glucose_unit()
    with st.form("add-glucose", border=False, clear_on_submit=True):
        a, b, c, d = st.columns([1.3, 1.6, 1.35, 1], gap="small")
        if unit == "mmol/L":
            value = a.number_input(
                f"Blood sugar ({unit})", 0.6, 44.0, None, step=0.1, placeholder="5.5"
            )
        else:
            value = a.number_input(f"Blood sugar ({unit})", 10, 800, None, placeholder="100")
        timing = b.selectbox("When", list(TIMING), format_func=lambda k: TIMING[k])
        day, t = _when_inputs("glucose", c, d)
        note = st.text_input(
            "Note (optional)", max_chars=200, placeholder="e.g. after pasta dinner"
        )
        if st.form_submit_button("Add reading", type="primary", icon=":material/add:"):
            if not value:
                st.error("Enter your blood sugar.")
                return
            mg_dl = float(value) * MG_DL_PER_MMOL if unit == "mmol/L" else float(value)
            body = {
                "day": day.isoformat(),
                "time": t,
                "mg_dl": round(mg_dl, 1),
                "timing": timing,
                "note": note,
            }
            call("POST", "/api/me/trackers/glucose", "Blood sugar added", json=body)


def symptom_form(known: list[str]) -> None:
    with st.form("add-symptom", border=False, clear_on_submit=True):
        a, b, c, d = st.columns([2, 1.6, 1.35, 1], gap="small")
        symptom = a.text_input(
            "Symptom",
            max_chars=80,
            placeholder=", ".join(known[:3]) if known else "e.g. headache, knee pain, cough",
        )
        severity = b.slider("How bad (0–10)", 0, 10, 4)
        day, t = _when_inputs("symptom", c, d)
        note = st.text_input(
            "Note (optional)", max_chars=200, placeholder="What helped or made it worse?"
        )
        if st.form_submit_button("Add to diary", type="primary", icon=":material/add:"):
            if not symptom.strip():
                st.error("Say which symptom.")
                return
            body = {
                "day": day.isoformat(),
                "time": t,
                "symptom": symptom.strip(),
                "severity": severity,
                "note": note,
            }
            call("POST", "/api/me/trackers/symptom", "Added to your diary", json=body)


# --- charts ---------------------------------------------------------------------------


def _at(r: dict[str, Any]) -> str:
    """Date and time for the x axis; untimed readings sit at noon (see weight_page._noon)."""
    return f"{r['date']}T{r['time']}:00" if r.get("time") else _noon(r["date"])


def _frame(rows: list[dict[str, Any]], **cols: Any) -> pd.DataFrame:
    return pd.DataFrame([{"date": _at(r), **{k: f(r) for k, f in cols.items()}} for r in rows])


def bp_chart(rows: list[dict[str, Any]], start: date, end: date) -> None:
    long = pd.DataFrame(
        [
            {
                "date": _at(r),
                "mmHg": r[k],
                "series": name,
                "label": r["level"]["label"],
                "reading": f"{r['systolic']}/{r['diastolic']}",
            }
            for r in rows
            for k, name in (("systolic", "Top (systolic)"), ("diastolic", "Bottom (diastolic)"))
        ]
    )
    x = _axis_x(start, end)
    lo = min(60, int(long.mmHg.min()) - 5)
    hi = max(150, int(long.mmHg.max()) + 5)
    scale = alt.Scale(domain=[lo, hi], nice=False, zero=False)
    axis = alt.Axis(tickCount=5, domain=False, ticks=False)
    y = alt.Y("mmHg:Q", title=None, scale=scale, axis=axis)
    color = alt.Color(
        "series:N",
        scale=alt.Scale(domain=["Top (systolic)", "Bottom (diastolic)"], range=[GREEN, SLATE]),
        legend=None,
    )
    tip = [
        alt.Tooltip("date:T", title="When", format="%a %b %-d, %-I:%M %p"),
        alt.Tooltip("reading:N", title="Reading (mmHg)"),
        alt.Tooltip("label:N", title="Range"),
    ]
    refs = pd.DataFrame({"mmHg": [130, 80], "label": ["130", "80"]})
    chart = (
        alt.Chart(refs)
        .mark_rule(color=LINE, strokeDash=[4, 4])
        .encode(y=alt.Y("mmHg:Q", scale=scale, axis=axis, title=None))
        + alt.Chart(long)
        .mark_line(strokeWidth=2, strokeCap="round", strokeJoin="round")
        .encode(x=x, y=y, color=color, detail="series:N")
        + alt.Chart(long)
        .mark_circle(size=56, opacity=1, stroke="white", strokeWidth=2)
        .encode(x=x, y=y, color=color)
        + alt.Chart(long).mark_circle(size=420, opacity=0).encode(x=x, y=y, tooltip=tip)
    )
    st.markdown(
        '<div class="legend"><i style="background:#1B8A5F"></i>Top number (systolic)'
        '<i style="background:#5A6B63"></i>Bottom number (diastolic)'
        '<i class="dash"></i>130/80, where stage 1 starts</div>',
        unsafe_allow_html=True,
    )
    st.altair_chart(_style(chart), theme=None, width="stretch")


def glucose_chart(rows: list[dict[str, Any]], start: date, end: date) -> None:
    mmol = glucose_unit() == "mmol/L"
    conv = (lambda v: round(v / MG_DL_PER_MMOL, 1)) if mmol else (lambda v: round(v))
    df = pd.DataFrame(
        [
            {
                "date": _at(r),
                "value": conv(r["mg_dl"]),
                "label": r["level"]["label"],
                "timing": TIMING.get(r.get("timing", "other"), ""),
                "kind": "In range" if r["level"]["tone"] == "ok" else "Outside",
            }
            for r in rows
        ]
    )
    # Colors are timing-aware (inquiry.vitals): up to 130 before meals, under 180 after.
    band = pd.DataFrame({"lo": [conv(70)], "hi": [conv(130)]})
    limit = pd.DataFrame({"v": [conv(180)]})
    x = _axis_x(start, end)
    top = max(float(df.value.max()), conv(200)) * 1.08
    scale = alt.Scale(domain=[0, top], nice=False)
    axis = alt.Axis(tickCount=5, domain=False, ticks=False)
    y = alt.Y("value:Q", title=None, scale=scale, axis=axis)
    tip = [
        alt.Tooltip("date:T", title="When", format="%a %b %-d, %-I:%M %p"),
        alt.Tooltip("value:Q", title=f"Blood sugar ({glucose_unit()})"),
        alt.Tooltip("timing:N", title="When"),
        alt.Tooltip("label:N", title="Range"),
    ]
    chart = (
        alt.Chart(band)
        .mark_rect(color="#E3F1E9", opacity=0.8)
        .encode(y=alt.Y("lo:Q", scale=scale, axis=axis, title=None), y2="hi:Q")
        + alt.Chart(limit)
        .mark_rule(color=SLATE, strokeDash=[4, 4], strokeWidth=1)
        .encode(y=alt.Y("v:Q", scale=scale, axis=axis, title=None))
        + alt.Chart(df).mark_line(color=LINE, strokeWidth=1.5).encode(x=x, y=y)
        + alt.Chart(df)
        .mark_circle(size=70, opacity=1, stroke="white", strokeWidth=2)
        .encode(
            x=x,
            y=y,
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["In range", "Outside"], range=[GREEN, AMBER_MARK]),
                legend=None,
            ),
        )
        + alt.Chart(df).mark_circle(size=420, opacity=0).encode(x=x, y=y, tooltip=tip)
    )
    lo, hi, after = show_glucose(70), show_glucose(130), show_glucose(180)
    u = glucose_unit()
    st.markdown(
        f'<div class="legend"><i style="background:#E3F1E9;border:1px solid #D3E3DA"></i>{lo}–{hi}'
        f' before meals<i class="dash slate"></i>{after} after meals'
        '<i style="background:#1B8A5F"></i>In the usual range for its timing'
        f'<i style="background:#D9892B"></i>Outside it ({u})</div>',
        unsafe_allow_html=True,
    )
    st.altair_chart(_style(chart), theme=None, width="stretch")


def symptom_chart(rows: list[dict[str, Any]], start: date, end: date) -> None:
    df = _frame(
        rows,
        severity=lambda r: r["severity"],
        symptom=lambda r: r["symptom"],
        note=lambda r: r.get("note") or "",
    )
    x = _axis_x(start, end)
    scale = alt.Scale(domain=[0, 10], nice=False)
    y = alt.Y(
        "severity:Q",
        title=None,
        scale=scale,
        axis=alt.Axis(values=[0, 5, 10], domain=False, ticks=False),
    )
    tip = [
        alt.Tooltip("date:T", title="When", format="%a %b %-d, %-I:%M %p"),
        alt.Tooltip("symptom:N", title="Symptom"),
        alt.Tooltip("severity:Q", title="Severity (0–10)"),
        alt.Tooltip("note:N", title="Note"),
    ]
    chart = (
        alt.Chart(df).mark_line(color=LINE, strokeWidth=1.5).encode(x=x, y=y)
        + alt.Chart(df)
        .mark_circle(size=70, color=GREEN, opacity=1, stroke="white", strokeWidth=2)
        .encode(x=x, y=y)
        + alt.Chart(df).mark_circle(size=420, opacity=0).encode(x=x, y=y, tooltip=tip)
    )
    st.altair_chart(_style(chart), theme=None, width="stretch")


def chart_card(key: str, title: str, rows: list[dict[str, Any]], draw: Any, empty: str) -> None:
    end = date.today()
    start = end - timedelta(days=DAYS - 1)
    with st.container(key=f"wcard-{key}"):
        st.markdown(
            f'<div class="rec-title">{title}<span class="plain">last {DAYS} days</span></div>',
            unsafe_allow_html=True,
        )
        if rows:
            draw(rows, start, end)
        else:
            st.markdown(f'<div class="rec-none">{empty}</div>', unsafe_allow_html=True)


def table(rows: list[dict[str, Any]], kind: str) -> None:
    if not rows:
        return
    with st.expander("Show every reading as a table"):
        if kind == "bp":
            data = [
                {
                    "Date": r["date"],
                    "Time": r.get("time", ""),
                    "Systolic": r["systolic"],
                    "Diastolic": r["diastolic"],
                    "Pulse": r.get("pulse"),
                    "Range": r["level"]["label"],
                    "Note": r.get("note", ""),
                }
                for r in reversed(rows)
            ]
        elif kind == "glucose":
            data = [
                {
                    "Date": r["date"],
                    "Time": r.get("time", ""),
                    f"Blood sugar ({glucose_unit()})": show_glucose(r["mg_dl"]),
                    "When": TIMING.get(r.get("timing", "other"), ""),
                    "Range": r["level"]["label"],
                    "Note": r.get("note", ""),
                }
                for r in reversed(rows)
            ]
        else:
            data = [
                {
                    "Date": r["date"],
                    "Time": r.get("time", ""),
                    "Symptom": r["symptom"],
                    "Severity (0–10)": r["severity"],
                    "Note": r.get("note", ""),
                }
                for r in reversed(rows)
            ]
        st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")


# --- page -----------------------------------------------------------------------------


def render(has_conversation: bool) -> None:
    flash()
    if st.button(
        "Back to the conversation" if has_conversation else "Start a conversation",
        icon=":material/arrow_back:",
        type="tertiary",
        key="back",
    ):
        show_chat()
        st.rerun()
    st.markdown(
        '<div class="rec-head"><div class="eyebrow">Your trackers</div>'
        "<h2>Blood pressure, blood sugar, and symptoms</h2>"
        "<p>Log readings you take at home. The app shows which range each one is in, and "
        "your AI care team can look at them when you ask, or when they help answer a "
        "question.</p></div>",
        unsafe_allow_html=True,
    )
    readings = fetch(366)
    alert(readings)
    tiles(readings)
    since = (date.today() - timedelta(days=DAYS - 1)).isoformat()
    shown = [r for r in readings if r["date"] >= since]
    bp_tab, sugar_tab, sym_tab = st.tabs(["Blood pressure", "Blood sugar", "Symptom diary"])

    with bp_tab:
        rows = [r for r in shown if r["kind"] == "bp"]
        chart_card("bp", "Blood pressure", rows, bp_chart, "Add a reading to see your trend.")
        with st.container(key="wcard-bp-add"):
            st.markdown('<div class="rec-title">Add a reading</div>', unsafe_allow_html=True)
            bp_form()
        with st.container(key="wcard-bp-list"):
            st.markdown('<div class="rec-title">Recent readings</div>', unsafe_allow_html=True)
            readings_list([r for r in readings if r["kind"] == "bp"], "No readings yet.")
        table([r for r in readings if r["kind"] == "bp"], "bp")
        st.markdown(
            '<div class="fine rec-fine">Ranges follow the American Heart Association. Sit '
            "quietly for 5 minutes before measuring, with your arm supported at heart level. "
            "One high reading isn't a diagnosis: your doctor looks at the pattern.</div>",
            unsafe_allow_html=True,
        )

    with sugar_tab:
        st.segmented_control(
            "Units",
            ["mg/dL", "mmol/L"],
            default="mg/dL",
            key="glucose-unit",
            required=True,
            label_visibility="collapsed",
        )
        rows = [r for r in shown if r["kind"] == "glucose"]
        chart_card(
            "glucose", "Blood sugar", rows, glucose_chart, "Add a reading to see your trend."
        )
        with st.container(key="wcard-glucose-add"):
            st.markdown('<div class="rec-title">Add a reading</div>', unsafe_allow_html=True)
            glucose_form()
        with st.container(key="wcard-glucose-list"):
            st.markdown('<div class="rec-title">Recent readings</div>', unsafe_allow_html=True)
            readings_list([r for r in readings if r["kind"] == "glucose"], "No readings yet.")
        table([r for r in readings if r["kind"] == "glucose"], "glucose")
        st.markdown(
            '<div class="fine rec-fine">The colors use common targets for adults with '
            "diabetes: up to 130 mg/dL (7.2 mmol/L) when fasting or before a meal, and under "
            "180 (10 mmol/L) one to two hours after. Below 70 (3.9 mmol/L) is low. Your own "
            "targets may differ, so follow the plan from your care team.</div>",
            unsafe_allow_html=True,
        )

    with sym_tab:
        diary = [r for r in readings if r["kind"] == "symptom"]
        names = sorted({r["symptom"].capitalize() for r in diary})
        pick = (
            st.pills(
                "Symptom",
                ["All", *names],
                default="All",
                key="sym-pick",
                label_visibility="collapsed",
            )
            if names
            else "All"
        )
        rows = [
            r
            for r in shown
            if r["kind"] == "symptom" and pick in ("All", None, r["symptom"].capitalize())
        ]
        chart_card(
            "symptoms", "Severity", rows, symptom_chart, "Add an entry to see how it changes."
        )
        with st.container(key="wcard-sym-add"):
            st.markdown('<div class="rec-title">Add an entry</div>', unsafe_allow_html=True)
            symptom_form(names)
        with st.container(key="wcard-sym-list"):
            st.markdown('<div class="rec-title">Recent entries</div>', unsafe_allow_html=True)
            readings_list(
                [r for r in diary if pick in ("All", None, r["symptom"].capitalize())],
                "Nothing logged yet.",
            )
        table(diary, "symptom")

    with st.expander("Delete tracker data"):
        sure = st.checkbox("Yes, delete every blood pressure, blood sugar, and symptom entry")
        if st.button("Delete all tracker data", icon=":material/delete:", disabled=not sure):
            call("DELETE", "/api/me/trackers", "Tracker data deleted")
