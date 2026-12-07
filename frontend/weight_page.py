"""Weight plan page (`?view=weight`): plan setup, the daily log, stat tiles, trends, and the
"Plan tomorrow" hand-off to the AI Nutrition Coach.

All calorie arithmetic happens in the API (inquiry.nutrition.energy); this page converts
units and draws. Chart colors were checked with the dataviz palette validator: green
#1B8A5F (deficit) and amber #D9892B (surplus) pass CVD separation on white; the amber's
low contrast is covered by bar direction (below / above zero) and the table view.
"""

from __future__ import annotations

import html
from datetime import date, datetime, timedelta
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from common import api, error_detail, flash, show_chat

KG_PER_LB = 0.45359237
MEALS = {"breakfast": "Breakfast", "lunch": "Lunch", "dinner": "Dinner", "snack": "Snacks"}
SEX = {"female": "Female", "male": "Male", "unspecified": "Prefer not to say"}
PACE = {
    "imperial": {
        0.0: "Keep my current weight",
        0.227: "0.5 lb a week (gentle)",
        0.454: "1 lb a week (steady)",
        0.68: "1.5 lb a week",
        0.907: "2 lb a week (the most we allow)",
    },
    "metric": {
        0.0: "Keep my current weight",
        0.25: "0.25 kg a week (gentle)",
        0.5: "0.5 kg a week (steady)",
        0.75: "0.75 kg a week",
        1.0: "1 kg a week (the most we allow)",
    },
}
GREEN, AMBER = "#1B8A5F", "#D9892B"  # validated pair (deficit / surplus)
SLATE, LINE, LINE_SOFT = "#5A6B63", "#D3E3DA", "#E4EEE8"
ESTIMATE_TIMEOUT_S = 120  # the API may try several models


# --- units and formatting -------------------------------------------------------------


def unit(units: str) -> str:
    return "lb" if units == "imperial" else "kg"


def to_units(kg: float, units: str) -> float:
    return kg / KG_PER_LB if units == "imperial" else kg


def from_units(value: float, units: str) -> float:
    return value * KG_PER_LB if units == "imperial" else value


def kcal(n: int | None) -> str:
    return "—" if n is None else f"{n:,}".replace("-", "−")


def signed(n: int) -> str:
    return f"+{n:,}" if n > 0 else f"{n:,}".replace("-", "−")


def day_label(d: date) -> str:
    return f"{d:%A}, {d:%B} {d.day}"


# --- data ------------------------------------------------------------------------------


def fetch(day: date | None = None) -> dict[str, Any]:
    day = day or date.today()
    return api("GET", "/api/me/weight", params={"day": day.isoformat()}).json()


def summary(data: dict[str, Any]) -> str:
    """One line for the sidebar."""
    plan, latest = data.get("plan"), data.get("latest_weight")
    if not plan:
        return "Track your weight and meals, and get ideas for what to eat."
    if not latest:
        return "Log your weight to get started."
    units = plan["units"]
    text = f"{to_units(latest['kg'], units):.1f} {unit(units)}"
    change = data.get("change_7d_kg")
    if change:
        arrow = "↓" if change < 0 else "↑"
        text += f" · {arrow} {abs(to_units(change, units)):.1f} {unit(units)} this week"
    return text


# --- pieces ----------------------------------------------------------------------------


def call(method: str, path: str, done: str, **kw: Any) -> None:
    r = api(method, path, **kw)
    if r.status_code >= 400:
        st.error(error_detail(r, "Couldn't save that. Please check the values and try again."))
        return
    st.session_state.flash = done
    st.session_state.pop("editing", None)
    st.rerun()


def tiles(data: dict[str, Any], units: str) -> None:
    day, plan = data["day"], data["plan"]
    u = unit(units)
    latest = data.get("latest_weight")
    weight_kg = day["weight_kg"] or (latest["kg"] if latest else None)
    weight = f"{to_units(weight_kg, units):.1f}<small>{u}</small>" if weight_kg else "—"
    change = data.get("change_7d_kg")
    if change:
        good = change < 0 and plan["goal_kg"] < (weight_kg or 0)
        arrow = "↓" if change < 0 else "↑"
        weight_sub = (
            f'<span class="{"good" if good else ""}">{arrow} '
            f"{abs(to_units(change, units)):.1f} {u}</span> vs 7 days ago"
        )
    elif not day["weight_kg"] and latest:
        weight_sub = f"Last logged {datetime.fromisoformat(latest['date']):%b} " + str(
            datetime.fromisoformat(latest["date"]).day
        )
    else:
        weight_sub = "Log a weight to see your trend" if not weight_kg else "Logged this day"

    eaten, target = day["eaten"], day["target"]
    has_food = bool(day["food"])
    meter = ""
    if target and has_food:
        share = min(eaten / target, 1.0)
        over = eaten > target
        meter = (
            f'<div class="meter{" over" if over else ""}" role="img" aria-label="{eaten} of '
            f'{target} kcal"><i style="width:{share * 100:.0f}%"></i></div>'
        )
        eaten_sub = (
            f'<span class="warn">↑ {eaten - target:,} over</span> a {target:,} kcal target'
            if over
            else f"of a {target:,} kcal target"
        )
    else:
        eaten_sub = f"Target {target:,} kcal" if target else "Log your weight to get a target"

    burnt = day["burnt"]
    burnt_sub = (
        f"{day['maintenance']:,} baseline + {day['exercised']:,} exercise"
        if burnt is not None
        else "Needs a weight to calculate"
    )
    balance = day["balance"]
    if balance is None:
        balance_value, balance_sub = "—", "Log food to see your balance"
    else:
        pounds = abs(balance) / 7700 / (KG_PER_LB if units == "imperial" else 1)
        kind = "Deficit" if balance < 0 else "Surplus" if balance > 0 else "Even"
        balance_value = f"{signed(balance)}<small>kcal</small>"
        so_far = (
            " so far" if data["day"]["date"] == date.today().isoformat() and kind != "Even" else ""
        )
        balance_sub = f"{kind}{so_far} · about {pounds:.2f} {u}"

    def tile(label: str, value: str, sub: str, extra: str = "") -> str:
        return (
            f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>{extra}<div class="kpi-sub">{sub}</div></div>'
        )

    st.markdown(
        '<div class="kpis">'
        + tile("Weight", weight, weight_sub)
        + tile("Eaten", f"{kcal(eaten if has_food else None)}<small>kcal</small>", eaten_sub, meter)
        + tile("Burnt", f"{kcal(burnt)}<small>kcal</small>", burnt_sub)
        + tile("Balance", balance_value, balance_sub)
        + "</div>",
        unsafe_allow_html=True,
    )


def entry_row(e: dict[str, Any]) -> None:
    eid = e["id"]
    with st.container(key=f"entry-{eid}"):
        if st.session_state.get("editing") == eid:
            with st.form(key=f"edit-{eid}", border=False):
                value = st.number_input(
                    "Calories", 0, 5000, int(e.get("kcal") or 0), step=10, key=f"kc-{eid}"
                )
                save, cancel, _ = st.columns([1, 1, 2], gap="small")
                if save.form_submit_button("Save", type="primary", width="stretch"):
                    call(
                        "PATCH",
                        f"/api/me/weight/entries/{eid}",
                        "Calories updated",
                        json={"kcal": int(value)},
                    )
                if cancel.form_submit_button("Cancel", width="stretch"):
                    st.session_state.pop("editing", None)
                    st.rerun()
            return
        if e["kind"] == "food" and e.get("items"):
            parts = [f"{i['name']} ({i['portion']}) {i['kcal']}" for i in e["items"]]
            detail = "AI estimate: " + " · ".join(parts)
            if e.get("confidence") == "low":
                detail += " · rough guess"
        elif e["kind"] == "exercise" and e.get("activity"):
            detail = f"{e['activity']} · {e['minutes']} min · at your weight"
        else:
            detail = "Entered by you" if e.get("source") == "entered" else ""
        text, amount, edit, drop = st.columns(
            [7, 2, 1, 1], vertical_alignment="center", gap="small"
        )
        text.markdown(
            f'<div class="entry">{html.escape(e["text"])}'
            f"<small>{html.escape(detail)}</small></div>",
            unsafe_allow_html=True,
        )
        amount.markdown(f'<div class="amount">{kcal(e.get("kcal"))}</div>', unsafe_allow_html=True)
        if edit.button(
            ":material/edit:", key=f"edit-btn-{eid}", type="tertiary", help="Edit calories"
        ):
            st.session_state.editing = eid
            st.rerun()
        if drop.button(":material/close:", key=f"forget-log-{eid}", type="tertiary", help="Remove"):
            call("DELETE", f"/api/me/weight/entries/{eid}", "Removed")


def default_meal() -> str:
    hour = datetime.now().hour
    return (
        "breakfast" if hour < 11 else "lunch" if hour < 15 else "dinner" if hour < 21 else "snack"
    )


def food_card(data: dict[str, Any], day: date) -> None:
    food = data["day"]["food"]
    with st.container(key="wcard-food"):
        st.markdown(
            f'<div class="rec-title">Food<span>{kcal(data["day"]["eaten"])} kcal</span></div>'
            if food
            else '<div class="rec-title">Food</div><div class="rec-none">Nothing logged for '
            "this day yet. Describe what you ate; the AI estimates the calories and you can "
            "change them.</div>",
            unsafe_allow_html=True,
        )
        for meal, label in MEALS.items():
            items = [e for e in food if e.get("meal") == meal]
            if items:
                total = sum(int(e.get("kcal") or 0) for e in items)
                st.markdown(
                    f'<div class="meal">{label}<span>{total:,} kcal</span></div>',
                    unsafe_allow_html=True,
                )
                for e in items:
                    entry_row(e)
        with st.form(key="add-food", clear_on_submit=True, border=False):
            meal_col, text_col = st.columns([1.2, 3], gap="small")
            meal = meal_col.selectbox(
                "Meal",
                list(MEALS),
                index=list(MEALS).index(default_meal()),
                format_func=lambda k: MEALS[k],
            )
            text = text_col.text_input(
                "What did you eat?", placeholder="e.g. 2 eggs and toast with butter", max_chars=300
            )
            kcal_col, button_col, _ = st.columns(
                [1.2, 1, 2], gap="small", vertical_alignment="bottom"
            )
            typed = kcal_col.number_input(
                "Calories (optional)", 0, 5000, value=None, step=10, placeholder="AI estimates"
            )
            if (
                button_col.form_submit_button("Add", type="primary", width="stretch")
                and text.strip()
            ):
                body: dict[str, Any] = {"meal": meal, "text": text}
                if typed is not None:
                    body["kcal"] = int(typed)
                with st.spinner("Estimating calories…"):
                    r = api(
                        "POST",
                        f"/api/me/weight/days/{day.isoformat()}/food",
                        json=body,
                        timeout=ESTIMATE_TIMEOUT_S,
                    )
                if r.status_code >= 400:
                    st.error(error_detail(r, "Couldn't add that. Please try again."))
                else:
                    st.session_state.flash = (
                        f"Added to {MEALS[meal].lower()} · {r.json()['kcal']:,} kcal"
                    )
                    st.rerun()


def weight_card(data: dict[str, Any], day: date, units: str) -> None:
    logged = data["day"]["weight_kg"]
    latest = data.get("latest_weight")
    prefill = logged or (latest["kg"] if latest else None)
    with st.container(key="wcard-weight"):
        st.markdown('<div class="rec-title">Weight</div>', unsafe_allow_html=True)
        with st.form(key="weight-form", border=False):
            box, go = st.columns([3, 1.4], gap="small", vertical_alignment="bottom")
            value = box.number_input(
                f"Weight ({unit(units)})",
                min_value=50.0 if units == "imperial" else 25.0,
                max_value=770.0 if units == "imperial" else 350.0,
                value=round(to_units(prefill, units), 1) if prefill else None,
                step=0.1,
                format="%.1f",
                placeholder="e.g. 165.0" if units == "imperial" else "e.g. 75.0",
            )
            if go.form_submit_button("Save", type="primary", width="stretch") and value:
                call(
                    "PUT",
                    f"/api/me/weight/days/{day.isoformat()}/weight",
                    "Weight saved",
                    json={"weight_kg": round(from_units(value, units), 2)},
                )
        note = "Logged for this day." if logged else "Not logged for this day yet."
        st.markdown(f'<div class="rec-none">{note}</div>', unsafe_allow_html=True)


def exercise_card(data: dict[str, Any], day: date) -> None:
    exercise = data["day"]["exercise"]
    with st.container(key="wcard-exercise"):
        title = f"<span>{kcal(data['day']['exercised'])} kcal</span>" if exercise else ""
        st.markdown(f'<div class="rec-title">Exercise{title}</div>', unsafe_allow_html=True)
        if not exercise:
            st.markdown(
                '<div class="rec-none">Optional. Workouts are added on top of your baseline.</div>',
                unsafe_allow_html=True,
            )
        for e in exercise:
            entry_row(e)
        with st.form(key="add-exercise", clear_on_submit=True, border=False):
            text = st.text_input("Activity", placeholder="e.g. 30 min brisk walk", max_chars=300)
            kcal_col, go = st.columns([2, 1.2], gap="small", vertical_alignment="bottom")
            typed = kcal_col.number_input(
                "Calories (optional)", 0, 3000, value=None, step=10, placeholder="AI estimates"
            )
            if go.form_submit_button("Add", width="stretch") and text.strip():
                body: dict[str, Any] = {"text": text}
                if typed is not None:
                    body["kcal"] = int(typed)
                with st.spinner("Estimating…"):
                    r = api(
                        "POST",
                        f"/api/me/weight/days/{day.isoformat()}/exercise",
                        json=body,
                        timeout=ESTIMATE_TIMEOUT_S,
                    )
                if r.status_code >= 400:
                    st.error(error_detail(r, "Couldn't add that. Please try again."))
                else:
                    st.session_state.flash = f"Exercise added · {r.json()['kcal']:,} kcal"
                    st.rerun()


def plan_tomorrow(data: dict[str, Any], day: date) -> None:
    today = date.today()
    which = f"today ({day_label(day)})" if day == today else day_label(day)
    target = data["day"]["target"]
    with st.container(key="cta"):
        text, button = st.columns([3, 1.3], gap="medium", vertical_alignment="center")
        text.markdown(
            '<div class="cta-t">What should I eat tomorrow?</div><div class="cta-s">Your AI '
            f"Nutrition Coach reviews {html.escape(which)} and suggests meals"
            + (f" that add up to about {target:,} kcal." if target else ".")
            + " It checks your health record for allergies first.</div>",
            unsafe_allow_html=True,
        )
        if button.button(
            "Plan tomorrow", type="primary", icon=":material/restaurant:", width="stretch"
        ):
            st.session_state.session_id = None  # a fresh conversation with the coach
            st.query_params.clear()
            st.session_state.pending_prompt = (
                f"Please review my food and exercise for {which} and suggest what I should "
                "eat tomorrow.",
                "nutrition",
            )
            st.rerun()


def _dt(d: date) -> alt.DateTime:
    return alt.DateTime(year=d.year, month=d.month, date=d.day)


def _noon(iso_day: str) -> str:
    # Date-only strings are read as UTC midnight and would show a day early in US time
    # zones; local noon stays on the right day everywhere.
    return f"{iso_day}T12:00:00"


def _axis_x(start: date, end: date) -> alt.X:
    return alt.X(
        "date:T",
        title=None,
        scale=alt.Scale(domain=[_dt(start), _dt(end + timedelta(days=1))]),
        axis=alt.Axis(format="%b %-d", tickCount=5, grid=False, domainColor=LINE, tickColor=LINE),
    )


def _style(chart: Any) -> Any:
    return (
        chart.properties(height=210)
        .configure(font="IBM Plex Sans", background="transparent")
        .configure_view(stroke=None)
        .configure_axis(labelColor=SLATE, labelFontSize=11, gridColor=LINE_SOFT)
    )


def trends(data: dict[str, Any], units: str) -> None:
    trend = data["trend"]
    start, end = date.fromisoformat(trend[0]["date"]), date.fromisoformat(trend[-1]["date"])
    u = unit(units)
    weights = pd.DataFrame(
        [
            {"date": _noon(t["date"]), "weight": round(to_units(t["weight_kg"], units), 1)}
            for t in trend
            if t["weight_kg"] is not None
        ]
    )
    days = pd.DataFrame(
        [
            {
                "date": _noon(t["date"]),
                "balance": t["balance"],
                "eaten": t["eaten"],
                "burnt": t["burnt"],
                "kind": "Deficit" if t["balance"] < 0 else "Surplus",
            }
            for t in trend
            if t["balance"] is not None
        ]
    )
    left, right = st.columns(2, gap="medium")
    with left, st.container(key="wcard-trend"):
        st.markdown(
            f'<div class="rec-title">Weight<span class="plain">last 30 days, {u}</span></div>',
            unsafe_allow_html=True,
        )
        if weights.empty:
            st.markdown(
                '<div class="rec-none">Log your weight to see the trend.</div>',
                unsafe_allow_html=True,
            )
        else:
            goal = round(to_units(data["plan"]["goal_kg"], units), 1)
            pad = 2.0 if units == "imperial" else 1.0
            # Every layer shares one scale, so the goal line can't pull the axis to zero.
            scale = alt.Scale(
                domain=[min(weights.weight.min(), goal) - pad, weights.weight.max() + pad],
                nice=False,
                zero=False,
            )
            axis = alt.Axis(tickCount=4, domain=False, ticks=False, format=".0f")
            y = alt.Y("weight:Q", title=None, scale=scale, axis=axis)
            y_goal = alt.Y("goal:Q", title=None, scale=scale, axis=axis)
            x = _axis_x(start, end)
            tip = [
                alt.Tooltip("date:T", title="Date", format="%a %b %-d"),
                alt.Tooltip("weight:Q", title=f"Weight ({u})", format=".1f"),
            ]
            base = alt.Chart(weights)
            goal_df = pd.DataFrame(
                {
                    "goal": [goal],
                    "date": [f"{start.isoformat()}T00:00:00"],
                    "label": [f"Goal {goal:g} {u}"],
                }
            )
            chart = (
                alt.Chart(goal_df).mark_rule(color=SLATE, strokeWidth=1).encode(y=y_goal)
                + alt.Chart(goal_df)
                .mark_text(align="left", baseline="bottom", dx=2, dy=-3, color=SLATE, fontSize=11)
                .encode(x=x, y=y_goal, text="label:N")
                + base.mark_line(
                    color=GREEN, strokeWidth=2, strokeCap="round", strokeJoin="round"
                ).encode(x=x, y=y)
                + base.mark_circle(
                    size=64, color=GREEN, opacity=1, stroke="white", strokeWidth=2
                ).encode(x=x, y=y)
                + base.mark_circle(size=500, opacity=0).encode(x=x, y=y, tooltip=tip)  # hit area
            )
            st.altair_chart(_style(chart), theme=None, width="stretch")
    with right, st.container(key="wcard-balance"):
        st.markdown(
            '<div class="rec-title">Daily balance<span class="plain">kcal</span></div>'
            '<div class="legend"><i style="background:#1B8A5F"></i>Deficit (ate less than you '
            'burnt)<i style="background:#D9892B"></i>Surplus</div>',
            unsafe_allow_html=True,
        )
        if days.empty:
            st.markdown(
                '<div class="rec-none">Log food to see each day\'s balance.</div>',
                unsafe_allow_html=True,
            )
        else:
            x = _axis_x(start, end)
            tip = [
                alt.Tooltip("date:T", title="Date", format="%a %b %-d"),
                alt.Tooltip("eaten:Q", title="Eaten (kcal)", format=","),
                alt.Tooltip("burnt:Q", title="Burnt (kcal)", format=","),
                alt.Tooltip("balance:Q", title="Balance (kcal)", format="+,"),
            ]
            axis = alt.Axis(tickCount=4, domain=False, ticks=False, format=",.0f")
            chart = alt.Chart(pd.DataFrame({"zero": [0]})).mark_rule(
                color=LINE, strokeWidth=1
            ).encode(y=alt.Y("zero:Q", title=None, axis=axis)) + alt.Chart(days).mark_bar(
                size=8, cornerRadiusEnd=4
            ).encode(
                x=x,
                y=alt.Y("balance:Q", title=None, axis=axis),
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(domain=["Deficit", "Surplus"], range=[GREEN, AMBER]),
                    legend=None,
                ),
                tooltip=tip,
            )
            st.altair_chart(_style(chart), theme=None, width="stretch")
    with st.expander("Show these numbers as a table"):
        rows = [
            {
                "Date": t["date"],
                f"Weight ({u})": round(to_units(t["weight_kg"], units), 1)
                if t["weight_kg"]
                else None,
                "Eaten (kcal)": t["eaten"] if t["balance"] is not None else None,
                "Burnt (kcal)": t["burnt"],
                "Balance (kcal)": t["balance"],
            }
            for t in reversed(trend)
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def plan_form(data: dict[str, Any], record: dict[str, Any]) -> None:
    plan = data.get("plan") or {}
    first = not plan
    choice = st.segmented_control(
        "Units",
        ["imperial", "metric"],
        default=plan.get("units", "imperial"),
        format_func=lambda v: (
            "Pounds, feet and inches" if v == "imperial" else "Kilograms, centimeters"
        ),
        key="units-choice",
        required=True,
    )
    units = choice or "imperial"
    record_sex = next(
        (
            e["text"].lower()
            for s in record.get("sections", [])
            if s["section"] == "sex"
            for e in s["entries"]
        ),
        "",
    )
    sex_default = plan.get("sex") or (
        "female" if "female" in record_sex else "male" if "male" in record_sex else "female"
    )
    with st.form(key="plan-form", border=False):
        if units == "imperial":
            inches = plan.get("height_cm", 0) / 2.54
            c1, c2, c3 = st.columns(3, gap="small")
            feet = c1.number_input(
                "Height (feet)", 3, 8, int(inches // 12) if plan else None, placeholder="e.g. 5"
            )
            extra = c2.number_input(
                "and inches",
                0.0,
                11.9,
                round(inches % 12, 1) if plan else None,
                step=0.5,
                placeholder="e.g. 6",
            )
            height_cm = ((feet or 0) * 12 + (extra or 0)) * 2.54 if feet else None
        else:
            c1, c3 = st.columns([2, 1], gap="small")
            cm = c1.number_input(
                "Height (cm)", 100.0, 250.0, plan.get("height_cm"), step=1.0, placeholder="e.g. 168"
            )
            height_cm = cm
        birth_year = c3.number_input(
            "Birth year", 1900, date.today().year, plan.get("birth_year"), placeholder="e.g. 1982"
        )
        c4, c5 = st.columns(2, gap="small")
        sex = c4.selectbox(
            "Sex (for the calorie formula)",
            list(SEX),
            index=list(SEX).index(sex_default),
            format_func=lambda k: SEX[k],
        )
        labels = data.get("activity_labels") or {}
        activity = c5.selectbox(
            "Daily activity, not counting workouts",
            list(labels),
            index=list(labels).index(plan.get("activity", "light")),
            format_func=lambda k: labels[k],
        )
        u = unit(units)
        c6, c7, c8 = st.columns(3, gap="small")
        current = None
        if first or not data.get("latest_weight"):
            current = c6.number_input(
                f"Current weight ({u})",
                25.0,
                770.0,
                None,
                step=0.1,
                format="%.1f",
                placeholder="e.g. 165.0",
            )
        goal_value = round(to_units(plan["goal_kg"], units), 1) if plan else None
        goal = c7.number_input(
            f"Goal weight ({u})",
            25.0,
            770.0,
            goal_value,
            step=0.1,
            format="%.1f",
            placeholder="e.g. 150.0",
        )
        paces = PACE[units]
        current_pace = plan.get("pace_kg_week", 0.454 if units == "imperial" else 0.5)
        pace = c8.selectbox(
            "Pace",
            list(paces),
            index=min(range(len(paces)), key=lambda i: abs(list(paces)[i] - current_pace)),
            format_func=lambda k: paces[k],
        )
        if data.get("min_goal_kg"):
            st.caption(
                f"Lowest goal for your height: "
                f"{to_units(data['min_goal_kg'], units):.1f} {u} (BMI 18.5)."
            )
        screening = st.checkbox(
            "None of these apply to me: pregnant or breastfeeding, an eating disorder now or in "
            "the past, under 18.",
            value=bool(plan.get("screening_ok")),
        )
        if st.form_submit_button(
            "Save my plan" if first else "Update my plan", type="primary", icon=":material/check:"
        ):
            if not (height_cm and birth_year and goal):
                st.error("Please fill in height, birth year, and goal weight.")
                return
            body = {
                "height_cm": round(height_cm, 1),
                "birth_year": int(birth_year),
                "sex": sex,
                "activity": activity,
                "goal_kg": round(from_units(goal, units), 2),
                "pace_kg_week": pace,
                "units": units,
                "screening_ok": screening,
            }
            r = api("PUT", "/api/me/weight/plan", json=body)
            if r.status_code >= 400:
                st.error(error_detail(r, "Please check the values and try again."))
                return
            if current:
                api(
                    "PUT",
                    f"/api/me/weight/days/{date.today().isoformat()}/weight",
                    json={"weight_kg": round(from_units(current, units), 2)},
                )
            st.session_state.flash = "Plan saved" if first else "Plan updated"
            st.rerun()


# --- page ------------------------------------------------------------------------------


def render(today_data: dict[str, Any], record: dict[str, Any], *, has_conversation: bool) -> None:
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
        '<div class="rec-head"><div class="eyebrow">Your weight plan</div>'
        "<h2>Weight and food</h2>"
        "<p>Log your weight and what you eat each day. The app works out the calories you "
        "burn and your daily balance, and your AI Nutrition Coach can suggest what to eat "
        "tomorrow.</p></div>",
        unsafe_allow_html=True,
    )
    if not today_data.get("plan"):
        with st.container(key="wcard-setup"):
            st.markdown(
                '<div class="rec-title">Set up your plan</div><div class="rec-none">Your '
                "height, age, sex, and daily activity give your baseline calorie burn. Your "
                "goal and pace set a daily target that never goes below a safe minimum.</div>",
                unsafe_allow_html=True,
            )
            plan_form(today_data, record)
        footer()
        return

    today = date.today()
    picked = st.date_input(
        "Day",
        value=today,
        min_value=today - timedelta(days=365),
        max_value=today,
        format="MM/DD/YYYY",
        key="weight-day",
        width=200,
    )
    day = picked if isinstance(picked, date) else today
    data = today_data if day == today else fetch(day)
    units = data["plan"]["units"]

    tiles(data, units)
    left, right = st.columns([3, 2], gap="medium")
    with left:
        food_card(data, day)
    with right:
        weight_card(data, day, units)
        exercise_card(data, day)
    plan_tomorrow(data, day)
    trends(data, units)
    with st.expander("Plan settings"):
        plan_form(data, record)
        st.divider()
        sure = st.checkbox("Yes, delete my weight plan and every logged day")
        if st.button("Delete weight plan and log", icon=":material/delete:", disabled=not sure):
            call("DELETE", "/api/me/weight", "Weight plan deleted")
    footer()


def footer() -> None:
    st.markdown(
        '<div class="fine rec-fine">Calories are estimates. Targets never go below 1,200 '
        "kcal a day (1,500 for men or if sex isn't given) or more than 1,000 below your "
        "baseline, and goals stay at a healthy weight for your height. If you have a medical "
        "condition, take medicines affected by diet, or have had an eating disorder, talk to "
        "your doctor or a registered dietitian before changing how you eat.</div>",
        unsafe_allow_html=True,
    )
