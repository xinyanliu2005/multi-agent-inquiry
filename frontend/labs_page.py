"""Lab results over time (`?view=labs`): the same test across every uploaded report.

The API lines tests up conservatively (same name or printed abbreviation, same unit; no
unit conversion), so a chart never mixes mg/dL with mmol/L. Points carry their report and
page, like the AI Results Guide's citations.
"""

from __future__ import annotations

import html
from datetime import date, timedelta
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from common import api, flash, show_chat, show_view
from weight_page import GREEN, LINE, _noon, _style

AMBER_MARK = "#D9892B"
FLAGS = {"high": "High", "low": "Low", "abnormal": "Abnormal", "normal": "In range", "unknown": ""}


def fetch() -> list[dict[str, Any]]:
    r = api("GET", "/api/me/labs")
    return r.json()["series"] if r.status_code == 200 else []


def flagged(p: dict[str, Any]) -> bool:
    return p["flag"] in ("high", "low", "abnormal")


def nice(iso: str) -> str:
    d = date.fromisoformat(iso)
    return f"{d:%b} {d.day}, {d.year}"


def label(s: dict[str, Any]) -> str:
    return f"{s['name']} ({s['unit']})" if s["unit"] else s["name"]


def overview(series: list[dict[str, Any]]) -> None:
    """Every test as one line: latest value, flag, and the change since the one before."""
    rows = []
    for s in series:
        latest = s["latest"]
        tone = "wait" if flagged(latest) else "ok"
        flag = FLAGS.get(latest["flag"], "")
        chip = f'<i class="pill {tone}">{flag}</i>' if flag else ""
        if s["change"] is None:
            change = f"{len(s['points'])} result" + ("s" if len(s["points"]) != 1 else "")
        else:
            arrow = "↑" if s["change"] > 0 else "↓" if s["change"] < 0 else "→"
            before = [p for p in s["points"] if p["value"] is not None][-2]
            change = f"{arrow} {abs(s['change']):g} since {nice(before['date'])}"
        d = date.fromisoformat(latest["date"])
        rows.append(
            f'<div class="lab-row"><span>{html.escape(s["name"])}</span>'
            f"<b>{html.escape(latest['text'])} <small>{html.escape(s['unit'])}</small></b>"
            f"{chip}<small>{html.escape(change)} · {d:%b} {d.day}, {d.year}</small></div>"
        )
    st.markdown(f'<div class="lab-list">{"".join(rows)}</div>', unsafe_allow_html=True)


def chart(s: dict[str, Any]) -> None:
    points = [p for p in s["points"] if p["value"] is not None]
    df = pd.DataFrame(
        [
            {
                "date": _noon(p["date"]),
                "value": p["value"],
                "shown": f"{p['text']} {s['unit']}".strip(),
                "flag": FLAGS.get(p["flag"], "") or "Not marked",
                "kind": "Outside" if flagged(p) else "In range",
                "report": f"{p['filename']} (p. {p['page']})",
            }
            for p in points
        ]
    )
    first, last = date.fromisoformat(points[0]["date"]), date.fromisoformat(points[-1]["date"])
    pad = max(14, (last - first).days // 10)
    start, end = first - timedelta(days=pad), last + timedelta(days=pad)
    values = [p["value"] for p in points] + [v for v in (s["low"], s["high"]) if v is not None]
    lo, hi = min(values), max(values)
    margin = (hi - lo) * 0.15 or abs(hi) * 0.1 or 1
    scale = alt.Scale(
        domain=[max(0, lo - margin) if lo >= 0 else lo - margin, hi + margin * 1.8],
        nice=False,
        zero=False,
    )
    axis = alt.Axis(tickCount=5, domain=False, ticks=False)
    y = alt.Y("value:Q", title=None, scale=scale, axis=axis)
    x = alt.X(
        "date:T",
        title=None,
        scale=alt.Scale(domain=[_noon(start.isoformat()), _noon(end.isoformat())]),
        axis=alt.Axis(format="%b %Y", tickCount=5, grid=False, domainColor=LINE, tickColor=LINE),
    )
    layers = []
    if s["low"] is not None or s["high"] is not None:
        band = pd.DataFrame(
            {
                "lo": [s["low"] if s["low"] is not None else scale.domain[0]],
                "hi": [s["high"] if s["high"] is not None else scale.domain[1]],
            }
        )
        layers.append(
            alt.Chart(band)
            .mark_rect(color="#E3F1E9", opacity=0.8)
            .encode(y=alt.Y("lo:Q", scale=scale, axis=axis, title=None), y2="hi:Q")
        )
    tip = [
        alt.Tooltip("date:T", title="Date", format="%b %-d, %Y"),
        alt.Tooltip("shown:N", title="Result"),
        alt.Tooltip("flag:N", title="Flag"),
        alt.Tooltip("report:N", title="Report"),
    ]
    color = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=["In range", "Outside"], range=[GREEN, AMBER_MARK]),
        legend=None,
    )
    layers += [
        alt.Chart(df).mark_line(color=LINE, strokeWidth=2).encode(x=x, y=y),
        alt.Chart(df)
        .mark_circle(size=90, opacity=1, stroke="white", strokeWidth=2)
        .encode(x=x, y=y, color=color),
        alt.Chart(df)
        .mark_text(dy=-14, fontSize=11, color="#13221C")
        .encode(x=x, y=y, text="shown:N"),
        alt.Chart(df).mark_circle(size=500, opacity=0).encode(x=x, y=y, tooltip=tip),
    ]
    rng = s["latest"]["reference_range"]
    band_key = (
        '<i style="background:#E3F1E9;border:1px solid #D3E3DA"></i>'
        f"Reference range {html.escape(rng)} (newest report)"
        if rng
        else ""
    )
    st.markdown(
        f'<div class="legend">{band_key}<i style="background:#1B8A5F"></i>In range'
        '<i style="background:#D9892B"></i>Outside the range</div>',
        unsafe_allow_html=True,
    )
    st.altair_chart(_style(alt.layer(*layers)), theme=None, width="stretch")


def render(has_conversation: bool, documents: list[dict[str, Any]]) -> None:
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
        '<div class="rec-head"><div class="eyebrow">Your lab results</div>'
        "<h2>Lab results over time</h2>"
        "<p>Every result from the lab reports you've attached, test by test, so you can see "
        "how a value has changed. Ask the AI Results Guide about any of them.</p></div>",
        unsafe_allow_html=True,
    )
    series = fetch()
    ready = [d for d in documents if d["status"] == "ready"]
    if not series:
        with st.container(key="wcard-labs-empty"):
            st.markdown(
                '<div class="rec-title">No lab results yet</div><div class="rec-none">Attach a '
                "lab report (PDF) with the <b>+</b> button in a conversation. Once it's read, "
                "its results appear here, and a second report of the same tests draws a trend."
                "</div>",
                unsafe_allow_html=True,
            )
            if st.button(
                "Start a conversation", type="primary", icon=":material/add:", key="labs-start"
            ):
                show_chat()
                st.rerun()
        return

    trends = [s for s in series if s["numeric"] >= 2]
    st.markdown(
        f'<div class="rec-meta">{len(series)} tests from {len(ready)} report'
        f"{'s' if len(ready) != 1 else ''}; {len(trends)} with more than one result.</div>",
        unsafe_allow_html=True,
    )
    charted = [s for s in series if s["numeric"] >= 1]
    with st.container(key="wcard-lab-chart"):
        if charted:
            keys = [s["key"] for s in charted]
            pick = st.selectbox(
                "Test",
                keys,
                format_func=lambda k: label(next(s for s in charted if s["key"] == k)),
                key="lab-pick",
            )
            s = next(x for x in charted if x["key"] == pick)
            chart(s)
            rows = [
                {
                    "Date": p["date"],
                    "Result": f"{p['text']} {s['unit']}".strip(),
                    "Reference range": p["reference_range"],
                    "Flag": FLAGS.get(p["flag"], ""),
                    "Report": p["filename"],
                    "Page": p["page"],
                }
                for p in reversed(s["points"])
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            if st.button(
                f"Ask the AI Results Guide about {s['name']}",
                icon=":material/forum:",
                key="lab-ask",
                type="tertiary",
            ):
                st.session_state.session_id = None
                st.query_params.clear()
                st.session_state.pending_prompt = (
                    f"How has my {s['name']} changed across my reports?",
                    "report",
                )
                st.rerun()
        else:
            st.markdown(
                '<div class="rec-none">None of your results are numbers that can be charted.</div>',
                unsafe_allow_html=True,
            )
    with st.container(key="wcard-lab-all"):
        st.markdown('<div class="rec-title">All tests</div>', unsafe_allow_html=True)
        overview(series)
    st.markdown(
        '<div class="fine rec-fine">Tests are matched by name and unit only, and values aren\'t '
        "converted between units. Different labs can use different methods and reference "
        "ranges, so small changes, or changes between labs, may not mean much. Your doctor "
        "can tell you which changes matter.</div>",
        unsafe_allow_html=True,
    )
    if st.button("Manage reports", icon=":material/description:", type="tertiary", key="labs-data"):
        show_view("data")
        st.rerun()
