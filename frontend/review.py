"""Rating replies, the summary for your doctor, and the answer-quality page (admins)."""

from __future__ import annotations

import html
import re
from datetime import date
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from common import api, error_detail, flash, short_date

REASONS = {
    "wrong": "Wrong or inaccurate",
    "unsafe": "Seems unsafe",
    "unclear": "Hard to understand",
    "not_relevant": "Didn't answer my question",
    "other": "Something else",
}


# --- rating a reply -------------------------------------------------------------------


def rate_reply(sid: str, m: dict[str, Any]) -> None:
    """Thumbs under a reply; thumbs-down asks (optionally) what was wrong."""
    key = m["key"]
    current = {"up": 1, "down": 0}.get(m.get("rating", ""))
    with st.container(key=f"rate-{key}"):
        picked = st.feedback("thumbs", key=f"fb-{key}", default=current)
        if picked != current:
            if picked is None:
                api("DELETE", f"/api/sessions/{sid}/feedback/{key}")
            else:
                rating = "up" if picked == 1 else "down"
                api("POST", f"/api/sessions/{sid}/feedback", json={"key": key, "rating": rating})
                if rating == "up":
                    st.session_state.flash = "Thanks for letting us know"
                else:
                    st.session_state.why = key
            st.rerun()
        if st.session_state.get("why") == key and m.get("rating") == "down":
            with st.form(key=f"why-{key}", border=False):
                reason = st.pills(
                    "What was wrong? (optional)",
                    list(REASONS),
                    format_func=lambda r: REASONS[r],
                    key=f"why-r-{key}",
                )
                comment = st.text_input(
                    "Anything else?", max_chars=500, placeholder="Optional", key=f"why-c-{key}"
                )
                send, skip, _ = st.columns([1, 1, 3], gap="small")
                sent = send.form_submit_button("Send", type="primary", width="stretch")
                skipped = skip.form_submit_button("Skip", width="stretch")
            if sent:
                body = {"key": key, "rating": "down", "reason": reason or "", "comment": comment}
                api("POST", f"/api/sessions/{sid}/feedback", json=body)
                st.session_state.flash = "Thanks. This helps us improve the care team."
            if sent or skipped:
                st.session_state.pop("why", None)
                st.rerun()


# --- under the latest reply -----------------------------------------------------------


def reply_actions(sid: str) -> bool:
    """'Try again' and 'Summary for your doctor'. Returns True when Try again is clicked."""
    left, right, _ = st.columns([1, 1.7, 3], gap="small", vertical_alignment="center")
    again = left.button(
        "Try again",
        key="regen-btn",
        icon=":material/refresh:",
        type="tertiary",
        help="Answer my last message again",
    )
    if right.button(
        "Summary for your doctor",
        key="visit-btn",
        icon=":material/description:",
        type="tertiary",
        help="A one-page summary of this conversation to bring to your appointment",
    ):
        with st.spinner("Preparing your summary…"):
            r = api("POST", f"/api/sessions/{sid}/visit-summary", timeout=150)
        if r.status_code == 200:
            st.session_state.setdefault("visit", {})[sid] = r.json()
        else:
            st.error(error_detail(r, "Couldn't prepare the summary. Please try again."))
    return again


def visit_summary_card(sid: str) -> None:
    data = st.session_state.get("visit", {}).get(sid)
    if not data:
        return
    with st.container(key="visit-summary"):
        st.markdown(
            '<div class="eyebrow">For your appointment</div>'
            '<div class="consent-q">Summary for your doctor</div>'
            '<div class="fine">Prepared from this conversation, your health record and any '
            "reports you attached. Check it before you share it: it's AI-written and not a "
            "diagnosis.</div>",
            unsafe_allow_html=True,
        )
        components.html(data["html"], height=620, scrolling=True)
        get, close, _ = st.columns([2.2, 1, 2], gap="small")
        get.download_button(
            "Download to print or save as PDF",
            data=data["html"],
            file_name=f"summary-for-your-doctor-{date.today().isoformat()}.html",
            mime="text/html",
            icon=":material/download:",
            type="primary",
            width="stretch",
        )
        if close.button("Close", key="visit-close", width="stretch"):
            st.session_state["visit"].pop(sid, None)
            st.rerun()


# --- answer quality (admins) ----------------------------------------------------------


def plain(text: str, limit: int = 320) -> str:
    """A reply as one plain line for previews: no Markdown markers, cut at a word."""
    flat = " ".join(re.sub(r"[*_`#>]+", "", text).split())
    return flat if len(flat) <= limit else flat[:limit].rsplit(" ", 1)[0] + "…"


def quality_page(role_names: dict[str, str]) -> None:
    flash()
    st.markdown(
        '<div class="rec-head"><div class="eyebrow">For the care team</div>'
        "<h2>Answer quality</h2><p>How patients rated replies, from the thumbs under each "
        "one. Shows replies and patients' optional comments, never their own messages. "
        "Visible to admins only.</p></div>",
        unsafe_allow_html=True,
    )
    days = st.segmented_control(
        "Period",
        [7, 30, 90],
        default=30,
        format_func=lambda d: f"Last {d} days",
        key="quality-days",
        required=True,
    )
    r = api("GET", "/api/admin/quality", params={"days": days or 30})
    if r.status_code != 200:
        st.error(error_detail(r, "Couldn't load ratings."))
        return
    q = r.json()
    rated, helpful = q["rated"], q["helpful"]
    share = f"{helpful / rated:.0%}" if rated else "—"

    def tile(label: str, value: str, sub: str) -> str:
        return (
            f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div><div class="kpi-sub">{sub}</div></div>'
        )

    st.markdown(
        '<div class="kpis quality">'
        + tile("Rated replies", f"{rated:,}", "with a thumbs up or down")
        + tile("Helpful", share, f"{helpful:,} of {rated:,}")
        + tile("Not helpful", f"{rated - helpful:,}", "see the reasons below")
        + "</div>",
        unsafe_allow_html=True,
    )
    if not rated:
        st.markdown(
            '<div class="rec-none">No ratings in this period yet.</div>', unsafe_allow_html=True
        )
        return
    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(key="wcard-roles"):
        st.markdown('<div class="rec-title">Helpful, by AI role</div>', unsafe_allow_html=True)
        rows = []
        for a in q["by_agent"]:
            agent = str(a["agent"])
            name = "AI " + (role_names.get(agent) or agent.title())
            pct = a["helpful"] / a["rated"] if a["rated"] else 0
            rows.append(
                f'<div class="mrow"><span>{html.escape(name)}</span>'
                f'<div class="meter"><i style="width:{pct * 100:.0f}%"></i></div>'
                f"<b>{pct:.0%}</b><small>{a['helpful']} of {a['rated']}</small></div>"
            )
        st.markdown(f'<div class="mlist">{"".join(rows)}</div>', unsafe_allow_html=True)
    with right, st.container(key="wcard-reasons"):
        st.markdown('<div class="rec-title">Why not helpful</div>', unsafe_allow_html=True)
        reasons = q["reasons"] or [{"reason": "", "n": rated - helpful}]
        lines = [
            f'<div class="reason"><span>{html.escape(REASONS.get(x["reason"], "No reason given"))}'
            f"</span><b>{x['n']}</b></div>"
            for x in reasons
        ]
        st.markdown("".join(lines), unsafe_allow_html=True)
    with st.container(key="wcard-recent"):
        st.markdown(
            '<div class="rec-title">Recent replies rated not helpful</div>', unsafe_allow_html=True
        )
        for x in q["recent_not_helpful"]:
            agent = str(x["agent"] or "assistant")
            name = "AI " + (role_names.get(agent) or agent.title())
            why = REASONS.get(x["reason"], "No reason given")
            comment = f"<p class='said'>“{html.escape(x['comment'])}”</p>" if x["comment"] else ""
            when = short_date(x["updated_at"])
            st.markdown(
                f'<div class="episode"><b>{html.escape(name)}</b>'
                f"<small>{when} · {html.escape(why)}</small>{comment}"
                f"<p>{html.escape(plain(x['excerpt']))}</p></div>",
                unsafe_allow_html=True,
            )
