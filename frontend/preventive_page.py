"""Preventive care checklist (`?view=preventive`), from MyHealthfinder (HHS).

MyHealthfinder's terms ask apps to show its logo and a link with the content, and not to
alter it: titles and categories appear as the API returns them, each item links to its
page on health.gov, and nothing on this page is written by a model.
"""

from __future__ import annotations

import html
from datetime import date
from typing import Any

import streamlit as st

from common import api, error_detail, flash, show_chat

SCREENINGS = "Screenings/visits/vaccines"


def fetch() -> dict[str, Any]:
    r = api("GET", "/api/me/preventive", timeout=30)
    return (
        r.json() if r.status_code == 200 else {"profile": None, "done": {}, "recommendations": None}
    )


def attribution(rec: dict[str, Any] | None) -> None:
    logo = (rec or {}).get(
        "logo"
    ) or "https://odphp.health.gov/themes/custom/healthfinder/images/MyHF.svg"
    home = (rec or {}).get("home") or "https://odphp.health.gov/myhealthfinder"
    st.markdown(
        f'<a class="mhf" href="{html.escape(home)}" target="_blank" rel="noopener">'
        f'<img src="{html.escape(logo)}" alt="MyHealthfinder"></a>'
        '<div class="fine">Recommendations from MyHealthfinder, U.S. Department of Health and '
        "Human Services (Office of Disease Prevention and Health Promotion), based on the U.S. "
        "Preventive Services Task Force, CDC (ACIP), and HRSA. They're general: your doctor "
        "may suggest a different schedule for you.</div>",
        unsafe_allow_html=True,
    )


def defaults(record: dict[str, Any], weight: dict[str, Any]) -> dict[str, Any]:
    plan = weight.get("plan") or {}
    sex = plan.get("sex") if plan.get("sex") in ("female", "male") else None
    if sex is None:
        for section in record.get("sections", []):
            if section.get("section") == "sex" and section.get("entries"):
                text = section["entries"][0]["text"].lower()
                sex = (
                    "female"
                    if "female" in text or "woman" in text
                    else "male"
                    if "male" in text
                    else None
                )
    age = date.today().year - plan["birth_year"] if plan.get("birth_year") else None
    return {"age": age, "sex": sex}


def profile_form(current: dict[str, Any] | None, guess: dict[str, Any]) -> None:
    p = current or {}
    with st.form("preventive-profile", border=False):
        a, b = st.columns(2, gap="small")
        age = a.number_input(
            "Age", 1, 120, p.get("age") or guess.get("age"), placeholder="Your age"
        )
        sexes = ["female", "male"]
        start = p.get("sex") or guess.get("sex")
        sex = b.radio(
            "Sex assigned at birth",
            sexes,
            index=sexes.index(start) if start in sexes else None,
            format_func=str.capitalize,
            horizontal=True,
            help="MyHealthfinder bases some screenings (for example cervical or prostate "
            "cancer) on this.",
        )
        pregnant = st.checkbox("I'm pregnant", value=bool(p.get("pregnant")))
        active = st.checkbox("I'm sexually active", value=bool(p.get("sexually_active")))
        tobacco = st.checkbox("I smoke or use tobacco", value=bool(p.get("tobacco_use")))
        st.markdown(
            '<div class="fine">These answers are sent to MyHealthfinder only to get your list, '
            "and saved with your checklist so you don't have to enter them again.</div>",
            unsafe_allow_html=True,
        )
        if st.form_submit_button("Show my checklist", type="primary", icon=":material/checklist:"):
            if not age or not sex:
                st.error("Enter your age and sex.")
                return
            body = {
                "age": int(age),
                "sex": sex,
                "pregnant": pregnant and sex == "female",
                "sexually_active": active,
                "tobacco_use": tobacco,
            }
            r = api("PUT", "/api/me/preventive/profile", json=body, timeout=30)
            if r.status_code >= 400:
                st.error(error_detail(r, "Couldn't save that. Please try again."))
                return
            st.session_state.flash = "Checklist updated"
            st.rerun()


def item_row(item: dict[str, Any], tick: dict[str, Any] | None) -> None:
    iid = item["id"]
    with st.container(key=f"entry-prev-{iid}"):
        box, text = st.columns([1, 14], vertical_alignment="center", gap="small")
        checked = box.checkbox(
            "Done", value=tick is not None, key=f"prev-{iid}", label_visibility="collapsed"
        )
        done = f"<small>Done {html.escape(tick['on'])}</small>" if tick else ""
        text.markdown(
            f'<div class="entry{" done" if tick else ""}"><a href="{html.escape(item["url"])}" '
            f'target="_blank" rel="noopener">{html.escape(item["title"])}</a>{done}</div>',
            unsafe_allow_html=True,
        )
        if checked != (tick is not None):
            r = api("PUT", f"/api/me/preventive/items/{iid}", json={"done": checked})
            if r.status_code < 400:
                st.session_state.flash = "Marked done" if checked else "Unmarked"
            st.rerun()


def render(has_conversation: bool, record: dict[str, Any], weight: dict[str, Any]) -> None:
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
        '<div class="rec-head"><div class="eyebrow">Preventive care</div>'
        "<h2>Screenings, vaccines, and checkups</h2>"
        "<p>What's recommended for someone your age and sex, from the U.S. Department of "
        "Health and Human Services. Tick off what you've done to keep track.</p></div>",
        unsafe_allow_html=True,
    )
    data = fetch()
    rec = data.get("recommendations")
    if not data.get("profile"):
        with st.container(key="wcard-prev-setup"):
            st.markdown(
                '<div class="rec-title">A few questions first</div><div class="rec-none">'
                "Recommendations depend on your age, sex, and a few health habits.</div>",
                unsafe_allow_html=True,
            )
            profile_form(None, defaults(record, weight))
        attribution(None)
        return
    if not rec:
        st.warning(data.get("error") or "Couldn't load your checklist. Please try again later.")
        with st.expander("Change my answers"):
            profile_form(data["profile"], {})
        attribution(None)
        return

    done = data["done"]
    items = rec["items"]
    screenings = [i for i in items if i["category"] == SCREENINGS]
    finished = sum(1 for i in screenings if i["id"] in done)
    st.markdown(
        f'<div class="rec-meta">{html.escape(rec["heading"])} '
        f"{finished} of {len(screenings)} screenings, visits, and vaccines marked done.</div>",
        unsafe_allow_html=True,
    )

    def title(cat: dict[str, Any]) -> None:
        head = (
            f'<div class="rec-none">{html.escape(cat["heading"])}</div>' if cat["heading"] else ""
        )
        st.markdown(
            f'<div class="rec-title">{html.escape(cat["name"])}</div>{head}',
            unsafe_allow_html=True,
        )

    cats = [c for c in rec["categories"] if any(i["category"] == c["name"] for i in items)]
    for cat in [c for c in cats if c["name"] == SCREENINGS]:
        with st.container(key="wcard-prev-screenings"):
            title(cat)
            for i in screenings:
                item_row(i, done.get(i["id"]))
    others = [c for c in cats if c["name"] != SCREENINGS]
    for row in range(0, len(others), 2):
        columns = st.columns(2, gap="medium")
        for col, cat in zip(columns, others[row : row + 2], strict=False):
            with col, st.container(key=f"wcard-prev-{row}-{cat['name'][:12]}"):
                title(cat)
                links = "".join(
                    f'<li><a href="{html.escape(i["url"])}" target="_blank" rel="noopener">'
                    f"{html.escape(i['title'])}</a></li>"
                    for i in items
                    if i["category"] == cat["name"]
                )
                st.markdown(f'<ul class="mhf-list">{links}</ul>', unsafe_allow_html=True)
    if st.button(
        "Ask the AI Health Librarian about my checklist",
        icon=":material/forum:",
        type="tertiary",
        key="prev-ask",
    ):
        st.session_state.session_id = None
        st.query_params.clear()
        st.session_state.pending_prompt = (
            "Which of my recommended screenings and vaccines should I ask my doctor about first?",
            "knowledge",
        )
        st.rerun()
    with st.expander("Change my answers"):
        profile_form(data["profile"], {})
        st.divider()
        if st.button("Delete my checklist", icon=":material/delete:", key="prev-delete"):
            api("DELETE", "/api/me/preventive")
            st.session_state.flash = "Checklist deleted"
            st.rerun()
    if rec.get("about"):
        with st.expander("About these recommendations"):
            st.markdown(
                f'<div class="fine">{html.escape(rec["about"])}</div>', unsafe_allow_html=True
            )
    attribution(rec)
