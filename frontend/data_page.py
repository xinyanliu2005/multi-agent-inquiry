"""Your data (`?view=data`): download everything the app keeps, or delete it."""

from __future__ import annotations

import html
from datetime import date
from typing import Any

import streamlit as st

from common import api, error_detail, flash, show_chat

KEPT = [
    ("Conversations", "every message you sent and every reply, with which AI role answered"),
    ("Health record", "allergies, medications, conditions and the other details you keep"),
    ("Reports", "the PDFs you attached and what the app read from them"),
    ("Trackers and weight plan", "blood pressure, blood sugar, symptoms, weight, food, exercise"),
    ("Preventive care", "your checklist answers and what you ticked off"),
    ("Conversation summaries", "the short notes that let the care team recall earlier chats"),
    ("Ratings", "the thumbs up or down you gave replies, and any comments"),
]


def render(documents: list[dict[str, Any]], signed_in: bool) -> None:
    flash()
    if st.button("Back", icon=":material/arrow_back:", type="tertiary", key="back"):
        show_chat()
        st.rerun()
    st.markdown(
        '<div class="rec-head"><div class="eyebrow">Your data</div>'
        "<h2>Download or delete your data</h2>"
        "<p>Everything the app keeps about you, in one file you can save or take to another "
        "service. Or remove all of it.</p></div>",
        unsafe_allow_html=True,
    )
    items = "".join(f"<li><b>{html.escape(a)}</b>: {html.escape(b)}</li>" for a, b in KEPT)
    left, right = st.columns([3, 2], gap="medium")
    with left, st.container(key="wcard-data-get"):
        st.markdown(
            f'<div class="rec-title">Download your data</div><ul class="kept">{items}</ul>',
            unsafe_allow_html=True,
        )
        if st.button("Prepare my download", icon=":material/folder_zip:", key="data-prepare"):
            with st.spinner("Collecting your data…"):
                r = api("GET", "/api/me/export", timeout=120)
            if r.status_code == 200:
                st.session_state.export = r.content
            else:
                st.error(error_detail(r, "Couldn't prepare the download. Please try again."))
        if blob := st.session_state.get("export"):
            st.download_button(
                "Download (JSON)",
                data=blob,
                file_name=f"my-health-data-{date.today().isoformat()}.json",
                mime="application/json",
                icon=":material/download:",
                type="primary",
                on_click=lambda: st.session_state.pop("export", None),
            )
        st.markdown(
            '<div class="fine">The file is JSON, a plain-text format other apps can read. It '
            "lists your reports; get the PDFs themselves under Your reports.</div>",
            unsafe_allow_html=True,
        )
    with right, st.container(key="wcard-data-pdfs"):
        st.markdown('<div class="rec-title">Your reports</div>', unsafe_allow_html=True)
        if not documents:
            st.markdown('<div class="rec-none">No reports attached.</div>', unsafe_allow_html=True)
        for d in documents:
            with st.container(key=f"entry-pdf-{d['id']}"):
                cached = st.session_state.get(f"pdf-{d['id']}")
                text, act = st.columns([5, 2], vertical_alignment="center", gap="small")
                text.markdown(
                    f'<div class="entry">{html.escape(d["filename"])}'
                    f"<small>{d['pages'] or '?'} page(s)</small></div>",
                    unsafe_allow_html=True,
                )
                if cached:
                    act.download_button(
                        ":material/download:",
                        data=cached,
                        file_name=d["filename"],
                        mime="application/pdf",
                        key=f"get-pdf-{d['id']}",
                        help="Save the PDF",
                    )
                elif act.button(
                    ":material/file_open:",
                    key=f"fetch-pdf-{d['id']}",
                    help="Get the PDF",
                    type="tertiary",
                ):
                    r = api("GET", f"/api/documents/{d['id']}/file", timeout=60)
                    if r.status_code == 200:
                        st.session_state[f"pdf-{d['id']}"] = r.content
                        st.rerun()
                    st.error("Couldn't get that file.")

    with st.container(key="wcard-data-delete"):
        st.markdown(
            '<div class="rec-title">Delete everything</div><div class="rec-none">This removes '
            "all of the above from the app, right away and for good: every conversation, your "
            "health record, reports, trackers, weight plan, checklist, summaries, and ratings. "
            "It can't be undone, so download your data first if you want a copy.</div>",
            unsafe_allow_html=True,
        )
        typed = st.text_input("Type DELETE to confirm", max_chars=10, key="data-confirm")
        if st.button(
            "Delete all my data",
            icon=":material/delete_forever:",
            disabled=typed.strip() != "DELETE",
            key="data-delete",
        ):
            with st.spinner("Deleting…"):
                r = api("DELETE", "/api/me", json={"confirm": "DELETE"}, timeout=120)
            if r.status_code != 200:
                st.error(error_detail(r, "Couldn't delete everything. Please try again."))
            else:
                n = r.json()
                for key in [
                    k for k in st.session_state if str(k).startswith(("pdf-", "export", "visit"))
                ]:
                    st.session_state.pop(key, None)
                st.session_state.session_id = None
                st.session_state.flash = (
                    f"Deleted {n['conversations']} conversations, {n['documents']} reports, "
                    f"and {n['records']} other items"
                )
                st.rerun()
        st.markdown(
            '<div class="fine">'
            + (
                "Your sign-in account (email and password, kept by our sign-in provider) isn't "
                "part of this: signing in again starts an empty record. "
                if signed_in
                else ""
            )
            + "Messages already sent to the AI model provider follow its own retention "
            "rules.</div>",
            unsafe_allow_html=True,
        )
