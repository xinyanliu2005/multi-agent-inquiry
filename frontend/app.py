"""Streamlit client for the inquiry API.

    uv run streamlit run frontend/app.py

Colors and fonts come from .streamlit/config.toml; layout CSS is in frontend/style.css. Messages are
rendered in keyed containers (each gets a `st-key-<key>` CSS class) rather than
st.chat_message, so the styling doesn't depend on Streamlit's internal chat markup.
"""

from __future__ import annotations

import html
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

import data_page
import labs_page
import preventive_page
import review
import trackers_page
import weight_page
from common import (
    API_URL,
    DEV_DEFAULT_USER,
    EMERGENCY_NUMBER,
    api,
    flash,
    short_date,
    show_chat,
    show_view,
    sse,
    svg,
)


@dataclass(frozen=True)
class Role:
    name: str
    blurb: str
    example: str
    icon: str  # inline SVG path data (24x24, stroked)


# The AI care team. Deliberately not "doctor"/"nurse": licensed titles would misrepresent
# an AI (California AB 489, in force since 2026-01-01, prohibits it). Each role's icon is
# reused on its welcome card, in reply avatars, and nowhere else.
ROLES: dict[str, Role] = {
    "inquiry": Role(
        "Care Navigator",
        "Talk through your symptoms. Get follow-up questions, how urgent it seems, and where "
        "to get care.",
        "I've had a headache and a mild fever for two days.",
        '<circle cx="12" cy="12" r="8.5"/><path d="M15.2 8.8 13.3 13.3 8.8 15.2 10.7 10.7Z"/>',
    ),
    "knowledge": Role(
        "Health Librarian",
        "Ask about conditions, tests and medicines. Answers cite MedlinePlus from the U.S. "
        "National Library of Medicine.",
        "What is type 2 diabetes, and how is it managed?",
        '<path d="M12 6.6C10.4 5.4 8.1 4.9 4.5 5v12.6c3.6-.1 5.9.4 7.5 1.6 1.6-1.2 3.9-1.7 '
        '7.5-1.6V5c-3.6-.1-5.9.4-7.5 1.6Z"/><path d="M12 6.6v12.6"/>',
    ),
    "report": Role(
        "Results Guide",
        "Attach a lab or exam report, or type your values. See what's outside the range and "
        "what to ask your doctor.",
        "My LDL cholesterol is 4.2 mmol/L. Is that high?",
        '<path d="M7 3.5h7l4 4V20a.5.5 0 0 1-.5.5h-10A.5.5 0 0 1 7 20Z"/><path d="M14 3.5V8h4"/>'
        '<path d="M9.5 17v-3M12 17v-5.5M14.5 17v-2"/>',
    ),
    "nutrition": Role(
        "Nutrition Coach",
        "Log your weight and meals, see calories in and out, and get ideas for what to eat "
        "tomorrow.",
        "Help me plan healthy meals for tomorrow.",
        '<path d="M5.5 18.5C5.5 10 10.5 5.5 19 5c-.3 8.6-4.9 13.5-13.5 13.5Z"/>'
        '<path d="M5.5 18.5 13.5 10.5"/>',
    ),
    "general": Role(
        "Front Desk",
        "Questions about this service, what it can do, and what's in your health record.",
        "What can you help me with?",
        '<path d="M5 6.5A1.5 1.5 0 0 1 6.5 5h11A1.5 1.5 0 0 1 19 6.5v8a1.5 1.5 0 0 1-1.5 1.5H11'
        'l-4 3.5V16h-.5A1.5 1.5 0 0 1 5 14.5Z"/>',
    ),
}
EMERGENCY_ICON = '<path d="M12 4.5 20.5 19h-17Z"/><path d="M12 10v4M12 16.8v.2"/>'
ASSISTANT_ICON = '<path d="M12 6v12M6 12h12"/>'
# Health record sections shown as lists, in page order (most safety-relevant first), with
# the hint shown in each card's add box.
RECORD_LISTS: dict[str, str] = {
    "allergies": "e.g. Penicillin (rash)",
    "medications": "e.g. Metformin 500 mg, twice a day",
    "chronic_conditions": "e.g. Type 2 diabetes, since 2019",
    "surgeries": "e.g. Appendix removed, 2015",
    "family_history": "e.g. Father: heart attack at 58",
    "notes": "e.g. I work night shifts",
}
RECORD_ABOUT: dict[str, str] = {
    "age_range": "e.g. 40-49",
    "sex": "e.g. Female",
    "pregnancy_status": "e.g. Not pregnant",
}
TOOL_STATUS = {
    "search_medlineplus": "Checked MedlinePlus",
    "save_patient_info": "Updated your health record",
    "get_health_record": "Checked your health record",
    "get_nutrition_log": "Checked your weight and food log",
    "get_report": "Read your report",
    "ask_report": "Checked the original report",
    "handoff": "Handed to the right teammate",
}

st.set_page_config(
    page_title="Patient Assistant",
    page_icon=":material/local_hospital:",
    layout="centered",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

CSS = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")


# --- pieces ---------------------------------------------------------------------------


def who(agent: str | None) -> str:
    """Avatar + role name heading for an assistant reply."""
    if agent == "emergency":
        cls, icon, name = "who alarm", EMERGENCY_ICON, "Emergency guidance"
    elif role := ROLES.get(agent or ""):
        cls, icon, name = "who", role.icon, f"AI {role.name}"
    else:
        cls, icon, name = "who", ASSISTANT_ICON, "Patient Assistant"
    return f'<div class="{cls}"><span class="av">{svg(icon)}</span>{name}</div>'


def signage(active: str | None, *, compact: bool) -> None:
    chips = []
    for key, role in ROLES.items():
        cls = "chip on" if key == active else "chip"
        chips.append(f'<span class="{cls}"><i></i>{role.name}</span>')
    if active == "emergency":
        chips.insert(0, '<span class="chip alarm"><i></i>Emergency guidance</span>')
    st.markdown(
        f'<div class="desk{" compact" if compact else ""}"><div class="desk-top">'
        '<div class="mark"></div><div><div class="desk-eyebrow">Your AI care team</div>'
        '<div class="desk-title">Patient Assistant</div></div></div>'
        f'<div class="desk-row">{"".join(chips)}</div></div>'
        '<div class="note">General health information, not a diagnosis. '
        f"In an emergency, call <b>{EMERGENCY_NUMBER}</b>.</div>",
        unsafe_allow_html=True,
    )


def attachment_chips(names: list[str]) -> None:
    if names:
        chips = "".join(f'<span class="att"><b>PDF</b>{html.escape(n)}</span>' for n in names)
        st.markdown(f'<div class="atts">{chips}</div>', unsafe_allow_html=True)


def message(i: int, m: dict[str, Any]) -> None:
    if m["role"] == "user":
        with st.container(key=f"msg-u-{i}"):
            attachment_chips([a["filename"] for a in m.get("attachments") or []])
            st.markdown(m["text"])
        return
    kind = "e" if m.get("agent") == "emergency" else "a"
    with st.container(key=f"msg-{kind}-{i}"):
        st.markdown(who(m.get("agent")), unsafe_allow_html=True)
        st.markdown(m["text"])


def stream_reply(events: Iterator[tuple[str, dict[str, Any]]]) -> None:
    """Render a reply as it streams. The page reruns afterwards and redraws from history."""
    with st.container(key="msg-a-live"):
        head, body, status = st.empty(), st.empty(), st.empty()
        head.markdown(who(None), unsafe_allow_html=True)
        body.markdown('<div class="dots"><i></i><i></i><i></i></div>', unsafe_allow_html=True)
        text = ""
        for event, data in events:
            if event == "route":
                head.markdown(who(data.get("agent")), unsafe_allow_html=True)
            elif event == "token":
                text += data["text"]
                body.markdown(text + " ▍")
            elif event in ("replace", "error"):
                text = data.get("text") or "Something went wrong. Please try again."
                body.markdown(text)
            elif event == "tool":
                note = TOOL_STATUS.get(data.get("name", ""), "Working…")
                status.markdown(
                    f'<div class="status">{html.escape(note)}</div>', unsafe_allow_html=True
                )
        if text:
            body.markdown(text)


def consent_card(sid: str, ask: dict[str, Any]) -> None:
    with st.container(key="consent"):
        st.markdown(
            '<div class="eyebrow">Before I save this</div>'
            '<div class="consent-q">Remember this for future visits?</div>'
            f'<div class="fact"><span>{html.escape(ask.get("label", ask.get("field", "")))}</span>'
            f"<strong>{html.escape(str(ask.get('value', '')))}</strong></div>"
            '<div class="fine">Saved details help me give better guidance next time. '
            "They go in your health record, where you can change or remove them any time."
            "</div>",
            unsafe_allow_html=True,
        )
        yes, no, _ = st.columns([1, 1, 2])
        approved = None
        if yes.button("Remember", type="primary", icon=":material/check:", width="stretch"):
            approved = True
        if no.button("Don't remember", width="stretch"):
            approved = False
    if approved is not None:
        stream_reply(sse(f"/api/sessions/{sid}/resume", {"approved": approved}))
        st.rerun()


def welcome() -> None:
    st.markdown(
        '<div class="welcome"><h2>How can we help today?</h2>'
        "<p>Choose who you'd like to talk to, or just type below. You can also attach a lab "
        "report (PDF) with the <b>+</b> button.</p></div>",
        unsafe_allow_html=True,
    )
    keys = [k for k in ROLES if k != "general"]
    for row in (keys[:2], keys[2:]):
        cols = st.columns(2, gap="medium")
        for col, key in zip(cols, row, strict=True):
            role = ROLES[key]
            with col, st.container(key=f"role-{key}"):
                st.markdown(
                    f'<div class="role-top"><span class="role-ico">{svg(role.icon)}</span>'
                    f'<div><div class="role-kicker">AI</div><div class="role-name">{role.name}'
                    f'</div></div></div><p class="role-blurb">{html.escape(role.blurb)}</p>',
                    unsafe_allow_html=True,
                )
                example_button(key, role)
    desk = ROLES["general"]
    with st.container(key="frontdesk"):
        text, button = st.columns([3.5, 1.5], vertical_alignment="center", gap="small")
        text.markdown(
            f'<div class="fd"><span class="role-ico">{svg(desk.icon)}</span><div>'
            f"<b>AI {desk.name}</b>Questions about this service and your health record."
            "</div></div>",
            unsafe_allow_html=True,
        )
        with button:
            example_button("general", desk)


def example_button(key: str, role: Role) -> None:
    """One-tap example; it goes straight to that role (no routing guess)."""
    if st.button(
        f"“{role.example}”",
        key=f"ex-{key}",
        type="tertiary",
        icon=":material/arrow_forward:",
        width="stretch",
    ):
        st.session_state.pending_prompt = (role.example, key)
        st.rerun()


def ensure_session() -> str:
    if not st.session_state.session_id:
        new_id = api("POST", "/api/sessions", json={}).json()["id"]
        st.session_state.session_id = new_id
        st.query_params["c"] = new_id
    return st.session_state.session_id


def upload_reports(files: list[Any], sid: str) -> list[dict[str, Any]]:
    """Upload PDFs and wait for extraction. Returns the documents that are ready."""
    ready: list[dict[str, Any]] = []
    with st.status("Reading your report…", expanded=False) as box:
        for f in files:
            r = api(
                "POST",
                "/api/documents",
                data={"session_id": sid},
                files={"file": (f.name, f.getvalue(), "application/pdf")},
            )
            if r.status_code != 202:
                box.update(label=f"Couldn't upload {f.name}", state="error")
                st.error(r.json().get("detail", "Upload failed."))
                continue
            doc = r.json()
            deadline = time.monotonic() + 180
            while doc["status"] == "processing" and time.monotonic() < deadline:
                time.sleep(1)
                doc = api("GET", f"/api/documents/{doc['id']}").json()
            if doc["status"] == "ready":
                ready.append(doc)
            else:
                box.update(label=f"Couldn't read {f.name}", state="error")
                st.error(doc.get("error") or "This report is taking too long. Please try again.")
        if ready:
            box.update(label="Report ready", state="complete")
    return ready


def send(text: str, files: list[Any] | None = None, agent: str | None = None) -> None:
    sid = ensure_session()
    with st.container(key="msg-u-live"):
        attachment_chips([f.name for f in files or []])
        if text:
            st.markdown(text)
    docs = upload_reports(files, sid) if files else []
    if files and not docs:
        return  # upload failed: the error is shown and nothing is sent
    body: dict[str, Any] = {"text": text or "Please explain my report."}
    if docs:
        body["attachments"] = [d["id"] for d in docs]
    if agent:
        body["agent"] = agent
    stream_reply(sse(f"/api/sessions/{sid}/chat", body))
    st.rerun()


def record_call(method: str, path: str, done: str, **kw: Any) -> None:
    """Change the record, then redraw with a confirmation (or show why it failed)."""
    r = api(method, path, **kw)
    if r.status_code >= 400:
        detail = r.json().get("detail") if r.content else r.reason_phrase
        if isinstance(detail, list):  # validation errors
            detail = "please enter some text, up to 300 characters."
        st.error(f"Couldn't save that: {detail}")
        return
    st.session_state.flash = done
    st.session_state.pop("editing", None)
    st.rerun()


def entry_row(e: dict[str, Any]) -> None:
    eid = e["id"]
    with st.container(key=f"entry-{eid}"):
        if st.session_state.get("editing") == eid:
            with st.form(key=f"edit-{eid}", border=False):
                text = st.text_input(
                    "Edit entry", e["text"], max_chars=300, label_visibility="collapsed"
                )
                save, cancel, _ = st.columns([1, 1, 2], gap="small")
                if save.form_submit_button("Save", type="primary", width="stretch"):
                    record_call("PATCH", f"/api/me/record/{eid}", "Saved", json={"text": text})
                if cancel.form_submit_button("Cancel", width="stretch"):
                    st.session_state.pop("editing", None)
                    st.rerun()
            return
        origin = "From a conversation" if e["source"] == "patient_confirmed" else "Added by you"
        when = short_date(e["updated_at"])
        text, edit, drop = st.columns([8, 1, 1], vertical_alignment="center", gap="small")
        text.markdown(
            f'<div class="entry">{html.escape(e["text"])}'
            f"<small>{origin}{' · ' + when if when else ''}</small></div>",
            unsafe_allow_html=True,
        )
        if edit.button(":material/edit:", key=f"edit-btn-{eid}", type="tertiary", help="Edit"):
            st.session_state.editing = eid
            st.rerun()
        if drop.button(":material/close:", key=f"forget-rec-{eid}", type="tertiary", help="Remove"):
            record_call("DELETE", f"/api/me/record/{eid}", "Removed from your health record")


def record_card(section: dict[str, Any]) -> None:
    key, label, entries = section["section"], section["label"], section["entries"]
    with st.container(key=f"rec-{key}"):
        count = f"<span>{len(entries)}</span>" if entries else ""
        st.markdown(f'<div class="rec-title">{label}{count}</div>', unsafe_allow_html=True)
        if not entries:
            st.markdown('<div class="rec-none">Nothing added yet.</div>', unsafe_allow_html=True)
        for e in entries:
            entry_row(e)
        with (
            st.container(key=f"addbox-{key}"),
            st.form(key=f"add-{key}", clear_on_submit=True, border=False),
        ):
            box, go = st.columns([4, 1], vertical_alignment="bottom", gap="small")
            text = box.text_input(
                f"Add to {label.lower()}",
                placeholder=RECORD_LISTS[key],
                max_chars=300,
                label_visibility="collapsed",
            )
            if go.form_submit_button("Add", width="stretch") and text.strip():
                record_call(
                    "POST",
                    "/api/me/record",
                    f"Added to {label.lower()}",
                    json={"section": key, "text": text},
                )


def about_card(sections: dict[str, dict[str, Any]]) -> None:
    with st.container(key="rec-about"):
        st.markdown('<div class="rec-title">About you</div>', unsafe_allow_html=True)
        current = {
            k: (sections[k]["entries"][0]["text"] if sections[k]["entries"] else "")
            for k in RECORD_ABOUT
        }
        with st.form(key="about", border=False):
            values: dict[str, str] = {}
            cols = st.columns(3, gap="small")
            for col, (k, hint) in zip(cols, RECORD_ABOUT.items(), strict=True):
                values[k] = col.text_input(
                    sections[k]["label"], current[k], placeholder=hint, max_chars=100
                ).strip()
            if st.form_submit_button("Save", type="primary", icon=":material/check:"):
                for k, value in values.items():
                    if value == current[k]:
                        continue
                    if value:
                        r = api("POST", "/api/me/record", json={"section": k, "text": value})
                    else:
                        r = api("DELETE", f"/api/me/record/{k}")
                    if r.status_code >= 400:
                        st.error(f"Couldn't save {sections[k]['label'].lower()}.")
                        return
                st.session_state.flash = "Saved"
                st.rerun()


def record_page(record: dict[str, Any], has_conversation: bool) -> None:
    flash()
    if st.button(
        "Back to the conversation" if has_conversation else "Start a conversation",
        icon=":material/arrow_back:",
        type="tertiary",
        key="back",
    ):
        show_chat()
        st.rerun()
    updated = short_date(record.get("updated_at"))
    st.markdown(
        '<div class="rec-head"><div class="eyebrow">Your health record</div>'
        "<h2>What your care team knows about you</h2>"
        "<p>Add the details you'd like your AI care team to keep in mind. They read this "
        "when it helps answer your questions, and facts you confirm in a conversation appear "
        "here too. Change or remove anything at any time.</p>"
        + (f'<div class="rec-meta">Last updated {updated}</div>' if updated else "")
        + "</div>",
        unsafe_allow_html=True,
    )
    sections = {s["section"]: s for s in record["sections"]}
    about_card(sections)
    keys = list(RECORD_LISTS)
    for pair in (keys[0:2], keys[2:4], keys[4:6]):
        for col, key in zip(st.columns(2, gap="medium"), pair, strict=True):
            with col:
                record_card(sections[key])
    past_conversations()
    st.markdown(
        '<div class="fine rec-fine">Entries come from you and aren\'t checked by a clinician. '
        "They don't replace your medical records at a hospital or clinic.</div>",
        unsafe_allow_html=True,
    )


def past_conversations() -> None:
    """What the care team recalls from earlier conversations, and the switch to stop it."""
    on = api("GET", "/api/me/settings").json().get("conversation_memory", True)
    episodes = api("GET", "/api/me/episodes").json() if on else []
    with st.container(key="rec-episodes"):
        st.markdown(
            '<div class="rec-title">From your past conversations'
            + (f"<span>{len(episodes)}</span>" if episodes else "")
            + "</div>",
            unsafe_allow_html=True,
        )
        wanted = st.toggle(
            "Remember my conversations",
            value=on,
            key="memory-toggle",
            help="When on, short summaries of your conversations help your care team in "
            "later ones. Turning it off deletes the saved summaries and stops new ones.",
        )
        if wanted != on:
            r = api("PUT", "/api/me/settings", json={"conversation_memory": wanted})
            if r.status_code < 400:
                n = r.json().get("summaries_deleted", 0)
                gone = f"{n} summary" if n == 1 else f"{n} summaries"
                st.session_state.flash = (
                    "Conversation memory turned on"
                    if wanted
                    else f"Conversation memory turned off; {gone} deleted"
                )
                st.rerun()
            st.error("Couldn't change that setting. Please try again.")
        if not on:
            st.markdown(
                '<div class="rec-none">Off. Your care team won\'t recall earlier conversations, '
                "and none are summarized. Your health record is still used.</div>",
                unsafe_allow_html=True,
            )
            return
        st.markdown(
            '<div class="rec-none">Short summaries your care team can recall in later '
            "conversations. Deleting a conversation also deletes its summary.</div>",
            unsafe_allow_html=True,
        )
        if not episodes:
            st.markdown(
                '<div class="rec-none">Nothing yet. Conversations are summarized once they '
                "have a couple of exchanges.</div>",
                unsafe_allow_html=True,
            )
        for e in episodes[:8]:
            st.markdown(
                f'<div class="episode"><b>{html.escape(e.get("title") or e.get("topic") or "")}</b>'
                f"<small>{short_date(e.get('ended_at'))}</small>"
                f"<p>{html.escape(e.get('summary') or '')}</p></div>",
                unsafe_allow_html=True,
            )


def login_settings() -> dict[str, Any] | None:
    """Streamlit's [auth] section (Auth0) when sign-in is configured; None in dev mode."""
    try:
        section = st.secrets.get("auth")
    except Exception:  # no secrets.toml at all
        return None
    return dict(section) if section else None


def sign_in_page() -> None:
    signage(None, compact=False)
    st.markdown(
        '<div class="welcome"><h2>Sign in to your AI care team</h2>'
        "<p>Your conversations, health record, reports and weight plan are private to your "
        "account. Sign-in is handled by Auth0, so this app never sees your password.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    if st.button("Sign in", type="primary", icon=":material/login:", key="sign-in"):
        st.login()


def side_label(text: str) -> None:
    st.markdown(f'<div class="side-label">{text}</div>', unsafe_allow_html=True)


def nav_item(name: str, label: str, icon: str, view: str, sub: str = "") -> None:
    """A sidebar link to a page; the open page is lit like the current conversation."""
    with st.container(key=f"nav-{name}-on" if view == name else f"nav-{name}"):
        if st.button(label, key=f"open-{name}", icon=icon, type="tertiary", width="stretch"):
            show_view(name)
            st.rerun()
        if sub:
            st.markdown(f'<div class="nav-sub">{html.escape(sub)}</div>', unsafe_allow_html=True)


def side_empty(text: str) -> None:
    st.markdown(f'<div class="empty">{text}</div>', unsafe_allow_html=True)


# --- page -----------------------------------------------------------------------------

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.session_state.setdefault("user_id", DEV_DEFAULT_USER)
st.session_state.setdefault("session_id", st.query_params.get("c"))

AUTH = login_settings()
if AUTH is not None:
    if str(AUTH.get("client_secret", "")).startswith("PASTE"):
        signage(None, compact=False)
        st.warning(
            "Sign-in is almost set up. Paste the Client Secret from your Auth0 application "
            "into `.streamlit/secrets.toml`, then restart Streamlit."
        )
        st.stop()
    if not st.user.is_logged_in:
        sign_in_page()
        st.stop()
    st.session_state.id_token = st.user.tokens["id"]

try:
    if "api_auth_mode" not in st.session_state:
        st.session_state.api_auth_mode = api("GET", "/healthz").json().get("auth_mode", "dev")
    if (AUTH is not None) != (st.session_state.api_auth_mode == "oidc"):
        signage(None, compact=False)
        st.error(
            "The sign-in settings don't match: "
            + (
                "this app signs patients in, but the API isn't checking sign-ins. Set "
                "`AUTH_MODE=oidc` (with `OIDC_ISSUER` and `OIDC_CLIENT_ID`) and restart the API."
                if AUTH is not None
                else "the API requires sign-in, but this app has no Auth0 settings in "
                "`.streamlit/secrets.toml`."
            )
        )
        st.session_state.pop("api_auth_mode", None)
        st.stop()
    first = api("GET", "/api/sessions")
    if first.status_code == 401:  # the ID token expired
        signage(None, compact=False)
        st.info("Your sign-in has expired. Please sign in again.")
        if st.button("Sign in again", type="primary", icon=":material/login:"):
            st.logout()
        st.stop()
    sessions = first.json()
    if "me" not in st.session_state:
        st.session_state.me = api("GET", "/api/me").json()
    record = api("GET", "/api/me/record").json()
    documents = api("GET", "/api/documents").json()
    weight = weight_page.fetch()
except (httpx.HTTPError, ValueError):
    signage(None, compact=False)
    st.error(f"Can't reach the assistant service at {API_URL}. Start the API, then reload.")
    st.code("uv run uvicorn inquiry.api.main:app --reload", language="bash")
    st.stop()

view = st.query_params.get("view")
VIEWS = ("record", "trackers", "labs", "preventive", "weight", "quality", "data")
view = view if view in VIEWS else "chat"
sid = st.session_state.session_id
if sid and sid not in {s["id"] for s in sessions}:
    sid = st.session_state.session_id = None
current = next((s for s in sessions if s["id"] == sid), None)

with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="mark"></div><div>Patient Assistant'
        "<small>Your AI care team</small></div></div>",
        unsafe_allow_html=True,
    )
    if st.button("New conversation", type="primary", icon=":material/add:", width="stretch"):
        st.session_state.session_id = None
        st.query_params.clear()
        st.session_state.pop("editing", None)
        st.rerun()

    side_label("Conversations")
    if not sessions:
        side_empty("Your conversations will appear here.")
    for s in sessions:
        key = "conv-current" if s["id"] == sid and view == "chat" else f"conv-{s['id']}"
        with st.container(key=key):
            label = s["title"] or "New conversation"
            if st.button(label, key=f"open-{s['id']}", type="tertiary", width="stretch"):
                st.session_state.session_id = s["id"]
                st.query_params["c"] = s["id"]
                show_chat()
                st.rerun()
    if current and st.button(
        "Delete this conversation", type="tertiary", icon=":material/delete:", key="delete"
    ):
        api("DELETE", f"/api/sessions/{sid}")
        st.session_state.session_id = None
        st.query_params.clear()
        st.rerun()

    side_label("Your health")
    if record["count"]:
        noun = "entry" if record["count"] == 1 else "entries"
        when = short_date(record["updated_at"])
        summary = f"{record['count']} {noun}" + (f" · updated {when}" if when else "")
    else:
        summary = "Add allergies, medications and other details your care team should know."
    nav_item("record", "Your health record", ":material/clinical_notes:", view, summary)
    nav_item("trackers", "Health trackers", ":material/monitor_heart:", view)
    nav_item("labs", "Lab results over time", ":material/labs:", view)
    nav_item("preventive", "Preventive care", ":material/checklist:", view)
    nav_item("weight", "Weight and food", ":material/monitor_weight:", view,
             weight_page.summary(weight))  # fmt: skip

    if st.session_state.me.get("is_admin"):
        side_label("Care team")
        nav_item("quality", "Answer quality", ":material/insights:", view)

    side_label("Reports")
    if not documents:
        side_empty(
            "Attach a lab or exam report (PDF) with the <b>+</b> button and the AI Results "
            "Guide will explain it."
        )
    pills = {
        "ready": ("Ready", "ok"),
        "processing": ("Reading…", "wait"),
        "failed": ("Couldn't read", "bad"),
    }
    for d in documents:
        text, tone = pills.get(d["status"], (d["status"], "wait"))
        with st.container(key=f"item-doc-{d['id']}"):
            left, right = st.columns([5, 1], vertical_alignment="center", gap="small")
            left.markdown(
                f'<div class="item doc"><b class="pdf">PDF</b><div>{html.escape(d["filename"])}'
                f'<span><i class="pill {tone}">{text}</i> {d["pages"] or "?"} page(s)</span>'
                "</div></div>",
                unsafe_allow_html=True,
            )
            if right.button(
                ":material/close:",
                key=f"forget-doc-{d['id']}",
                type="tertiary",
                help="Remove this report",
            ):
                api("DELETE", f"/api/documents/{d['id']}")
                st.rerun()

    if AUTH is not None:
        account = st.user.get("name") or st.user.get("email") or "Signed in"
        st.markdown(
            f'<div class="side-label">Account</div><div class="account">{html.escape(str(account))}'
            f"<small>{html.escape(str(st.user.get('email') or ''))}</small></div>",
            unsafe_allow_html=True,
        )
        nav_item("data", "Download or delete your data", ":material/folder_shared:", view)
        if st.button("Sign out", key="sign-out", icon=":material/logout:", type="tertiary"):
            st.logout()
    else:
        side_label("Account")
        nav_item("data", "Download or delete your data", ":material/folder_shared:", view)
        with st.expander("Developer"):
            new_user = st.text_input("User ID (dev auth)", st.session_state.user_id)
            if new_user != st.session_state.user_id:
                st.session_state.user_id = new_user
                st.session_state.session_id = None
                st.query_params.clear()
                st.rerun()
            st.caption(f"API: {API_URL}")

if view == "record":
    signage(None, compact=True)
    record_page(record, has_conversation=bool(sid))
    st.stop()
if view == "weight":
    signage(None, compact=True)
    weight_page.render(weight, record, has_conversation=bool(sid))
    st.stop()
if view == "trackers":
    signage(None, compact=True)
    trackers_page.render(has_conversation=bool(sid))
    st.stop()
if view == "labs":
    signage(None, compact=True)
    labs_page.render(bool(sid), documents)
    st.stop()
if view == "preventive":
    signage(None, compact=True)
    preventive_page.render(bool(sid), record, weight)
    st.stop()
if view == "data":
    signage(None, compact=True)
    data_page.render(documents, signed_in=AUTH is not None)
    st.stop()
if view == "quality" and st.session_state.me.get("is_admin"):
    signage(None, compact=True)
    if st.button("Back", icon=":material/arrow_back:", type="tertiary", key="back"):
        show_chat()
        st.rerun()
    review.quality_page({k: r.name for k, r in ROLES.items()})
    st.stop()

signage(current["last_agent"] if current else None, compact=bool(sid))
flash()

pending: list[dict[str, Any]] = []
if sid:
    detail = api("GET", f"/api/sessions/{sid}").json()
    msgs = detail["messages"]
    pending = detail.get("pending_interrupts") or []
    regen = st.session_state.pop("regen", False)
    last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
    for i, m in enumerate(msgs[: last_user + 1] if regen else msgs):
        message(i, m)
        if m.get("key") and m.get("agent") != "emergency" and m.get("kind") != "fallback":
            review.rate_reply(sid, m)
    if regen:  # the old reply is hidden while the new one streams in its place
        stream_reply(sse(f"/api/sessions/{sid}/regenerate", {}))
        st.rerun()
    if msgs and msgs[-1]["role"] == "assistant" and not pending:
        if review.reply_actions(sid):
            st.session_state.regen = True
            st.session_state.get("visit", {}).pop(sid, None)
            st.rerun()
        review.visit_summary_card(sid)
else:
    welcome()
    if not record["count"]:
        with st.container(key="nudge"):
            if st.button(
                "Add your allergies and medications to your health record, so answers fit you",
                key="nudge-record",
                icon=":material/clinical_notes:",
                type="tertiary",
                width="stretch",
            ):
                show_view("record")
                st.rerun()

if pending:
    consent_card(sid or "", pending[0])

if prompt := st.session_state.pop("pending_prompt", None):
    text, agent = prompt if isinstance(prompt, tuple) else (prompt, None)
    send(text, agent=agent)

placeholder = "Answer the question above to continue" if pending else "Message your AI care team"
submitted = st.chat_input(
    placeholder,
    disabled=bool(pending),
    accept_file="multiple",
    file_type=["pdf"],
    max_upload_size=10,
)
if submitted:
    send((submitted.text or "").strip(), list(submitted.files or []))
