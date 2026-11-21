"""Streamlit client for the inquiry API.

    uv run streamlit run frontend/app.py

Colors and fonts come from .streamlit/config.toml; layout CSS is in frontend/style.css. Messages are
rendered in keyed containers (each gets a `st-key-<key>` CSS class) rather than
st.chat_message, so the styling doesn't depend on Streamlit's internal chat markup.
"""

from __future__ import annotations

import html
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
EMERGENCY_NUMBER = os.environ.get("EMERGENCY_NUMBER", "911")

DESKS = [
    ("inquiry", "Symptom check"),
    ("knowledge", "Medical questions"),
    ("report", "Report explanations"),
    ("general", "General help"),
]
DESK_LABEL = dict(DESKS) | {"emergency": "Emergency guidance"}
TOOL_STATUS = {
    "search_medlineplus": "Checked MedlinePlus",
    "save_patient_info": "Updated your saved details",
    "handoff": "Passed to the right desk",
}
EXAMPLES = [
    "I've had a headache and a mild fever for two days.",
    "What is type 2 diabetes, and how is it managed?",
    "My LDL cholesterol is 4.2 mmol/L. Is that high?",
]

st.set_page_config(
    page_title="Patient Assistant",
    page_icon=":material/local_hospital:",
    layout="centered",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

CSS = (Path(__file__).with_name("style.css")).read_text(encoding="utf-8")


# --- API ------------------------------------------------------------------------------


def api(method: str, path: str, **kw: Any) -> httpx.Response:
    headers = {"X-User-Id": st.session_state.user_id}
    return httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=30, **kw)


def sse(path: str, body: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    headers = {"X-User-Id": st.session_state.user_id}
    timeout = httpx.Timeout(120, connect=10)
    with httpx.stream("POST", f"{API_URL}{path}", json=body, headers=headers, timeout=timeout) as r:
        if r.status_code != 200:
            r.read()
            detail = r.json().get("detail", r.text) if r.content else r.reason_phrase
            yield "error", {"text": f"Couldn't send that ({r.status_code}): {detail}"}
            return
        event, data_lines = "message", []
        for line in r.iter_lines():
            if line.startswith(":"):
                continue
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: "):
                data_lines.append(line[6:])
            elif line == "" and data_lines:
                yield event, json.loads("".join(data_lines))
                event, data_lines = "message", []


# --- pieces ---------------------------------------------------------------------------


def eyebrow(agent: str | None) -> str:
    label = DESK_LABEL.get(agent or "", "Patient Assistant")
    cls = "eyebrow alarm" if agent == "emergency" else "eyebrow"
    return f'<div class="{cls}">{html.escape(label)}</div>'


def signage(active: str | None) -> None:
    chips = []
    for key, label in DESKS:
        cls = "chip on" if key == active else "chip"
        chips.append(f'<span class="{cls}"><i></i>{label}</span>')
    if active == "emergency":
        chips.insert(0, '<span class="chip alarm"><i></i>Emergency guidance</span>')
    st.markdown(
        '<div class="desk"><div class="desk-top"><div class="mark"></div><div>'
        '<div class="desk-eyebrow">Patient services</div>'
        '<div class="desk-title">Patient Assistant</div></div></div>'
        f'<div class="desk-row">{"".join(chips)}</div></div>'
        f'<div class="note">General health information, not a diagnosis. '
        f"In an emergency, call {EMERGENCY_NUMBER}.</div>",
        unsafe_allow_html=True,
    )


def message(i: int, m: dict[str, Any]) -> None:
    if m["role"] == "user":
        with st.container(key=f"msg-u-{i}"):
            st.markdown(m["text"])
        return
    kind = "e" if m.get("agent") == "emergency" else "a"
    with st.container(key=f"msg-{kind}-{i}"):
        st.markdown(eyebrow(m.get("agent")), unsafe_allow_html=True)
        st.markdown(m["text"])


def stream_reply(events: Iterator[tuple[str, dict[str, Any]]]) -> None:
    """Render a reply as it streams. The page reruns afterwards and redraws from history."""
    with st.container(key="msg-a-live"):
        head, body, status = st.empty(), st.empty(), st.empty()
        head.markdown(eyebrow(None), unsafe_allow_html=True)
        body.markdown('<span class="typing">Thinking…</span>', unsafe_allow_html=True)
        text = ""
        for event, data in events:
            if event == "route":
                head.markdown(eyebrow(data.get("agent")), unsafe_allow_html=True)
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
            "You can review or remove them any time under “What I remember”.</div>",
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


def send(text: str) -> None:
    if not st.session_state.session_id:
        new_id = api("POST", "/api/sessions", json={}).json()["id"]
        st.session_state.session_id = new_id
        st.query_params["c"] = new_id
    sid = st.session_state.session_id
    with st.container(key="msg-u-live"):
        st.markdown(text)
    stream_reply(sse(f"/api/sessions/{sid}/chat", {"text": text}))
    st.rerun()


# --- page -----------------------------------------------------------------------------

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.session_state.setdefault("user_id", "dev-user")
st.session_state.setdefault("session_id", st.query_params.get("c"))

try:
    sessions = api("GET", "/api/sessions").json()
    profile = api("GET", "/api/me/profile").json()
except (httpx.HTTPError, ValueError):
    signage(None)
    st.error(f"Can't reach the assistant service at {API_URL}. Start the API, then reload.")
    st.code("uv run uvicorn inquiry.api.main:app --reload", language="bash")
    st.stop()

sid = st.session_state.session_id
if sid and sid not in {s["id"] for s in sessions}:
    sid = st.session_state.session_id = None
current = next((s for s in sessions if s["id"] == sid), None)

with st.sidebar:
    st.markdown(
        '<div class="side-brand"><div class="mark"></div>Patient Assistant</div>',
        unsafe_allow_html=True,
    )
    if st.button("New conversation", type="primary", icon=":material/add:", width="stretch"):
        st.session_state.session_id = None
        st.query_params.clear()
        st.rerun()

    st.markdown('<div class="side-label">Conversations</div>', unsafe_allow_html=True)
    if not sessions:
        st.markdown(
            '<div class="empty">Your conversations will appear here.</div>',
            unsafe_allow_html=True,
        )
    for s in sessions:
        key = "conv-current" if s["id"] == sid else f"conv-{s['id']}"
        with st.container(key=key):
            label = s["title"] or "New conversation"
            if st.button(label, key=f"open-{s['id']}", type="tertiary", width="stretch"):
                st.session_state.session_id = s["id"]
                st.query_params["c"] = s["id"]
                st.rerun()
    if current and st.button(
        "Delete this conversation", type="tertiary", icon=":material/delete:", key="delete"
    ):
        api("DELETE", f"/api/sessions/{sid}")
        st.session_state.session_id = None
        st.query_params.clear()
        st.rerun()

    st.markdown('<div class="side-label">What I remember</div>', unsafe_allow_html=True)
    if not profile:
        st.markdown(
            '<div class="empty">Nothing yet. If you mention allergies, conditions or '
            "medications, I'll ask before remembering them.</div>",
            unsafe_allow_html=True,
        )
    for fact in profile:
        left, right = st.columns([4, 1.4], vertical_alignment="center")
        left.markdown(
            f'<div class="mem"><span>{html.escape(fact["label"])}</span>'
            f"{html.escape(str(fact['value']))}</div>",
            unsafe_allow_html=True,
        )
        if right.button("Forget", key=f"forget-{fact['field']}", type="tertiary"):
            api("DELETE", f"/api/me/profile/{fact['field']}")
            st.rerun()

    with st.expander("Developer"):
        new_user = st.text_input("User ID (dev auth)", st.session_state.user_id)
        if new_user != st.session_state.user_id:
            st.session_state.user_id = new_user
            st.session_state.session_id = None
            st.query_params.clear()
            st.rerun()
        st.caption(f"API: {API_URL}")

signage(current["last_agent"] if current else None)

pending: list[dict[str, Any]] = []
if sid:
    detail = api("GET", f"/api/sessions/{sid}").json()
    for i, m in enumerate(detail["messages"]):
        message(i, m)
    pending = detail.get("pending_interrupts") or []
else:
    st.markdown(
        '<div class="welcome"><h2>How can we help today?</h2>'
        "<p>Describe what you're feeling, ask about a health topic, or share values from a "
        "lab report. I'll ask a few questions and point you to the right kind of care.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown('<div class="side-label">Try an example</div>', unsafe_allow_html=True)
    with st.container(key="examples"):
        for n, example in enumerate(EXAMPLES):
            if st.button(example, key=f"ex-{n}", icon=":material/arrow_forward:", width="stretch"):
                st.session_state.pending_prompt = example
                st.rerun()

if pending:
    consent_card(sid or "", pending[0])

if prompt := st.session_state.pop("pending_prompt", None):
    send(prompt)

placeholder = (
    "Answer the question above to continue"
    if pending
    else "Describe your symptoms or ask a question"
)
if typed := st.chat_input(placeholder, disabled=bool(pending)):
    send(typed)
