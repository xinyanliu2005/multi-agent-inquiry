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
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
EMERGENCY_NUMBER = os.environ.get("EMERGENCY_NUMBER", "911")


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
    "general": Role(
        "Front Desk",
        "Questions about this service, what it can do, and the details it remembers for you.",
        "What can you help me with?",
        '<path d="M5 6.5A1.5 1.5 0 0 1 6.5 5h11A1.5 1.5 0 0 1 19 6.5v8a1.5 1.5 0 0 1-1.5 1.5H11'
        'l-4 3.5V16h-.5A1.5 1.5 0 0 1 5 14.5Z"/>',
    ),
}
EMERGENCY_ICON = '<path d="M12 4.5 20.5 19h-17Z"/><path d="M12 10v4M12 16.8v.2"/>'
ASSISTANT_ICON = '<path d="M12 6v12M6 12h12"/>'
TOOL_STATUS = {
    "search_medlineplus": "Checked MedlinePlus",
    "save_patient_info": "Updated your saved details",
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


# --- API ------------------------------------------------------------------------------


def api(method: str, path: str, **kw: Any) -> httpx.Response:
    headers = {"X-User-Id": st.session_state.user_id}
    return httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=30, **kw)


def sse(path: str, body: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    headers = {"X-User-Id": st.session_state.user_id}
    timeout = httpx.Timeout(180, connect=10)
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


def svg(paths: str) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{paths}</svg>'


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


def welcome() -> None:
    st.markdown(
        '<div class="welcome"><h2>How can we help today?</h2>'
        "<p>Choose who you'd like to talk to, or just type below. You can also attach a lab "
        "report (PDF) with the <b>+</b> button.</p></div>",
        unsafe_allow_html=True,
    )
    keys = list(ROLES)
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
                if st.button(
                    f"“{role.example}”",
                    key=f"ex-{key}",
                    type="tertiary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                ):
                    st.session_state.pending_prompt = role.example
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


def send(text: str, files: list[Any] | None = None) -> None:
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
    stream_reply(sse(f"/api/sessions/{sid}/chat", body))
    st.rerun()


def side_label(text: str) -> None:
    st.markdown(f'<div class="side-label">{text}</div>', unsafe_allow_html=True)


def side_empty(text: str) -> None:
    st.markdown(f'<div class="empty">{text}</div>', unsafe_allow_html=True)


# --- page -----------------------------------------------------------------------------

st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)
st.session_state.setdefault("user_id", "dev-user")
st.session_state.setdefault("session_id", st.query_params.get("c"))

try:
    sessions = api("GET", "/api/sessions").json()
    profile = api("GET", "/api/me/profile").json()
    documents = api("GET", "/api/documents").json()
except (httpx.HTTPError, ValueError):
    signage(None, compact=False)
    st.error(f"Can't reach the assistant service at {API_URL}. Start the API, then reload.")
    st.code("uv run uvicorn inquiry.api.main:app --reload", language="bash")
    st.stop()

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
        st.rerun()

    side_label("Conversations")
    if not sessions:
        side_empty("Your conversations will appear here.")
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

    side_label("What I remember")
    if not profile:
        side_empty(
            "Nothing yet. If you mention allergies, conditions or medications, I'll ask "
            "before remembering them."
        )
    for fact in profile:
        with st.container(key=f"item-mem-{fact['field']}"):
            left, right = st.columns([5, 1], vertical_alignment="center", gap="small")
            left.markdown(
                f'<div class="item"><span>{html.escape(fact["label"])}</span>'
                f"{html.escape(str(fact['value']))}</div>",
                unsafe_allow_html=True,
            )
            if right.button(
                ":material/close:",
                key=f"forget-{fact['field']}",
                type="tertiary",
                help=f"Forget {fact['label'].lower()}",
            ):
                api("DELETE", f"/api/me/profile/{fact['field']}")
                st.rerun()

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

    with st.expander("Developer"):
        new_user = st.text_input("User ID (dev auth)", st.session_state.user_id)
        if new_user != st.session_state.user_id:
            st.session_state.user_id = new_user
            st.session_state.session_id = None
            st.query_params.clear()
            st.rerun()
        st.caption(f"API: {API_URL}")

signage(current["last_agent"] if current else None, compact=bool(sid))

pending: list[dict[str, Any]] = []
if sid:
    detail = api("GET", f"/api/sessions/{sid}").json()
    for i, m in enumerate(detail["messages"]):
        message(i, m)
    pending = detail.get("pending_interrupts") or []
else:
    welcome()

if pending:
    consent_card(sid or "", pending[0])

if prompt := st.session_state.pop("pending_prompt", None):
    send(prompt)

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
