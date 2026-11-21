"""Streamlit client for the inquiry API.

uv run streamlit run frontend/app.py
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
EMERGENCY_NUMBER = os.environ.get("EMERGENCY_NUMBER", "911")
AGENT_LABELS = {
    "inquiry": "🩺 Symptom check",
    "knowledge": "📚 Medical knowledge",
    "report": "📄 Report explanation",
    "general": "💬 General help",
    "emergency": "🚨 Emergency",
}
DISCLAIMER = (
    "This AI assistant provides general health information only. It does not diagnose and "
    f"is not a substitute for a doctor. In an emergency, call {EMERGENCY_NUMBER}."
)

st.set_page_config(page_title="Medical Inquiry Assistant", page_icon="🩺", layout="centered")


def api(method: str, path: str, **kw: Any) -> httpx.Response:
    headers = {"X-User-Id": st.session_state.user_id}
    return httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=30, **kw)


def sse_events(text: str, session_id: str) -> Iterator[tuple[str, dict[str, Any]]]:
    headers = {"X-User-Id": st.session_state.user_id}
    with httpx.stream(
        "POST",
        f"{API_URL}/api/sessions/{session_id}/chat",
        json={"text": text},
        headers=headers,
        timeout=httpx.Timeout(120, connect=10),
    ) as r:
        if r.status_code != 200:
            r.read()
            detail = r.json().get("detail", r.text) if r.content else r.reason_phrase
            yield "error", {"text": f"{r.status_code}: {detail}"}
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


def agent_caption(agent: str | None) -> None:
    if agent:
        st.caption(AGENT_LABELS.get(agent, agent))


# --- sidebar: user + sessions -----------------------------------------------------------

if "user_id" not in st.session_state:
    st.session_state.user_id = "dev-user"
if "session_id" not in st.session_state:
    st.session_state.session_id = None

with st.sidebar:
    st.header("Sessions")
    st.session_state.user_id = st.text_input("User ID (dev)", st.session_state.user_id)
    if st.button("➕ New session", use_container_width=True):
        st.session_state.session_id = api("POST", "/api/sessions", json={}).json()["id"]
        st.rerun()
    try:
        sessions = api("GET", "/api/sessions").json()
    except httpx.HTTPError as e:
        st.error(f"API unreachable at {API_URL}: {e}")
        st.stop()
    for s in sessions:
        label = s["title"] or "Untitled session"
        is_current = s["id"] == st.session_state.session_id
        if st.button(("▶ " if is_current else "") + label, key=s["id"], use_container_width=True):
            st.session_state.session_id = s["id"]
            st.rerun()
    if st.session_state.session_id and st.button("🗑 Delete this session", type="secondary"):
        api("DELETE", f"/api/sessions/{st.session_state.session_id}")
        st.session_state.session_id = None
        st.rerun()

# --- main: conversation -----------------------------------------------------------------

st.title("🩺 Medical Inquiry Assistant")
st.info(DISCLAIMER)

if not st.session_state.session_id:
    st.write("Create or pick a session on the left.")
    st.stop()

sid = st.session_state.session_id
resp = api("GET", f"/api/sessions/{sid}")
if resp.status_code == 404:
    st.session_state.session_id = None
    st.rerun()
for m in resp.json()["messages"]:
    with st.chat_message("user" if m["role"] == "user" else "assistant"):
        if m["role"] == "assistant":
            agent_caption(m.get("agent"))
        st.markdown(m["text"])

if prompt := st.chat_input("Describe your symptoms or ask a question…"):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        caption = st.empty()
        body = st.empty()
        body.markdown("_Thinking…_")
        text = ""
        for event, data in sse_events(prompt, sid):
            if event == "route":
                caption.caption(AGENT_LABELS.get(data["agent"], data["agent"]))
            elif event == "token":
                text += data["text"]
                body.markdown(text + "▌")
            elif event == "replace":
                text = data["text"]
                body.markdown(text)
            elif event == "error":
                text = data.get("text") or data.get("message", "error")
                body.error(text)
            elif event == "tool":
                caption.caption(f"🔧 {data['name']} ({data['status']})")
        if text:
            body.markdown(text)
    st.rerun()
