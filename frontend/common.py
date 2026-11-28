"""Helpers shared by the Streamlit pages: API calls, SSE parsing, icons, dates."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import datetime
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
EMERGENCY_NUMBER = os.environ.get("EMERGENCY_NUMBER", "911")
DEV_DEFAULT_USER = os.environ.get("DEV_DEFAULT_USER", "dev-user")  # until real auth (Phase 6)


def auth_headers() -> dict[str, str]:
    """Signed in (Auth0): the ID token as a Bearer token. Otherwise the dev header."""
    if token := st.session_state.get("id_token"):
        return {"Authorization": f"Bearer {token}"}
    return {"X-User-Id": st.session_state.user_id}


def api(method: str, path: str, **kw: Any) -> httpx.Response:
    headers = auth_headers()
    timeout = kw.pop("timeout", 30)
    return httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=timeout, **kw)


def sse(path: str, body: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    headers = auth_headers()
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


def error_detail(r: httpx.Response, fallback: str) -> str:
    try:
        detail = r.json().get("detail")
    except ValueError:
        return fallback
    return detail if isinstance(detail, str) else fallback


def svg(paths: str) -> str:
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{paths}</svg>'


def short_date(iso: str | None) -> str:
    try:
        when = datetime.fromisoformat(iso or "")
    except ValueError:
        return ""
    return f"{when:%b} {when.day}"


def show_chat() -> None:
    st.query_params.pop("view", None)
    st.session_state.pop("editing", None)


def show_view(name: str) -> None:
    st.query_params["view"] = name
    st.session_state.pop("editing", None)


def flash() -> None:
    """Show the confirmation queued before the last rerun, if any."""
    if message := st.session_state.pop("flash", None):
        st.toast(message, icon=":material/check:")
