"""Helpers shared by the Streamlit pages: API calls, SSE parsing, icons, dates."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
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


# Streamlit reruns the whole script on every click, and each run used to re-read the
# sidebar data (sessions, record, documents, weight summary) and the page's own data: 4-5
# API calls before anything rendered. Reads of these paths are now cached per user for
# CACHE_TTL_S, and any write from this browser session (POST/PUT/PATCH/DELETE, a chat
# turn) bumps a version that invalidates them, so changes still show at once.
CACHE_TTL_S = 30
CACHED_PATHS = re.compile(
    r"^/api/(sessions(/[0-9a-f-]{36})?|documents|me|me/(record|weight|settings|episodes|"
    r"trackers|labs|preventive))$"
)


class _NotCached(Exception):
    def __init__(self, response: httpx.Response) -> None:
        self.response = response


@st.cache_data(ttl=CACHE_TTL_S, max_entries=2000, show_spinner=False)
def _cached_get(
    url: str,
    params: tuple[tuple[str, Any], ...],
    identity: str,
    version: int,
    _headers: dict[str, str],
) -> tuple[int, bytes, str]:
    r = httpx.get(url, params=dict(params), headers=_headers, timeout=30)
    if r.status_code != 200:
        raise _NotCached(r)  # errors are never cached
    return r.status_code, r.content, r.headers.get("content-type", "")


def _identity() -> str:
    """Cache key for this caller in this browser tab: a hash of who they are (so no token
    sits in the cache's keys) plus a per-tab id. The per-tab id matters: write counters
    start at 0 in every new tab, so without it a reload could be served another tab's
    pre-write copy for up to CACHE_TTL_S."""
    raw = st.session_state.get("id_token") or st.session_state.get("user_id", "")
    tab = st.session_state.setdefault("api_tab", uuid.uuid4().hex)
    return hashlib.sha256(f"{raw}\x00{tab}".encode()).hexdigest()[:24]


def changed() -> None:
    """Something was written: cached reads for this browser session are stale."""
    st.session_state["api_version"] = st.session_state.get("api_version", 0) + 1


def api(method: str, path: str, **kw: Any) -> httpx.Response:
    headers = auth_headers()
    timeout = kw.pop("timeout", 30)
    if method == "GET" and CACHED_PATHS.match(path) and set(kw) <= {"params"}:
        params = tuple(sorted((kw.get("params") or {}).items()))
        version = st.session_state.get("api_version", 0)
        try:
            status, content, ctype = _cached_get(
                f"{API_URL}{path}", params, _identity(), version, headers
            )
        except _NotCached as e:
            return e.response
        return httpx.Response(status, content=content, headers={"content-type": ctype})
    r = httpx.request(method, f"{API_URL}{path}", headers=headers, timeout=timeout, **kw)
    if method != "GET":
        changed()
    return r


def sse(path: str, body: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any]]]:
    changed()  # a turn writes the conversation (and maybe the record)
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
