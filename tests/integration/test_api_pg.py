"""End-to-end API tests on real Postgres with a scripted LLM.

docker compose up -d db && uv run python -m inquiry.db.migrate
uv run pytest -m integration
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import psycopg
import pytest

from conftest import FakeLLM, call_turn, text_turn
from inquiry.api.main import create_app
from inquiry.config import Settings

pytestmark = pytest.mark.integration

DB_URL = os.environ.get("DATABASE_URL", "postgresql://inquiry:inquiry@localhost:5432/inquiry")


@pytest.fixture(scope="module", autouse=True)
def require_db() -> None:
    try:
        with psycopg.connect(DB_URL, connect_timeout=2) as conn:
            conn.execute("SELECT 1 FROM sessions LIMIT 1")
    except Exception as e:  # pragma: no cover - environment dependent
        pytest.skip(f"Postgres not available or not migrated: {e}")


def make_settings(**kw: Any) -> Settings:
    values = {
        "_env_file": None,
        "database_url": DB_URL,
        "gemini_api_key": None,
        "db_pool_min_size": 1,
        "db_pool_max_size": kw.pop("pool_max", 4),
        **kw,
    }
    return Settings(**values)


@asynccontextmanager
async def running_app(llm: FakeLLM, **kw: Any) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(make_settings(**kw), llm=llm)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
            client.app = app  # type: ignore[attr-defined]
            yield client


def parse_sse(raw: str) -> list[tuple[str, Any]]:
    events = []
    for block in raw.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln and not ln.startswith(":")]
        if not lines:
            continue
        event = next(ln[7:] for ln in lines if ln.startswith("event: "))
        data = json.loads("".join(ln[6:] for ln in lines if ln.startswith("data: ")))
        events.append((event, data))
    return events


async def chat(client: httpx.AsyncClient, sid: str, text: str, user: str) -> list[tuple[str, Any]]:
    r = await client.post(
        f"/api/sessions/{sid}/chat", json={"text": text}, headers={"X-User-Id": user}
    )
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    return parse_sse(r.text)


async def wait_idle(client: httpx.AsyncClient) -> None:
    runs = client.app.state.deps.runs  # type: ignore[attr-defined]
    if runs:
        await asyncio.wait(runs, timeout=10)


def user() -> str:
    return f"it-{uuid.uuid4().hex[:10]}"


async def test_healthz_reports_pool_stats():
    async with running_app(FakeLLM()) as c:
        body = (await c.get("/healthz")).json()
    assert body["status"] == "ok" and body["db"] == "ok"
    assert "pool_size" in body["pool"] and body["llm_configured"] is False


async def test_chat_turn_persists_and_survives_restart():
    u = user()
    llm = FakeLLM().route("inquiry").reply("inquiry", text_turn("请问持续多久了？"))
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
        events = await chat(c, sid, "我头疼", u)
        await wait_idle(c)
        kinds = [e for e, _ in events]
        assert kinds[0] == "start" and kinds[-1] == "done"
        assert ("route", {"agent": "inquiry", "risk_level": "medium", "reason": "test"}) in events
        assert "".join(d["text"] for e, d in events if e == "token") == "请问持续多久了？"
        sessions = (await c.get("/api/sessions", headers={"X-User-Id": u})).json()
        assert sessions[0]["title"] == "我头疼" and sessions[0]["last_agent"] == "inquiry"

    # New process: fresh pool, fresh compiled graph. State comes back from Postgres.
    llm2 = FakeLLM().route("inquiry").reply("inquiry", text_turn("建议神经内科就诊。"))
    async with running_app(llm2) as c:
        got = (await c.get(f"/api/sessions/{sid}", headers={"X-User-Id": u})).json()
        assert [m["text"] for m in got["messages"]] == ["我头疼", "请问持续多久了？"]
        await chat(c, sid, "两天了", u)
        await wait_idle(c)
        # The second process's model call saw the first process's history.
        contents = llm2.calls_for("inquiry")[0]["contents"]
        assert [m["role"] for m in contents] == ["user", "model", "user"]
        assert contents[1]["parts"][-1]["thought_signature"]  # signature survived Postgres
        checkpoints = (
            await c.get(f"/api/sessions/{sid}/checkpoints", headers={"X-User-Id": u})
        ).json()
        assert len(checkpoints) >= 6


async def test_ownership_is_enforced():
    owner, other = user(), user()
    async with running_app(FakeLLM()) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": owner})).json()["id"]
        for method, path in [("GET", ""), ("DELETE", ""), ("GET", "/checkpoints")]:
            r = await c.request(method, f"/api/sessions/{sid}{path}", headers={"X-User-Id": other})
            assert r.status_code == 404
        r = await c.post(
            f"/api/sessions/{sid}/chat", json={"text": "hi"}, headers={"X-User-Id": other}
        )
        assert r.status_code == 404


async def test_concurrent_turn_on_same_session_is_rejected():
    u = user()
    async with running_app(FakeLLM()) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
        repo = c.app.state.deps.sessions  # type: ignore[attr-defined]
        assert await repo.acquire_run(u, uuid.UUID(sid), 60)  # another turn holds the lease
        r = await c.post(f"/api/sessions/{sid}/chat", json={"text": "hi"}, headers={"X-User-Id": u})
        assert r.status_code == 409
        await repo.release_run(uuid.UUID(sid), last_agent=None, title_if_empty=None)


async def test_delete_removes_checkpoints_and_row():
    u = user()
    llm = FakeLLM().route("general").reply("general", text_turn("您好"))
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
        await chat(c, sid, "你好", u)
        await wait_idle(c)
        assert (await c.delete(f"/api/sessions/{sid}", headers={"X-User-Id": u})).status_code == 204
        assert (await c.get(f"/api/sessions/{sid}", headers={"X-User-Id": u})).status_code == 404
    with psycopg.connect(DB_URL) as conn:
        n = conn.execute("SELECT count(*) FROM checkpoints WHERE thread_id = %s", (sid,)).fetchone()
        assert n is not None and n[0] == 0


async def test_emergency_turn_end_to_end():
    u = user()
    llm = FakeLLM()
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
        events = await chat(c, sid, "我爸突然说话不清，嘴歪了", u)
    assert llm.calls == []
    route = next(d for e, d in events if e == "route")
    assert route["agent"] == "emergency" and route["category"] == "stroke"


async def test_many_concurrent_sessions_share_a_small_pool():
    """20 concurrent turns through a pool of max 3 connections: all succeed."""
    n = 20
    llm = FakeLLM()
    for _ in range(n):
        llm.route("general").reply("general", text_turn("您好"))
    async with running_app(llm, pool_max=3) as c:
        users = [user() for _ in range(n)]
        sids = [
            (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
            for u in users
        ]
        results = await asyncio.gather(
            *(chat(c, s, "你好", u) for s, u in zip(sids, users, strict=True))
        )
        await wait_idle(c)
        stats = c.app.state.deps.pool.get_stats()  # type: ignore[attr-defined]
    assert all(r[-1][0] == "done" for r in results)
    assert stats["pool_max"] == 3


async def test_consent_resume_and_profile_api_end_to_end():
    """Save → consent prompt → chat blocked → resume → profile API → next session → forget."""
    u = user()
    save = {"field": "allergies", "value": "penicillin", "evidence": "I'm allergic to penicillin"}
    llm = (
        FakeLLM()
        .route("inquiry")
        .reply("inquiry", call_turn("save_patient_info", save), text_turn("Noted. How long?"))
    )
    hdr = {"X-User-Id": u}
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        events = await chat(c, sid, "I have a cough and I'm allergic to penicillin", u)
        await wait_idle(c)
        interrupts = [d for e, d in events if e == "interrupt"]
        assert interrupts == [
            [
                {
                    "type": "confirm_save",
                    "field": "allergies",
                    "label": "Allergies",
                    "value": "penicillin",
                    "agent": "inquiry",
                    "call": "c1",
                }
            ]
        ]
        got = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()
        assert got["pending_interrupts"][0]["field"] == "allergies"
        assert (await c.get("/api/me/profile", headers=hdr)).json() == []  # not saved yet

        # New messages are refused until the patient answers.
        r = await c.post(f"/api/sessions/{sid}/chat", json={"text": "hello"}, headers=hdr)
        assert r.status_code == 409

        r = await c.post(f"/api/sessions/{sid}/resume", json={"approved": True}, headers=hdr)
        assert r.status_code == 200
        resumed = parse_sse(r.text)
        await wait_idle(c)
        assert "".join(d["text"] for e, d in resumed if e == "token") == "Noted. How long?"
        assert resumed[-1][0] == "done"

        profile = (await c.get("/api/me/profile", headers=hdr)).json()
        assert [(p["field"], p["label"], p["value"], p["source"]) for p in profile] == [
            ("allergies", "Allergies", "penicillin", "patient_confirmed")
        ]
        r = await c.post(f"/api/sessions/{sid}/resume", json={"approved": True}, headers=hdr)
        assert r.status_code == 409  # nothing pending any more

        # Another user can't see it.
        assert (await c.get("/api/me/profile", headers={"X-User-Id": user()})).json() == []

        # A brand-new session starts with the remembered fact.
        llm.route("inquiry").reply("inquiry", text_turn("Welcome back."))
        sid2 = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        await chat(c, sid2, "I have a headache", u)
        await wait_idle(c)
        first = llm.calls_for("inquiry")[-1]["contents"][0]["parts"][0]["text"]
        assert first.startswith("<patient_context>") and "penicillin" in first

        assert (await c.delete("/api/me/profile/allergies", headers=hdr)).status_code == 204
        assert (await c.delete("/api/me/profile/allergies", headers=hdr)).status_code == 404
        assert (await c.get("/api/me/profile", headers=hdr)).json() == []
