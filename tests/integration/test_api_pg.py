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
from inquiry.llm.client import LLMError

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
    verifier = kw.pop("verifier", None)
    app = create_app(make_settings(**kw), llm=llm, verifier=verifier)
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


def record_rows(body: dict[str, Any]) -> list[tuple[str, str, str]]:
    return [
        (e["section"], e["text"], e["source"]) for sec in body["sections"] for e in sec["entries"]
    ]


async def test_consent_resume_and_health_record_end_to_end():
    """Save → consent prompt → chat blocked → resume → record API → next session → forget."""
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
        assert (await c.get("/api/me/record", headers=hdr)).json()["count"] == 0  # not yet

        # New messages are refused until the patient answers.
        r = await c.post(f"/api/sessions/{sid}/chat", json={"text": "hello"}, headers=hdr)
        assert r.status_code == 409

        r = await c.post(f"/api/sessions/{sid}/resume", json={"approved": True}, headers=hdr)
        assert r.status_code == 200
        resumed = parse_sse(r.text)
        await wait_idle(c)
        assert "".join(d["text"] for e, d in resumed if e == "token") == "Noted. How long?"
        assert resumed[-1][0] == "done"

        rec = (await c.get("/api/me/record", headers=hdr)).json()
        assert record_rows(rec) == [("allergies", "penicillin", "patient_confirmed")]
        entry_id = rec["sections"][3]["entries"][0]["id"]
        r = await c.post(f"/api/sessions/{sid}/resume", json={"approved": True}, headers=hdr)
        assert r.status_code == 409  # nothing pending any more

        # Another user can't see it.
        other = {"X-User-Id": user()}
        assert (await c.get("/api/me/record", headers=other)).json()["count"] == 0
        assert (await c.delete(f"/api/me/record/{entry_id}", headers=other)).status_code == 404

        # A brand-new session starts with the remembered fact.
        llm.route("inquiry").reply("inquiry", text_turn("Welcome back."))
        sid2 = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        await chat(c, sid2, "I have a headache", u)
        await wait_idle(c)
        first = llm.calls_for("inquiry")[-1]["contents"][0]["parts"][0]["text"]
        assert first.startswith("<patient_context>") and "penicillin" in first

        url = f"/api/me/record/{entry_id}"
        assert (await c.delete(url, headers=hdr)).status_code == 204
        assert (await c.delete(url, headers=hdr)).status_code == 404
        assert (await c.get("/api/me/record", headers=hdr)).json()["count"] == 0


async def test_health_record_page_api():
    """What the Health record page does: add, replace a one-value section, edit, validate,
    remove everything. Patient-typed entries reach the next conversation."""
    u, llm = user(), FakeLLM()
    hdr = {"X-User-Id": u}
    async with running_app(llm) as c:
        add = c.post
        r = await add(
            "/api/me/record", json={"section": "medications", "text": " metformin "}, headers=hdr
        )
        assert r.status_code == 201 and r.json()["text"] == "metformin"
        med = r.json()
        assert med["source"] == "patient_entered" and med["label"] == "Current medications"
        for text in ("30-39", "40-49"):
            r = await add(
                "/api/me/record", json={"section": "age_range", "text": text}, headers=hdr
            )
            assert r.status_code == 201 and r.json()["id"] == "age_range"
        r = await c.patch(
            f"/api/me/record/{med['id']}", json={"text": "metformin 500 mg"}, headers=hdr
        )
        assert r.status_code == 200 and r.json()["created_at"] == med["created_at"]

        rec = (await c.get("/api/me/record", headers=hdr)).json()
        assert [s["section"] for s in rec["sections"]][:3] == [
            "age_range",
            "sex",
            "pregnancy_status",
        ]
        assert rec["sections"][0]["single"] and not rec["sections"][3]["single"]
        assert record_rows(rec) == [
            ("age_range", "40-49", "patient_entered"),
            ("medications", "metformin 500 mg", "patient_entered"),
        ]

        for bad in (
            {"section": "favorite_color", "text": "green"},
            {"section": "notes", "text": "   "},
            {"section": "notes", "text": "x" * 301},
        ):
            assert (await add("/api/me/record", json=bad, headers=hdr)).status_code == 422
        r = await c.patch("/api/me/record/missing", json={"text": "x"}, headers=hdr)
        assert r.status_code == 404

        llm.route("inquiry").reply("inquiry", text_turn("Hello."))
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        await chat(c, sid, "hi", u)
        await wait_idle(c)
        first = llm.calls_for("inquiry")[-1]["contents"][0]["parts"][0]["text"]
        assert "Current medications: metformin 500 mg" in first and "Age range: 40-49" in first

        assert (await c.delete("/api/me/record", headers=hdr)).status_code == 204
        assert (await c.get("/api/me/record", headers=hdr)).json()["count"] == 0


async def wait_document(c: httpx.AsyncClient, doc_id: str, hdr: dict[str, str]) -> dict[str, Any]:
    for _ in range(50):
        body = (await c.get(f"/api/documents/{doc_id}", headers=hdr)).json()
        if body["status"] != "processing":
            return body
        await asyncio.sleep(0.05)
    raise AssertionError("document still processing")


async def test_report_upload_extraction_chat_and_cleanup():
    """Upload PDF → background extraction → attach to chat → Results Guide → delete."""
    from pdfgen import CBC_REPORT, make_pdf
    from test_documents import CBC_EXTRACTION

    u = user()
    hdr = {"X-User-Id": u}
    llm = FakeLLM()
    llm.extractions.append(CBC_EXTRACTION)
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        pdf = make_pdf(CBC_REPORT)
        r = await c.post(
            "/api/documents",
            headers=hdr,
            data={"session_id": sid},
            files={"file": ("CBC results.pdf", pdf, "application/pdf")},
        )
        assert r.status_code == 202, r.text
        doc = r.json()
        assert doc["status"] == "processing" and doc["pages"] == 2
        ready = await wait_document(c, doc["id"], hdr)
        assert ready["status"] == "ready"
        assert ready["extraction"]["lab_results"][0]["flag"] == "high"
        assert llm.uploads[0]["display_name"] == f"report-{doc['id']}"

        # Other users can't see it, attach it, or delete it.
        other = {"X-User-Id": user()}
        assert (await c.get(f"/api/documents/{doc['id']}", headers=other)).status_code == 404
        osid = (await c.post("/api/sessions", json={}, headers=other)).json()["id"]
        r = await c.post(
            f"/api/sessions/{osid}/chat",
            headers=other,
            json={"text": "explain", "attachments": [doc["id"]]},
        )
        assert r.status_code == 404

        llm.reply(
            "report",
            call_turn("get_report", {"document_id": doc["id"]}),
            text_turn("WBC is 11.8 (p. 1), above the range."),
        )
        r = await c.post(
            f"/api/sessions/{sid}/chat",
            headers=hdr,
            json={"text": "Please explain my report.", "attachments": [doc["id"]]},
        )
        events = parse_sse(r.text)
        await wait_idle(c)
        assert (
            "route",
            {"agent": "report", "risk_level": "unknown", "reason": "attachment"},
        ) in events
        got = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()
        assert got["messages"][0]["attachments"] == [
            {"id": doc["id"], "filename": "CBC results.pdf"}
        ]
        assert got["messages"][-1]["text"].startswith("WBC is 11.8")

        # Deleting the session removes the document, its upload and its extraction.
        assert (await c.delete(f"/api/sessions/{sid}", headers=hdr)).status_code == 204
        assert (await c.get(f"/api/documents/{doc['id']}", headers=hdr)).status_code == 404
        assert llm.deleted == ["files/f1"]
    with psycopg.connect(DB_URL) as conn:
        n = conn.execute("SELECT count(*) FROM documents WHERE id = %s", (doc["id"],)).fetchone()
        assert n is not None and n[0] == 0


async def test_upload_validation_and_unready_attachments():
    from pdfgen import make_pdf

    u = user()
    hdr = {"X-User-Id": u}
    llm = FakeLLM()
    llm.extractions.append(LLMError("config", "no key"))
    async with running_app(llm) as c:
        r = await c.post(
            "/api/documents", headers=hdr, files={"file": ("x.png", b"\x89PNG....", "image/png")}
        )
        assert r.status_code == 415
        r = await c.post(
            "/api/documents",
            headers=hdr,
            files={"file": ("big.pdf", make_pdf([["x"]] * 31), "application/pdf")},
        )
        assert r.status_code == 413
        r = await c.post(
            "/api/documents",
            headers=hdr,
            files={"file": ("a.pdf", make_pdf([["x"]]), "application/pdf")},
        )
        failed = await wait_document(c, r.json()["id"], hdr)
        assert failed["status"] == "failed" and "isn't configured" in failed["error"]
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        r = await c.post(
            f"/api/sessions/{sid}/chat",
            headers=hdr,
            json={"text": "explain", "attachments": [failed["id"]]},
        )
        assert r.status_code == 409
        assert (await c.delete(f"/api/documents/{failed['id']}", headers=hdr)).status_code == 204


async def test_weight_plan_api_end_to_end():
    """Setup with safety checks, weight, food (estimated / typed / not food / model down),
    exercise from MET at the logged weight, the day's balance, a 30-day trend, delete."""
    from datetime import date, timedelta

    u, llm = user(), FakeLLM()
    hdr = {"X-User-Id": u}
    today = date.today()
    day = today.isoformat()
    plan = {
        "height_cm": 165,
        "birth_year": today.year - 44,
        "sex": "female",
        "activity": "light",
        "goal_kg": 62,
        "pace_kg_week": 0.5,
        "units": "imperial",
        "screening_ok": True,
    }
    async with running_app(llm) as c:
        assert (await c.get("/api/me/weight", headers=hdr)).json()["plan"] is None
        for bad in ({"screening_ok": False}, {"goal_kg": 45}, {"birth_year": today.year - 15}):
            r = await c.put("/api/me/weight/plan", json=plan | bad, headers=hdr)
            assert r.status_code == 422, bad
        assert (await c.put("/api/me/weight/plan", json=plan, headers=hdr)).status_code == 200

        # Exercise needs a weight first (its calories depend on it).
        r = await c.post(f"/api/me/weight/days/{day}/exercise", json={"text": "walk"}, headers=hdr)
        assert r.status_code == 409
        r = await c.put(f"/api/me/weight/days/{day}/weight", json={"weight_kg": 70}, headers=hdr)
        assert r.status_code == 204
        yesterday = (today - timedelta(days=1)).isoformat()
        await c.put(
            f"/api/me/weight/days/{yesterday}/weight", json={"weight_kg": 70.4}, headers=hdr
        )

        llm.estimates.append(
            {
                "is_food": True,
                "items": [
                    {"name": "Eggs", "portion": "2 large", "kcal": 156},
                    {"name": "Toast with butter", "portion": "1 slice", "kcal": 140},
                ],
                "confidence": "medium",
                "note": "",
            }
        )
        food = {"meal": "breakfast", "text": "2 eggs and toast with butter"}
        r = await c.post(f"/api/me/weight/days/{day}/food", json=food, headers=hdr)
        assert r.status_code == 201 and r.json()["kcal"] == 296
        assert "<meal>2 eggs and toast with butter</meal>" in str(llm.calls[-1]["contents"])
        typed = {"meal": "lunch", "text": "Chicken salad", "kcal": 520}
        r = await c.post(f"/api/me/weight/days/{day}/food", json=typed, headers=hdr)
        lunch = r.json()
        assert lunch["source"] == "entered" and len(llm.calls) == 1  # no model call
        llm.estimates.append({"is_food": False, "items": [], "confidence": "low", "note": ""})
        r = await c.post(
            f"/api/me/weight/days/{day}/food", json={"meal": "snack", "text": "my car"}, headers=hdr
        )
        assert r.status_code == 422
        llm.estimates.append(LLMError("unavailable", "503"))
        r = await c.post(
            f"/api/me/weight/days/{day}/food", json={"meal": "snack", "text": "apple"}, headers=hdr
        )
        assert r.status_code == 503 and "Enter the calories yourself" in r.json()["detail"]

        llm.estimates.append(
            {
                "is_exercise": True,
                "activity": "Brisk walking",
                "minutes": 30,
                "met": 4.3,
                "note": "",
            }
        )
        r = await c.post(
            f"/api/me/weight/days/{day}/exercise", json={"text": "30 min brisk walk"}, headers=hdr
        )
        assert r.json()["kcal"] == 121  # (4.3 - 1) x 3.5 x 70 / 200 x 30

        r = await c.patch(f"/api/me/weight/entries/{lunch['id']}", json={"kcal": 480}, headers=hdr)
        assert r.json()["kcal"] == 480

        body = (await c.get("/api/me/weight", headers=hdr)).json()
        d = body["day"]
        assert d["eaten"] == 296 + 480 and d["exercised"] == 121
        assert d["maintenance"] == 1857 and d["burnt"] == 1857 + 121
        assert d["balance"] == 776 - 1978 and d["target"] == 1307
        assert len(body["trend"]) == 30 and body["trend"][-2]["weight_kg"] == 70.4
        assert body["change_7d_kg"] is None  # nothing logged a week ago
        assert body["min_goal_kg"] == 50.4

        other = {"X-User-Id": user()}
        r = await c.delete(f"/api/me/weight/entries/{lunch['id']}", headers=other)
        assert r.status_code == 404
        assert (await c.delete("/api/me/weight", headers=hdr)).status_code == 204
        body = (await c.get("/api/me/weight", headers=hdr)).json()
        assert body["plan"] is None and body["day"]["food"] == [] and body["latest_weight"] is None


async def wait_quiet(client: httpx.AsyncClient) -> None:
    """Like wait_idle, but also waits for background work a finishing turn starts."""
    runs = client.app.state.deps.runs  # type: ignore[attr-defined]
    for _ in range(50):
        if not runs:
            return
        await asyncio.wait(set(runs), timeout=10)


async def test_regenerate_titles_and_past_conversation_summaries():
    """Regenerate replaces the last answer; after turns, the conversation gets an AI title
    (a rename wins) and, from four messages, a summary; deleting it deletes the summary."""
    u, llm = user(), FakeLLM()
    llm.configured = True  # turn on after-turn housekeeping
    hdr = {"X-User-Id": u}
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        r = await c.post(f"/api/sessions/{sid}/regenerate", headers=hdr)
        assert r.status_code == 409  # nothing to regenerate yet

        llm.route("inquiry").reply("inquiry", text_turn("How long have you had it?"))
        llm.summaries.append({"title": "Cough and sneezing"})
        await chat(c, sid, "I cough every day and sneeze", u)
        await wait_quiet(c)
        got = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()
        assert got["session"]["title"] == "Cough and sneezing"
        assert (await c.get("/api/me/episodes", headers=hdr)).json() == []  # 2 messages: too early

        llm.route("inquiry").reply("inquiry", text_turn("Old answer"))
        llm.summaries.append(
            {
                "summary": "Two-week daily cough with sneezing; asked about duration.",
                "topic": "Cough",
            }
        )
        await chat(c, sid, "Two weeks", u)
        await wait_quiet(c)
        episodes = (await c.get("/api/me/episodes", headers=hdr)).json()
        assert [(e["session_id"], e["topic"], e["message_count"]) for e in episodes] == [
            (sid, "Cough", 4)
        ]

        llm.route("inquiry").reply("inquiry", text_turn("New answer"))
        r = await c.post(f"/api/sessions/{sid}/regenerate", headers=hdr)
        assert r.status_code == 200
        assert "".join(d["text"] for e, d in parse_sse(r.text) if e == "token") == "New answer"
        await wait_quiet(c)
        msgs = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()["messages"]
        assert [m["text"] for m in msgs] == [
            "I cough every day and sneeze",
            "How long have you had it?",
            "Two weeks",
            "New answer",
        ]

        # A rename always wins over a later AI title.
        sid2 = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").reply("inquiry", text_turn("Noted."))
        await c.patch(f"/api/sessions/{sid2}", json={"title": "My knee"}, headers=hdr)
        titles_before = len(llm.calls_for("title"))
        await chat(c, sid2, "my knee hurts", u)
        await wait_quiet(c)
        got = (await c.get(f"/api/sessions/{sid2}", headers=hdr)).json()
        assert got["session"]["title"] == "My knee"
        assert len(llm.calls_for("title")) == titles_before  # no title call at all

        # A new conversation starts with the summary; deleting the old one forgets it.
        llm.route("inquiry").reply("inquiry", text_turn("Hello again."))
        llm.summaries.append({"title": ""})  # greeting only: keep the default title
        sid3 = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        await chat(c, sid3, "hi", u)
        await wait_quiet(c)
        first = llm.calls_for("inquiry")[-1]["contents"][0]["parts"][0]["text"]
        assert "Recent conversations" in first and "Two-week daily cough" in first
        assert (await c.get(f"/api/sessions/{sid3}", headers=hdr)).json()["session"][
            "title"
        ] == "hi"
        assert (await c.delete(f"/api/sessions/{sid}", headers=hdr)).status_code == 204
        assert (await c.get("/api/me/episodes", headers=hdr)).json() == []


async def test_a_missed_summary_is_caught_up_after_the_next_turn():
    u, llm = user(), FakeLLM()
    llm.configured = True
    hdr = {"X-User-Id": u}
    async with running_app(llm) as c:
        a = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").route("inquiry")
        llm.reply("inquiry", text_turn("How long?"), text_turn("See a doctor if it lasts."))
        llm.summaries.extend([{"title": "Knee pain"}, LLMError("bad_request", "400")])
        await chat(c, a, "my knee hurts", u)
        await wait_quiet(c)
        await chat(c, a, "a week", u)  # the summary call fails here
        await wait_quiet(c)
        assert (await c.get("/api/me/episodes", headers=hdr)).json() == []

        b = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").reply("inquiry", text_turn("How high is the fever?"))
        llm.summaries.extend(
            [{"title": "Fever"}, {"summary": "Week-long knee pain.", "topic": "Knee pain"}]
        )
        await chat(c, b, "I have a fever", u)
        await wait_quiet(c)
        episodes = (await c.get("/api/me/episodes", headers=hdr)).json()
        assert [(e["session_id"], e["topic"]) for e in episodes] == [(a, "Knee pain")]


async def test_rate_limits_answer_429_with_retry_after():
    from datetime import date

    u, llm = user(), FakeLLM()
    hdr = {"X-User-Id": u}
    async with running_app(llm, rate_turns_per_min=2, rate_estimates_per_day=1) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        for text in ("one", "two"):
            llm.route("general").reply("general", text_turn("ok"))
            await chat(c, sid, text, u)
            await wait_idle(c)
        r = await c.post(f"/api/sessions/{sid}/chat", json={"text": "three"}, headers=hdr)
        assert r.status_code == 429 and 1 <= int(r.headers["Retry-After"]) <= 61
        assert "try again in" in r.json()["detail"]
        r = await c.post(f"/api/sessions/{sid}/regenerate", headers=hdr)
        assert r.status_code == 429  # regenerate counts as a turn too
        other = {"X-User-Id": user()}  # limits are per user
        sid2 = (await c.post("/api/sessions", json={}, headers=other)).json()["id"]
        llm.route("general").reply("general", text_turn("ok"))
        assert (
            await c.post(f"/api/sessions/{sid2}/chat", json={"text": "hi"}, headers=other)
        ).status_code == 200
        await wait_idle(c)

        day = date.today().isoformat()
        food = {"meal": "lunch", "text": "salad", "kcal": 300}
        assert (
            await c.post(f"/api/me/weight/days/{day}/food", json=food, headers=hdr)
        ).status_code == 201
        r = await c.post(f"/api/me/weight/days/{day}/food", json=food, headers=hdr)
        assert r.status_code == 429 and int(r.headers["Retry-After"]) > 120  # daily window
        await c.delete("/api/me/weight", headers=hdr)


async def test_patients_can_turn_conversation_memory_off():
    u, llm = user(), FakeLLM()
    llm.configured = True
    hdr = {"X-User-Id": u}
    async with running_app(llm) as c:
        assert (await c.get("/api/me/settings", headers=hdr)).json() == {
            "conversation_memory": True
        }
        a = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").route("inquiry")
        llm.reply("inquiry", text_turn("How long?"), text_turn("Rest it."))
        llm.summaries.extend([{"title": "Knee pain"}, {"summary": "Knee pain.", "topic": "Knee"}])
        await chat(c, a, "my knee hurts", u)
        await wait_quiet(c)
        await chat(c, a, "a week", u)
        await wait_quiet(c)
        assert len((await c.get("/api/me/episodes", headers=hdr)).json()) == 1

        r = await c.put("/api/me/settings", json={"conversation_memory": False}, headers=hdr)
        assert r.json() == {"conversation_memory": False, "summaries_deleted": 1}
        assert (await c.get("/api/me/episodes", headers=hdr)).json() == []

        # With memory off: titles still happen, summaries don't (no episode call at all).
        b = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").route("inquiry")
        llm.reply("inquiry", text_turn("Since when?"), text_turn("See a doctor."))
        llm.summaries.append({"title": "Headache"})
        await chat(c, b, "headache", u)
        await wait_quiet(c)
        await chat(c, b, "two days", u)
        await wait_quiet(c)
        assert (await c.get(f"/api/sessions/{b}", headers=hdr)).json()["session"][
            "title"
        ] == "Headache"
        assert llm.calls_for("episode") and len(llm.calls_for("episode")) == 1  # only the first
        assert (await c.get("/api/me/episodes", headers=hdr)).json() == []
        first = llm.calls_for("inquiry")[-2]["contents"][0]["parts"][0]["text"]
        assert "Recent conversations" not in first


async def test_only_signed_in_patients_get_in_when_auth_is_on():
    from test_auth import CLIENT, ISSUER, token, verifier

    llm = FakeLLM()
    opts = {"auth_mode": "oidc", "oidc_issuer": ISSUER, "oidc_client_id": CLIENT}
    async with running_app(llm, verifier=verifier, **opts) as c:
        assert (await c.get("/healthz")).json()["auth_mode"] == "oidc"
        assert (await c.get("/api/sessions")).status_code == 401
        assert (await c.get("/api/sessions", headers={"X-User-Id": "dev-user"})).status_code == 401
        me = {"Authorization": f"Bearer {token(sub=f'auth0|{uuid.uuid4().hex}')}"}
        other = {"Authorization": f"Bearer {token(sub=f'auth0|{uuid.uuid4().hex}')}"}
        sid = (await c.post("/api/sessions", json={}, headers=me)).json()["id"]
        assert [s["id"] for s in (await c.get("/api/sessions", headers=me)).json()] == [sid]
        assert (await c.get(f"/api/sessions/{sid}", headers=other)).status_code == 404
        owner = (await c.get(f"/api/sessions/{sid}", headers=me)).json()["session"]["user_id"]
        assert owner.startswith("u-") and "auth0" not in owner  # opaque id
        await c.delete(f"/api/sessions/{sid}", headers=me)


async def test_rating_replies_and_the_quality_page():
    u, llm = user(), FakeLLM()
    hdr = {"X-User-Id": u}
    admin = {"X-User-Id": "dev-user"}  # ADMIN_USERS default in dev mode
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").reply("inquiry", text_turn("How long have you had it?"))
        await chat(c, sid, "my knee hurts", u)
        await wait_idle(c)
        reply = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()["messages"][1]
        key = reply["key"]
        assert "rating" not in reply

        r = await c.post(
            f"/api/sessions/{sid}/feedback", json={"key": key, "rating": "up"}, headers=hdr
        )
        assert r.status_code == 200
        down = {"key": key, "rating": "down", "reason": "unclear", "comment": " too   vague "}
        await c.post(f"/api/sessions/{sid}/feedback", json=down, headers=hdr)  # change of mind
        got = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()["messages"][1]
        assert got["rating"] == "down"
        bad = {"key": "0123456789abcdef", "rating": "up"}
        assert (
            await c.post(f"/api/sessions/{sid}/feedback", json=bad, headers=hdr)
        ).status_code == 404
        other = {"X-User-Id": user()}
        r = await c.post(
            f"/api/sessions/{sid}/feedback", json={"key": key, "rating": "up"}, headers=other
        )
        assert r.status_code == 404  # not their conversation

        assert (await c.get("/api/me", headers=hdr)).json() == {"user_id": u, "is_admin": False}
        assert (await c.get("/api/admin/quality", headers=hdr)).status_code == 403
        q = (await c.get("/api/admin/quality?days=1", headers=admin)).json()
        mine = [r for r in q["recent_not_helpful"] if r["excerpt"] == "How long have you had it?"]
        assert mine and mine[0]["reason"] == "unclear" and mine[0]["comment"] == "too vague"
        assert any(r["agent"] == "inquiry" for r in q["by_agent"]) and q["rated"] >= 1

        assert (
            await c.delete(f"/api/sessions/{sid}/feedback/{key}", headers=hdr)
        ).status_code == 204
        assert (
            "rating" not in (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()["messages"][1]
        )
        await c.delete(f"/api/sessions/{sid}", headers=hdr)


async def test_summary_for_your_doctor():
    u, llm = user(), FakeLLM()
    hdr = {"X-User-Id": u}
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        r = await c.post(f"/api/sessions/{sid}/visit-summary", headers=hdr)
        assert r.status_code == 409  # nothing to summarize yet
        llm.route("inquiry").reply("inquiry", text_turn("How long?"))
        await chat(c, sid, "my knee hurts after running", u)
        await wait_idle(c)
        llm.summaries.append(
            {
                "reason_for_visit": "Knee pain after starting to run",
                "symptoms": [
                    {
                        "symptom": "Knee pain",
                        "since": "1 week",
                        "severity": "4/10",
                        "details": "worse on stairs",
                    }
                ],
                "history": "Began a week ago after starting to run.",
                "relevant_record": [],
                "test_results": [],
                "advice_given": "Primary care within a few days (AI guidance).",
                "questions_for_doctor": ["Is it safe to keep running?"],
            }
        )
        body = (await c.post(f"/api/sessions/{sid}/visit-summary", headers=hdr)).json()
        assert body["summary"]["symptoms"][0]["severity"] == "4/10"
        assert "Knee pain after starting to run" in body["html"]
        llm.summaries.append(LLMError("unavailable", "503"))
        r = await c.post(f"/api/sessions/{sid}/visit-summary", headers=hdr)
        assert r.status_code == 503 and "try again" in r.json()["detail"]
        other = {"X-User-Id": user()}
        assert (
            await c.post(f"/api/sessions/{sid}/visit-summary", headers=other)
        ).status_code == 404
        await c.delete(f"/api/sessions/{sid}", headers=hdr)


async def test_trackers_labs_and_preventive_api():
    import httpx as _httpx

    from inquiry import preventive
    from test_preventive import SAMPLE

    u = user()
    hdr = {"X-User-Id": u}
    today = __import__("datetime").date.today().isoformat()
    preventive.reset_state()
    preventive.set_http_client(
        _httpx.AsyncClient(
            transport=_httpx.MockTransport(lambda r: _httpx.Response(200, json=SAMPLE))
        )
    )
    try:
        async with running_app(FakeLLM()) as c:
            # Trackers: classified on the way in, range-filtered, caller-only.
            r = await c.post(
                "/api/me/trackers/bp",
                headers=hdr,
                json={
                    "day": today,
                    "time": "08:05",
                    "systolic": 184,
                    "diastolic": 104,
                    "pulse": 88,
                },
            )
            assert r.status_code == 201, r.text
            assert r.json()["level"]["tone"] == "urgent"
            bad = {"day": today, "systolic": 80, "diastolic": 90}
            assert (await c.post("/api/me/trackers/bp", headers=hdr, json=bad)).status_code == 422
            r = await c.post(
                "/api/me/trackers/glucose",
                headers=hdr,
                json={"day": today, "mg_dl": 64, "timing": "fasting"},
            )
            assert r.json()["level"]["label"] == "Low"
            await c.post(
                "/api/me/trackers/symptom",
                headers=hdr,
                json={"day": today, "symptom": "Headache", "severity": 7},
            )
            rows = (await c.get("/api/me/trackers", headers=hdr)).json()["readings"]
            assert [x["kind"] for x in rows] == ["bp", "glucose", "symptom"]
            other = {"X-User-Id": user()}
            assert (await c.get("/api/me/trackers", headers=other)).json()["readings"] == []
            rid = rows[2]["id"]
            assert (await c.delete(f"/api/me/trackers/{rid}", headers=other)).status_code == 404
            assert (await c.delete(f"/api/me/trackers/{rid}", headers=hdr)).status_code == 204

            # Lab results over time: no reports yet.
            assert (await c.get("/api/me/labs", headers=hdr)).json() == {"series": []}

            # Preventive care: profile → MyHealthfinder (mocked) → tick an item.
            assert (await c.get("/api/me/preventive", headers=hdr)).json()[
                "recommendations"
            ] is None
            body = {"age": 44, "sex": "female", "pregnant": False, "sexually_active": False,
                    "tobacco_use": False}  # fmt: skip
            got = (await c.put("/api/me/preventive/profile", headers=hdr, json=body)).json()
            assert got["recommendations"]["items"][0]["title"] == "Blood pressure screening"
            r = await c.put(
                "/api/me/preventive/items/533", headers=hdr, json={"done": True, "on": today}
            )
            assert r.json()["done"] == {"533": {"on": today, "note": ""}}
            assert (
                await c.put("/api/me/preventive/items/x;y", headers=hdr, json={"done": True})
            ).status_code == 404
            assert (await c.delete("/api/me/trackers", headers=hdr)).status_code == 204
            assert (await c.get("/api/me/trackers", headers=hdr)).json()["readings"] == []
            await c.request("DELETE", "/api/me", headers=hdr, json={"confirm": "DELETE"})
    finally:
        preventive.set_http_client(None)
        preventive.reset_state()


async def test_download_and_delete_everything():
    """Export holds every conversation, document and store namespace; delete removes them
    all (checkpoints, documents and their uploads, summaries, ratings) and only the caller's."""
    from pdfgen import CBC_REPORT, make_pdf
    from test_documents import CBC_EXTRACTION

    u, bystander = user(), user()
    hdr, other = {"X-User-Id": u}, {"X-User-Id": bystander}
    llm = FakeLLM()
    llm.extractions.append(CBC_EXTRACTION)
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers=hdr)).json()["id"]
        llm.route("inquiry").reply("inquiry", text_turn("How long has it hurt?"))
        await chat(c, sid, "My knee hurts", u)
        await wait_idle(c)
        await c.post(
            "/api/me/record", headers=hdr, json={"section": "allergies", "text": "Penicillin"}
        )
        await c.post(
            "/api/me/record", headers=other, json={"section": "allergies", "text": "Latex"}
        )
        today = __import__("datetime").date.today().isoformat()
        await c.post(
            "/api/me/trackers/bp",
            headers=hdr,
            json={"day": today, "systolic": 130, "diastolic": 85},
        )
        pdf = make_pdf(CBC_REPORT)
        doc = (
            await c.post(
                "/api/documents", headers=hdr, files={"file": ("cbc.pdf", pdf, "application/pdf")}
            )
        ).json()
        await wait_document(c, doc["id"], hdr)
        key = (await c.get(f"/api/sessions/{sid}", headers=hdr)).json()["messages"][-1]["key"]
        await c.post(
            f"/api/sessions/{sid}/feedback", headers=hdr, json={"key": key, "rating": "up"}
        )

        r = await c.get(f"/api/documents/{doc['id']}/file", headers=hdr)
        assert r.status_code == 200 and r.content == pdf
        assert "attachment" in r.headers["content-disposition"]
        assert (await c.get(f"/api/documents/{doc['id']}/file", headers=other)).status_code == 404

        r = await c.get("/api/me/export", headers=hdr)
        assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
        data = r.json()
        assert data["user_id"] == u
        assert data["conversations"][0]["messages"][0]["text"] == "My knee hurts"
        assert data["documents"][0]["download"] == f"/api/documents/{doc['id']}/file"
        assert data["ratings"][0]["rating"] == "up"
        assert {"profile", "vitals", "reports"} <= set(data["records"])
        assert data["records"]["profile"][0]["value"]["text"] == "Penicillin"
        assert "Latex" not in r.text

        assert (await c.request("DELETE", "/api/me", headers=hdr, json={})).status_code == 422
        r = await c.request("DELETE", "/api/me", headers=hdr, json={"confirm": "DELETE"})
        assert r.status_code == 200, r.text
        assert r.json()["conversations"] == 1 and r.json()["documents"] == 1
        assert llm.deleted == ["files/f1"]
        assert (await c.get("/api/sessions", headers=hdr)).json() == []
        assert (await c.get("/api/me/record", headers=hdr)).json()["count"] == 0
        assert (await c.get("/api/me/trackers", headers=hdr)).json()["readings"] == []
        empty = (await c.get("/api/me/export", headers=hdr)).json()
        assert empty["conversations"] == [] and empty["records"] == {} and empty["ratings"] == []
        assert (await c.get("/api/me/record", headers=other)).json()["count"] == 1
        snap = await c.app.state.deps.graph.aget_state({"configurable": {"thread_id": sid}})  # type: ignore[attr-defined]
        assert not snap.values
        await c.request("DELETE", "/api/me", headers=other, json={"confirm": "DELETE"})
    with psycopg.connect(DB_URL) as conn:
        row = conn.execute("SELECT count(*) FROM feedback WHERE user_id = %s", (u,)).fetchone()
        assert row is not None and row[0] == 0


async def test_turn_metrics_quota_and_the_admin_performance_view():
    from inquiry.db.model_usage import PgModelUsage

    u, admin = user(), user()
    llm = FakeLLM()
    async with running_app(llm, admin_users=admin) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
        llm.route("general").reply("general", text_turn("Hello!"))
        await chat(c, sid, "hi", u)
        await wait_idle(c)
        deps = c.app.state.deps  # type: ignore[attr-defined]
        usage: PgModelUsage = deps.model_usage
        model = f"it-model-{uuid.uuid4().hex[:6]}"
        usage.request(model)
        usage.limited(model, per_day=True, limit=20, retry_after_s=3600)
        await usage.drain()
        assert model in await usage.exhausted()
        assert (await c.get("/api/admin/performance", headers={"X-User-Id": u})).status_code == 403
        perf = (await c.get("/api/admin/performance", headers={"X-User-Id": admin})).json()
        general = next(a for a in perf["by_agent"] if a["agent"] == "general")
        assert general["turns"] >= 1 and general["p50_ms"] >= 0
        assert general["p50_first_token_ms"] is not None  # time to the first visible word
        with psycopg.connect(DB_URL) as conn:
            first, total = conn.execute(
                "SELECT first_token_ms, ms FROM turn_metrics WHERE session_id = %s", (sid,)
            ).fetchone() or (None, None)
        assert first is not None and total is not None and 0 <= first <= total
        row = next(q for q in perf["quota_today"] if q["model"] == model)
        assert row["requests"] == 1 and row["rate_limited"] == 1 and row["daily_limit"] == 20
        assert row["exhausted_until"] is not None
        await c.delete(f"/api/sessions/{sid}", headers={"X-User-Id": u})
    with psycopg.connect(DB_URL) as conn:
        n = conn.execute(
            "SELECT count(*) FROM turn_metrics WHERE session_id = %s", (sid,)
        ).fetchone()
        assert n is not None and n[0] == 0  # deleted with the session
        conn.execute("DELETE FROM model_usage WHERE model = %s", (model,))


async def test_inactive_conversations_are_pruned_to_their_latest_checkpoint():
    from inquiry.maintenance import prune_inactive

    u = user()
    llm = FakeLLM()
    async with running_app(llm) as c:
        sid = (await c.post("/api/sessions", json={}, headers={"X-User-Id": u})).json()["id"]
        for text in ("hi", "thanks"):
            llm.route("general").reply("general", text_turn(f"reply to {text}"))
            await chat(c, sid, text, u)
        await wait_idle(c)
        with psycopg.connect(DB_URL) as conn:
            before = conn.execute(
                "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (sid,)
            ).fetchone()
            conn.execute(
                "UPDATE sessions SET updated_at = now() - interval '40 days' WHERE id = %s", (sid,)
            )
        deps = c.app.state.deps  # type: ignore[attr-defined]
        assert await prune_inactive(deps.pool, deps.checkpointer, 30) >= 1
        with psycopg.connect(DB_URL) as conn:
            after = conn.execute(
                "SELECT count(*) FROM checkpoints WHERE thread_id = %s", (sid,)
            ).fetchone()
        assert before is not None and after is not None and before[0] > 5 and after[0] == 1
        got = (await c.get(f"/api/sessions/{sid}", headers={"X-User-Id": u})).json()
        assert [m["text"] for m in got["messages"]] == [
            "hi",
            "reply to hi",
            "thanks",
            "reply to thanks",
        ]
        assert await prune_inactive(deps.pool, deps.checkpointer, 30) == 0  # not again
        await c.delete(f"/api/sessions/{sid}", headers={"X-User-Id": u})
