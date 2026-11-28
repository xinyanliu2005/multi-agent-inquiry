"""Live checks against the real Gemini API. Opt-in: `uv run pytest -m live`.

These cover what the mocked tests cannot prove: that the real API accepts our history
exactly as stored (thought signatures, function call/response pairs) and that one shared
history can be sent under DIFFERENT system prompts (hub-and-spoke handoff). About 8 calls;
synthetic content only.
"""

from __future__ import annotations

import pytest

from inquiry.config import get_settings
from inquiry.graph.supervisor import ROUTER_PROMPT, RouteDecision
from inquiry.llm.client import GeminiClient
from inquiry.tools.handoff import HANDOFF

pytestmark = pytest.mark.live

S = get_settings()
if not S.gemini_api_key:
    pytest.skip("GEMINI_API_KEY not set", allow_module_level=True)

AGENT_A = "You are agent A. If the user asks about the weather, call the handoff tool."
AGENT_B = "You are agent B, a friendly general assistant. Answer briefly."


def user(text: str) -> dict:
    return {"role": "user", "parts": [{"text": text}]}


@pytest.fixture
async def llm():
    client = GeminiClient.from_settings(S)
    yield client
    await client.aclose()


async def test_router_structured_output(llm: GeminiClient):
    d = await llm.generate_json(
        label="live-router",
        model=S.model_for("supervisor"),
        system=ROUTER_PROMPT,
        contents=[user("<current_message>\n我头疼两天了\n</current_message>")],
        schema=RouteDecision,
        thinking=S.thinking_for("supervisor"),
    )
    assert d.agent == "inquiry"


async def test_function_call_roundtrip_and_cross_agent_history(llm: GeminiClient):
    tools = [HANDOFF.declaration()]
    history = [user("What's the weather like on Mars? Use the handoff tool.")]
    first = await llm.stream_turn(
        label="live-a",
        model=S.model_default,
        system=AGENT_A,
        tools=tools,
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert first.outcome == "ok", first
    calls = first.function_calls
    assert calls and calls[0]["name"] == "handoff"
    history.append(first.content)
    fr = {"name": "handoff", "response": {"output": "handed off"}}
    if calls[0].get("id"):
        fr["id"] = calls[0]["id"]
    history.append({"role": "user", "parts": [{"function_response": fr}]})

    # Same history, different system prompt (agent B): must not 400 on signatures.
    second = await llm.stream_turn(
        label="live-b",
        model=S.model_default,
        system=AGENT_B,
        tools=tools,
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert second.outcome == "ok", second
    history.append(second.content)

    # And a follow-up turn on the full transcript (implicit caching is informational).
    history.append(user("Thanks! One more short sentence about Mars, please."))
    third = await llm.stream_turn(
        label="live-b2",
        model=S.model_default,
        system=AGENT_B,
        tools=tools,
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert third.outcome == "ok", third
    print("usage turn 3:", third.usage)


async def test_history_with_undeclared_function_call_is_accepted(llm: GeminiClient):
    """Decides TOOL_DECLARATIONS: if this passes, "per_agent" is safe; if it 400s, keep
    "shared". Agent A calls save_patient_info; agent B declares only handoff."""
    from inquiry.tools.patient_info import SAVE_PATIENT_INFO

    history = [user("I'm allergic to penicillin. Please remember that using your tool.")]
    first = await llm.stream_turn(
        label="live-save",
        model=S.model_default,
        system="Call save_patient_info for stable facts the user states about themselves.",
        tools=[SAVE_PATIENT_INFO.declaration()],
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert first.function_calls, "model did not call save_patient_info; rerun"
    call = first.function_calls[0]
    history.append(first.content)
    fr = {"name": call["name"], "response": {"output": "saved"}}
    if call.get("id"):
        fr["id"] = call["id"]
    history.append({"role": "user", "parts": [{"function_response": fr}]})
    second = await llm.stream_turn(
        label="live-undeclared",
        model=S.model_default,
        system=AGENT_B,
        tools=[HANDOFF.declaration()],  # save_patient_info NOT declared here
        contents=history,
        thinking="low",
        on_text=lambda _: None,
    )
    assert second.outcome == "ok", "keep TOOL_DECLARATIONS=shared"


async def test_files_api_upload_and_report_extraction(llm: GeminiClient):
    """Real Files API upload + structured extraction of a SYNTHETIC CBC report."""
    from inquiry.documents.pipeline import EXTRACTION_PROMPT
    from inquiry.documents.schema import MedicalReport
    from pdfgen import CBC_REPORT, make_pdf

    uploaded = await llm.upload_file(
        data=make_pdf(CBC_REPORT), mime_type="application/pdf", display_name="live-test-cbc"
    )
    try:
        report = await llm.generate_json(
            label="live-extraction",
            model=S.model_for("extraction"),
            system=EXTRACTION_PROMPT,
            contents=[
                {"role": "user", "parts": [uploaded.part(), {"text": "Extract this report."}]}
            ],
            schema=MedicalReport,
            thinking=S.thinking_for("extraction"),
        )
    finally:
        await llm.delete_file(uploaded.name)
    flags = {r.name.lower(): r.flag for r in report.lab_results}
    assert report.is_medical_report
    assert any("white" in n and f == "high" for n, f in flags.items()), flags
    assert any("hemoglobin" in n and f == "low" for n, f in flags.items()), flags


async def test_recall_by_meaning_still_matches_the_calibrated_cutoff():
    """Guards MIN_SCORE (memory/episodes.py): related queries must clear it and rank the
    right summary first, unrelated ones must not. ~7 embedding calls, synthetic text."""
    from langgraph.store.memory import InMemoryStore

    from inquiry.llm.embeddings import GeminiEmbeddings, index_config
    from inquiry.memory.episodes import MIN_SCORE, EpisodeOut, save_episode
    from inquiry.memory.long_term import episodes_ns

    assert S.gemini_api_key is not None
    emb = GeminiEmbeddings(
        api_key=S.gemini_api_key.get_secret_value(), model=S.embedding_model, dims=S.embedding_dims
    )
    store = InMemoryStore(index=index_config(S, emb))  # type: ignore[arg-type]
    for key, topic, summary in [
        ("a", "Cholesterol result", "LDL cholesterol of 4.2 mmol/L reviewed; slightly high."),
        ("b", "Knee pain", "Right knee pain after running for a week, no swelling."),
        ("c", "Cough and sneezing", "Two-week cough with sneezing and watery eyes."),
    ]:
        ep = EpisodeOut(summary=summary, topic=topic)
        await save_episode(store, "u", key, ep, title=topic, agent="inquiry", message_count=4)
    for query, expected in [("blood fats test", "a"), ("my joint hurts after jogging", "b")]:
        top = (await store.asearch(episodes_ns("u"), query=query, limit=1))[0]
        assert top.key == expected and (top.score or 0) >= MIN_SCORE, (query, top.key, top.score)
    top = (await store.asearch(episodes_ns("u"), query="what time do you open", limit=1))[0]
    assert (top.score or 0) < MIN_SCORE, top.score


async def test_compacted_history_with_a_current_turn_tool_call_is_accepted(llm: GeminiClient):
    """Compaction (2026-11-28) drops whole earlier turns and starts the request with a
    synthetic user Content. The case that matters: the CURRENT turn holds a signed
    function call and its response, and must still validate after the cut."""
    from inquiry.llm.history import render_for_agent

    tools = [HANDOFF.declaration()]

    async def call(contents: list[dict], system: str, label: str):
        turn = await llm.stream_turn(
            label=label,
            model=S.model_default,
            system=system,
            tools=tools,
            contents=contents,
            thinking="low",
            on_text=lambda _: None,
        )
        assert turn.outcome == "ok", turn
        return turn

    def respond(turn_content: dict) -> dict:
        c = next(p["function_call"] for p in turn_content["parts"] if "function_call" in p)
        fr = {"name": c["name"], "response": {"output": "handed off"}}
        if c.get("id"):
            fr["id"] = c["id"]
        return {"role": "user", "parts": [{"function_response": fr}]}

    history = [user("What's the weather like on Mars? Use the handoff tool.")]
    a1 = await call(history, AGENT_A, "live-c1")
    assert a1.function_calls, "model did not hand off; rerun"
    history += [a1.content, respond(a1.content)]
    history.append((await call(history, AGENT_B, "live-c2")).content)
    start = len(history)
    history.append(user("And on Venus? Use the handoff tool again."))
    a2 = await call(history, AGENT_A, "live-c3")
    assert a2.function_calls, "model did not hand off; rerun"
    history += [a2.content, respond(a2.content)]

    window = {"start": start, "summary": "The user asked about the weather on Mars.", "turns": 1}
    compacted = render_for_agent(history, window)
    assert len(compacted) == 3 and compacted[1] == a2.content
    final = await call(compacted, AGENT_B, "live-c4")
    print("compacted request usage:", final.usage)
