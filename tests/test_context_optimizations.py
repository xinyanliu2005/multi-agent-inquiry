"""Context and coordination optimizations (2026-11-28): route-then-compose with prefetch,
directed handoffs, parallel tool rounds, token telemetry, and compaction of long threads."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from conftest import FakeLLM, LLMError, call_turn, cfg, ctx, sig, text_turn
from inquiry.graph.builder import build_graph
from inquiry.graph.compose import compaction_start
from inquiry.llm.client import ModelTurn
from inquiry.llm.history import HistoryError, render_for_agent, render_for_ui
from inquiry.memory.long_term import add_entry, reports_ns


def sized(text: str, prompt_tokens: int) -> ModelTurn:
    """A text turn that reports how big its prompt was (drives compaction)."""
    turn = text_turn(text)
    return ModelTurn(
        turn.content,
        "STOP",
        "ok",
        "fake",
        usage={
            "prompt_token_count": prompt_tokens,
            "cached_content_token_count": prompt_tokens // 2,
            "candidates_token_count": 40,
        },
    )


async def say(graph: Any, text: str, user: str = "u1", **extra: Any) -> dict[str, Any]:
    payload = {"turn_input": {"text": text, "attachments": [], **extra}}
    return await graph.ainvoke(payload, cfg("s1"), context=ctx(user=user))


# --- route, then compose ---------------------------------------------------------------


async def test_the_router_sees_the_staged_message_and_compose_appends_it_once(
    graph, fake_llm: FakeLLM
):
    fake_llm.route("knowledge").reply(
        "knowledge",
        call_turn("search_medlineplus", {"query": "asthma"}),
        text_turn("Asthma is ..."),
    )
    with pytest.MonkeyPatch.context() as mp:
        from inquiry.tools import medlineplus

        async def fake_search(query: str) -> list[dict[str, str]]:
            return []

        mp.setattr(medlineplus, "search", fake_search)
        state = await say(graph, "what is asthma?")
    (router,) = fake_llm.calls_for("supervisor")
    assert (
        "<current_message>\nwhat is asthma?\n</current_message>"
        in router["contents"][0]["parts"][0]["text"]
    )
    users = [
        m
        for m, meta in zip(state["messages"], state["message_meta"], strict=True)
        if meta["kind"] == "user"
    ]
    assert len(users) == 1  # appended once, after routing
    first, text = users[0]["parts"]
    assert first["text"].startswith("<patient_context>\nHealth record: the patient hasn't")
    assert text == {"text": "what is asthma?"}
    assert state["pending_turn"] is None and state["prefetched"] is None


async def test_red_flags_still_run_before_anything_on_the_staged_message(graph, fake_llm):
    state = await say(graph, "I have crushing chest pain right now")
    assert state["route"]["agent"] == "emergency" and fake_llm.calls == []
    assert state["message_meta"][0] == {
        "agent": None,
        "kind": "user",
        "text": "I have crushing chest pain right now",
    }
    assert state["message_meta"][1]["kind"] == "emergency"


async def test_attached_reports_are_prefetched_for_the_results_guide(
    graph, fake_llm: FakeLLM, store
):
    await store.aput(
        reports_ns("u1"),
        "doc-1",
        {
            "document_id": "doc-1",
            "filename": "cbc.pdf",
            "extraction": {"report_type": "CBC", "summary": "WBC <high>"},
        },
    )
    fake_llm.reply("report", text_turn("Your WBC is a little high (p. 1)."))
    payload = {
        "turn_input": {
            "text": "explain please",
            "attachments": [{"id": "doc-1", "filename": "cbc.pdf", "pages": 1}],
        }
    }
    state = await graph.ainvoke(payload, cfg("s1"), context=ctx())
    parts = state["messages"][0]["parts"][1:]  # after <patient_context>
    assert parts[0]["text"].startswith("<attached_documents>")
    assert (
        parts[1]["text"].startswith("<attached_reports>")
        and '"report_type": "CBC"' in parts[1]["text"]
    )
    assert "WBC ‹high›" in parts[1]["text"]  # can't close our tags
    assert parts[2] == {"text": "explain please"}
    assert len(fake_llm.calls_for("report")) == 1  # explained in one call, no get_report trip
    assert state["message_meta"][0]["attachments"] == [{"id": "doc-1", "filename": "cbc.pdf"}]


# --- directed handoffs -----------------------------------------------------------------


async def test_a_handoff_without_a_target_still_asks_the_router(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").route("general")
    fake_llm.reply("inquiry", call_turn("handoff", {"reason": "service question"}))
    fake_llm.reply("general", text_turn("We're open 8-5."))
    state = await say(graph, "when are you open")
    assert len(fake_llm.calls_for("supervisor")) == 2
    assert state["route"]["agent"] == "general"


async def test_a_handoff_never_targets_the_agent_that_handed_off(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").route("knowledge")
    fake_llm.reply("inquiry", call_turn("handoff", {"reason": "x", "to": "inquiry"}))
    fake_llm.reply("knowledge", text_turn("..."))
    state = await say(graph, "tell me about flu shots")
    assert len(fake_llm.calls_for("supervisor")) == 2  # fell back to the router
    assert state["route"]["agent"] == "knowledge"


# --- parallel tool rounds --------------------------------------------------------------


async def test_a_round_of_calls_runs_concurrently_and_answers_in_order(
    graph, fake_llm: FakeLLM, monkeypatch
):
    from inquiry.tools import health_record, trackers

    async def slow_entries(store: Any, user: str) -> list[Any]:
        await asyncio.sleep(0.3)
        return []

    async def slow_readings(*args: Any, **kw: Any) -> list[Any]:
        await asyncio.sleep(0.3)
        return []

    monkeypatch.setattr(health_record, "list_entries", slow_entries)
    monkeypatch.setattr(trackers, "readings_between", slow_readings)
    both = ModelTurn(
        {
            "role": "model",
            "parts": [  # Gemini signs only the first parallel call
                {
                    "function_call": {"id": "a", "name": "get_tracker_log", "args": {}},
                    "thought_signature": sig(),
                },
                {"function_call": {"id": "b", "name": "get_health_record", "args": {}}},
            ],
        },
        "STOP",
        "ok",
        "fake",
    )
    fake_llm.route("inquiry").reply("inquiry", both, text_turn("Thanks."))
    started = time.perf_counter()
    state = await say(graph, "my head hurts")
    assert time.perf_counter() - started < 0.55  # sequentially it would take 0.6 s
    responses = [p["function_response"] for p in state["messages"][2]["parts"]]
    assert [r["id"] for r in responses] == ["a", "b"]  # the calls' order, not completion order
    assert responses[0]["response"]["output"].startswith("No tracker readings")
    assert responses[1]["response"]["output"].startswith("The patient's health record is empty")


# --- token telemetry -------------------------------------------------------------------


async def test_each_reply_records_its_token_usage(graph, fake_llm: FakeLLM):
    fake_llm.route("general").reply("general", sized("Hello!", 3100))
    state = await say(graph, "hi")
    assert state["message_meta"][-1]["usage"] == {
        "prompt": 3100,
        "cached": 1550,
        "out": 40,
        "model": "fake",
    }
    assert state["last_prompt_tokens"] == 3100
    sent = fake_llm.calls_for("general")[0]["contents"]
    assert all("usage" not in str(m) for m in sent)  # meta never reaches the model


# --- compaction ------------------------------------------------------------------------


def test_compaction_keeps_the_last_turns_and_never_cuts_the_first():
    meta = [
        {"kind": k} for k in ["user", "model", "user", "model", "tool", "model", "user", "model"]
    ]
    assert compaction_start(meta, keep=3) == 2  # keep turns at 2 and 6, plus the new one
    assert compaction_start(meta, keep=4) is None  # only 3 patient turns so far
    assert compaction_start(meta[:2], keep=2) is None  # would cut at message 0


def test_render_with_a_window_carries_the_patient_context_and_keeps_signed_turns():
    messages = [
        {
            "role": "user",
            "parts": [
                {"text": "<patient_context>\nAllergies: penicillin\n</patient_context>"},
                {"text": "knee pain"},
            ],
        },
        {"role": "model", "parts": [{"text": "How long?"}]},
        {"role": "user", "parts": [{"text": "two weeks"}]},
        {
            "role": "model",
            "parts": [
                {
                    "function_call": {"name": "get_health_record", "args": {}},
                    "thought_signature": "c2ln",
                }
            ],
        },
        {
            "role": "user",
            "parts": [
                {"function_response": {"name": "get_health_record", "response": {"output": "x"}}}
            ],
        },
        {"role": "model", "parts": [{"text": "See a doctor."}]},
    ]
    window = {"start": 2, "summary": "Knee pain <2 weeks>", "turns": 1}
    sent = render_for_agent(messages, window)
    assert sent[0]["role"] == "user"
    assert sent[0]["parts"][0] == messages[0]["parts"][0]  # long-term context kept
    assert sent[0]["parts"][1]["text"].startswith("<conversation_summary>")
    assert "Knee pain ‹2 weeks›" in sent[0]["parts"][1]["text"]
    assert sent[0]["parts"][2:] == messages[2]["parts"]
    assert sent[1:] == messages[3:]  # later turns byte-identical, signatures included
    assert render_for_agent(messages, window) == sent  # deterministic: a stable prefix
    with pytest.raises(HistoryError):
        render_for_agent(messages, {"start": 3, "summary": "", "turns": 0})  # a model turn


def compacting_graph(fake_llm: FakeLLM, settings: Any, store: Any, **changes: Any) -> Any:
    tuned = settings.model_copy(
        update={"context_compact_tokens": 10000, "context_keep_turns": 3, **changes}
    )
    return build_graph(fake_llm, tuned).compile(checkpointer=InMemorySaver(), store=store)


async def test_a_long_thread_is_compacted_and_its_prefix_stays_stable(
    fake_llm: FakeLLM, settings, store
):
    await add_entry(store, "u1", "allergies", "Penicillin", source="patient_entered")
    graph = compacting_graph(fake_llm, settings, store)
    for n in range(4):  # the 4th reply reports a prompt above the 10k budget
        fake_llm.route("inquiry").reply(
            "inquiry", sized(f"Question {n}?", 15000 if n == 3 else 6000)
        )
        await say(graph, f"symptom detail {n}")
    assert [c["label"] for c in fake_llm.calls if c["label"] == "compaction"] == []
    fake_llm.texts.append("Concerns: knee pain for two weeks. Allergy: penicillin.")
    fake_llm.route("inquiry").reply("inquiry", sized("Thanks, noted.", 7000))
    state = await say(graph, "symptom detail 4")
    (summary_call,) = fake_llm.calls_for("compaction")
    folded = summary_call["contents"][0]["parts"][0]["text"]
    assert "symptom detail 0" in folded and "symptom detail 1" in folded
    assert "symptom detail 2" not in folded  # kept verbatim
    window = state["window"]
    assert window["turns"] == 2 and window["start"] == 4
    sent = fake_llm.calls_for("inquiry")[-1]["contents"]
    assert sent[0]["parts"][0]["text"].startswith("<patient_context>")
    assert "Concerns: knee pain" in sent[0]["parts"][1]["text"]
    assert sent[0]["parts"][2] == {"text": "symptom detail 2"}
    assert sent[1:] == state["messages"][5:-1]
    assert len(sent) == len(state["messages"]) - 4 - 1  # 4 messages folded, 1 reply new
    # Below the budget again: no new compaction, and the next request extends the same
    # prefix byte-for-byte (cacheable).
    fake_llm.route("inquiry").reply("inquiry", sized("And then?", 8000))
    await say(graph, "symptom detail 5")
    assert len(fake_llm.calls_for("compaction")) == 1
    nxt = fake_llm.calls_for("inquiry")[-1]["contents"]
    assert nxt[: len(sent)] == sent
    # The UI and the checkpoint still hold every message (append-only).
    assert len(render_for_ui(state["messages"], state["message_meta"])) == 10


async def test_a_failed_compaction_sends_the_whole_thread(fake_llm: FakeLLM, settings, store):
    graph = compacting_graph(fake_llm, settings, store)
    for n in range(3):
        fake_llm.route("inquiry").reply("inquiry", sized(f"Q{n}?", 12000))
        await say(graph, f"detail {n}")
    fake_llm.texts.append(LLMError("unavailable", "503"))
    fake_llm.route("inquiry").reply("inquiry", sized("OK.", 12000))
    state = await say(graph, "detail 3")
    assert state.get("window") is None
    assert len(fake_llm.calls_for("inquiry")[-1]["contents"]) == len(state["messages"]) - 1


async def test_compaction_can_be_switched_off(fake_llm: FakeLLM, settings, store):
    graph = compacting_graph(fake_llm, settings, store, context_compact_tokens=0)
    for n in range(5):
        fake_llm.route("inquiry").reply("inquiry", sized(f"Q{n}?", 50000))
        await say(graph, f"detail {n}")
    assert fake_llm.calls_for("compaction") == []


# --- the Librarian's search, run before its first call ----------------------------------

RESULTS = [
    {
        "title": "Statins",
        "url": "https://medlineplus.gov/statins.html",
        "source": "NLM",
        "summary": "...",
    }
]


async def test_router_search_terms_are_searched_before_the_librarian_answers(
    graph, fake_llm: FakeLLM, monkeypatch
):
    from inquiry.tools import medlineplus

    searched: list[str] = []

    async def fake_search(query: str) -> list[dict[str, str]]:
        searched.append(query)
        return RESULTS

    monkeypatch.setattr(medlineplus, "search", fake_search)
    fake_llm.routes.append(
        {
            "agent": "knowledge",
            "risk_level": "low",
            "reason": "q",
            "search_terms": "statins  side effects",
        }
    )
    fake_llm.reply(
        "knowledge",
        text_turn("Statins lower LDL. Sources: [Statins](https://medlineplus.gov/statins.html)"),
    )
    state = await say(graph, "how do statins work?")
    assert searched == ["statins side effects"]
    part = state["messages"][0]["parts"][-2]["text"]
    assert part.startswith('<medlineplus_results terms="statins side effects">')
    assert "https://medlineplus.gov/statins.html" in part
    (only,) = fake_llm.calls_for("knowledge")  # answered in one call: no forced search
    # ...and no repeat search either: the first call may answer or use any other tool.
    assert only["tool_mode"] == "VALIDATED" and state["prefetched"] == "knowledge"
    declared = [t["name"] for t in only["tools"]]
    assert set(only["allowed_tools"]) == set(declared) - {
        "search_medlineplus",
        "search_past_conversations",
    }
    assert state["route"]["search_terms"] == "statins side effects"


@pytest.mark.parametrize("outcome", ["nothing", "failure"])
async def test_without_results_the_librarian_still_searches_first(
    graph, fake_llm: FakeLLM, monkeypatch, outcome: str
):
    from inquiry.tools import medlineplus

    async def fake_search(query: str) -> list[dict[str, str]]:
        if outcome == "failure":
            raise RuntimeError("rate_limited")
        return []

    monkeypatch.setattr(medlineplus, "search", fake_search)
    fake_llm.routes.append(
        {"agent": "knowledge", "risk_level": "low", "reason": "q", "search_terms": "zzz"}
    )
    fake_llm.reply("knowledge", call_turn("handoff", {"reason": "x", "to": "general"}))
    fake_llm.reply("general", text_turn("ok"))
    state = await say(graph, "obscure question")
    assert not any(
        "<medlineplus_results" in p.get("text", "") for p in state["messages"][0]["parts"]
    )
    first = fake_llm.calls_for("knowledge")[0]
    assert first["tool_mode"] == "ANY"


async def test_other_routes_carry_no_search_terms(graph, fake_llm: FakeLLM):
    fake_llm.routes.append(
        {"agent": "general", "risk_level": "low", "reason": "q", "search_terms": "ignored"}
    )
    fake_llm.reply("general", text_turn("Hi!"))
    state = await say(graph, "hello")
    assert "search_terms" not in state["route"]


# --- follow-up answers skip the router -----------------------------------------------------


async def asked(graph: Any, fake_llm: FakeLLM, agent: str, question: str) -> None:
    fake_llm.route(agent).reply(agent, text_turn(question))
    await say(graph, "I've had a cough for a while")


async def test_a_calm_answer_to_the_specialists_question_skips_the_router(graph, fake_llm):
    await asked(graph, fake_llm, "inquiry", "How long has it lasted, and any fever?")
    fake_llm.reply("inquiry", text_turn("Thanks."))
    state = await say(graph, "About two weeks, no fever")
    assert len(fake_llm.calls_for("supervisor")) == 1  # turn 1 only
    assert state["route"] == {"agent": "inquiry", "risk_level": "unknown", "reason": "follow_up"}


@pytest.mark.parametrize(
    "answer",
    [
        "It suddenly got much worse and now my chest hurts",  # escalation words
        "突然加重了",
        "x" * 200,  # long: probably more than an answer
    ],
)
async def test_escalating_or_long_answers_still_go_to_the_router(graph, fake_llm, answer: str):
    await asked(graph, fake_llm, "inquiry", "How long has it lasted?")
    fake_llm.route("inquiry").reply("inquiry", text_turn("Thanks."))
    state = await say(graph, answer)
    assert len(fake_llm.calls_for("supervisor")) == 2
    assert state["route"]["reason"] == "test"


async def test_red_flags_beat_a_follow_up(graph, fake_llm):
    await asked(graph, fake_llm, "inquiry", "Any other symptoms?")
    state = await say(graph, "I have crushing chest pain")
    assert state["route"]["agent"] == "emergency"


@pytest.mark.parametrize(
    ("agent", "reply"),
    [("inquiry", "Thanks, that helps."), ("general", "Anything else I can help with?")],
)
async def test_no_question_or_the_front_desk_means_the_router_decides(
    graph, fake_llm, agent, reply
):
    await asked(graph, fake_llm, agent, reply)
    fake_llm.route("knowledge").reply(
        "knowledge", call_turn("handoff", {"reason": "x", "to": "general"})
    )
    fake_llm.reply("general", text_turn("ok"))
    await say(graph, "what is asthma")
    assert len(fake_llm.calls_for("supervisor")) == 2


async def test_the_skip_can_be_switched_off(fake_llm: FakeLLM, settings, store):
    off = settings.model_copy(update={"router_skip_follow_ups": False})
    g = build_graph(fake_llm, off).compile(checkpointer=InMemorySaver(), store=store)
    await asked(g, fake_llm, "inquiry", "How long?")
    fake_llm.route("inquiry").reply("inquiry", text_turn("Thanks."))
    await say(g, "two days")
    assert len(fake_llm.calls_for("supervisor")) == 2


async def test_a_phrase_that_finds_nothing_is_retried_shorter(monkeypatch):
    from inquiry.tools import medlineplus

    asked: list[str] = []

    async def fake_search(query: str) -> list[dict[str, str]]:
        asked.append(query)
        return RESULTS if query == "statins side" else []

    monkeypatch.setattr(medlineplus, "search", fake_search)
    part = await medlineplus.medlineplus_results_part("statins side effects mechanism")
    assert asked == ["statins side effects mechanism", "statins side"]
    assert part is not None and part.startswith('<medlineplus_results terms="statins side">')
