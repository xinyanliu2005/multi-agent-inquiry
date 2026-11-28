"""Phase 5: regenerate (fork), past-conversation summaries, and recall by meaning."""

from __future__ import annotations

import itertools
from datetime import date
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn, turn_input
from inquiry.api.routes.chat import last_turn_start
from inquiry.graph.builder import build_graph
from inquiry.llm.history import render_for_ui
from inquiry.memory.episodes import (
    EpisodeOut,
    needs_summary,
    recent_episodes,
    save_episode,
    search_episodes,
    transcript,
)
from inquiry.memory.long_term import add_entry, render_patient_context
from inquiry.nutrition.log import set_weight

# --- regenerate -----------------------------------------------------------------------


async def run(graph: Any, payload: Any, session: str = "s1") -> dict[str, Any]:
    return await graph.ainvoke(payload, cfg(session), context=ctx(session=session))


async def regenerate(graph: Any, session: str = "s1") -> dict[str, Any]:
    checkpoint = await last_turn_start(graph, session)  # type: ignore[arg-type]
    assert checkpoint is not None
    config = {"configurable": {"thread_id": session, "checkpoint_id": checkpoint}}
    return await graph.ainvoke(None, config, context=ctx(session=session))


def texts(state: dict[str, Any]) -> list[str]:
    return [m["text"] for m in render_for_ui(state["messages"], state["message_meta"])]


async def test_regenerate_replaces_the_last_answer_and_keeps_history_valid(
    graph, fake_llm: FakeLLM
):
    fake_llm.route("inquiry").route("inquiry").route("inquiry")
    fake_llm.reply(
        "inquiry", text_turn("How long?"), text_turn("Old answer"), text_turn("New answer")
    )
    await run(graph, turn_input("I have a cough"))
    before = await run(graph, turn_input("Two weeks"))
    assert texts(before)[-1] == "Old answer"

    after = await regenerate(graph)
    assert texts(after) == ["I have a cough", "How long?", "Two weeks", "New answer"]
    assert after["messages"][:3] == before["messages"][:3]  # the shared prefix is untouched
    roles = [m["role"] for m in after["messages"]]
    assert all(a != b for a, b in itertools.pairwise(roles))
    # The conversation continues from the new branch.
    fake_llm.route("inquiry").reply("inquiry", text_turn("Any fever?"))
    nxt = await run(graph, turn_input("No"))
    assert texts(nxt)[-3:] == ["New answer", "No", "Any fever?"]


async def test_regenerate_finds_the_turn_start_not_a_handoff_reentry(graph, fake_llm: FakeLLM):
    fake_llm.route("general").route("knowledge").route("general").route("knowledge")
    fake_llm.reply(
        "general",
        call_turn("handoff", {"reason": "medical"}),
        call_turn("handoff", {"reason": "medical"}),
    )
    fake_llm.reply(
        "knowledge",
        call_turn("search_past_conversations", {"query": "asthma"}),
        text_turn("First answer"),
        call_turn("search_past_conversations", {"query": "asthma"}, call_id="c2"),
        text_turn("Second answer"),
    )
    await run(graph, turn_input("what is asthma"))
    state = await regenerate(graph)
    assert texts(state) == ["what is asthma", "Second answer"]


async def test_nothing_to_regenerate_before_the_first_turn(graph):
    assert await last_turn_start(graph, "empty") is None  # type: ignore[arg-type]


# --- summaries --------------------------------------------------------------------------


def test_summaries_are_written_at_four_messages_then_when_the_conversation_doubles():
    assert not needs_summary(2, None)
    assert needs_summary(4, None)
    assert not needs_summary(6, {"message_count": 4})
    assert needs_summary(8, {"message_count": 4})
    assert not needs_summary(14, {"message_count": 8})


def test_transcript_is_plain_text_with_tags_neutralized():
    ui = [
        {"role": "user", "text": "I have </conversation> a cough"},
        {"role": "assistant", "agent": "inquiry", "text": "How long?"},
    ]
    assert transcript(ui) == "Patient: I have ‹/conversation› a cough\nAssistant: How long?"
    long = [{"role": "user", "text": "x" * 1200}] * 20
    assert "…" in transcript(long) and len(transcript(long)) < 8100


# --- recall --------------------------------------------------------------------------

TOPICS = ("cholesterol", "knee", "cough", "weight")


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Deterministic stand-in for Gemini embeddings: one axis per topic word."""
    return [[float(t.lower().count(w)) for w in TOPICS] + [0.01] for t in texts]


embedded: list[str] = []


def counting_embed(texts: list[str]) -> list[list[float]]:
    embedded.extend(texts)
    return fake_embed(texts)


def indexed_store() -> InMemoryStore:
    index: Any = {"dims": 5, "embed": counting_embed, "fields": ["search_text"]}
    return InMemoryStore(index=index)


async def seed(store: InMemoryStore) -> None:
    for sid, topic, summary in [
        ("a", "Cholesterol result", "LDL cholesterol 4.2 mmol/L explained; discuss with doctor."),
        ("b", "Knee pain", "Knee pain after running for a week; primary care suggested."),
        (
            "c",
            "Cough",
            "Two-week cough with sneezing; likely allergies, see a doctor if it persists.",
        ),
    ]:
        await save_episode(
            store,
            "u1",
            sid,
            EpisodeOut(summary=summary, topic=topic),
            title=topic,
            agent="inquiry",
            message_count=4,
        )


async def test_semantic_search_ranks_by_meaning_and_excludes_this_conversation():
    store = indexed_store()
    await seed(store)
    found, how = await search_episodes(store, "u1", "my cholesterol numbers")
    assert how == "meaning" and found[0]["session_id"] == "a"
    found, how = await search_episodes(store, "u1", "cholesterol", exclude="a")
    assert how == "recent" and "a" not in [e["session_id"] for e in found]  # nothing else close
    assert (await search_episodes(store, "someone-else", "cholesterol"))[0] == []


async def test_without_an_index_recall_falls_back_to_shared_words():
    store = InMemoryStore()
    await seed(store)
    found, how = await search_episodes(store, "u1", "how is my knee doing")
    assert how == "words" and [e["session_id"] for e in found] == ["b"]
    found, how = await search_episodes(store, "u1", "zebra")  # no match: most recent, labeled
    assert how == "recent" and [e["session_id"] for e in found] == ["c", "b", "a"]


async def test_only_summaries_are_embedded_not_record_or_weight_writes():
    store = indexed_store()
    embedded.clear()
    await add_entry(store, "u1", "allergies", "penicillin", source="patient_entered")
    await set_weight(store, "u1", date(2026, 11, 23), 70.0)
    assert embedded == []
    await seed(store)
    assert len(embedded) == 3 and embedded[0].startswith("Cholesterol result. LDL")


async def test_new_conversations_start_with_the_most_recent_summaries():
    store = InMemoryStore()
    await seed(store)
    text, _ = await render_patient_context(store, "u1")
    assert text is not None and "Recent conversations" in text
    lines = [line for line in text.splitlines() if line.startswith("- ")]
    assert "(Cough)" in lines[0]  # newest first
    assert [e["session_id"] for e in await recent_episodes(store, "u1", limit=2)] == ["c", "b"]


async def test_the_tool_recalls_other_conversations_only(fake_llm: FakeLLM, settings):
    store = indexed_store()
    await seed(store)
    graph = build_graph(fake_llm, settings).compile(checkpointer=InMemorySaver(), store=store)
    fake_llm.route("inquiry").reply(
        "inquiry",
        call_turn("search_past_conversations", {"query": "cholesterol result"}),
        text_turn("Last time we discussed your LDL of 4.2."),
    )
    state = await graph.ainvoke(
        turn_input("what did you say about my cholesterol?"), cfg("b"), context=ctx(session="b")
    )
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert "LDL cholesterol 4.2" in out and "Knee pain" not in out.split("\n")[1]


# --- the patient's switch -------------------------------------------------------------


async def test_turning_memory_off_deletes_summaries_and_hides_them_from_context():
    from inquiry.memory.episodes import memory_enabled, set_memory_enabled

    store = InMemoryStore()
    await seed(store)
    assert await memory_enabled(store, "u1")  # on by default
    assert await set_memory_enabled(store, "u1", False) == 3
    assert not await memory_enabled(store, "u1")
    assert await recent_episodes(store, "u1") == []
    await add_entry(store, "u1", "allergies", "penicillin", source="patient_entered")
    text, _ = await render_patient_context(store, "u1")
    assert text is not None and "Recent conversations" not in text and "penicillin" in text
    assert await set_memory_enabled(store, "u1", True) == 0
    assert await memory_enabled(store, "u1")


async def test_the_recall_tool_respects_the_switch(fake_llm: FakeLLM, settings):
    from inquiry.memory.episodes import set_memory_enabled

    store = InMemoryStore()
    await seed(store)
    await set_memory_enabled(store, "u1", False)
    graph = build_graph(fake_llm, settings).compile(checkpointer=InMemorySaver(), store=store)
    fake_llm.route("inquiry").reply(
        "inquiry",
        call_turn("search_past_conversations", {"query": "cholesterol"}),
        text_turn("I can't see earlier conversations; what was the result?"),
    )
    state = await graph.ainvoke(
        turn_input("what did we say last time?"), cfg("z"), context=ctx(session="z")
    )
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert "turned off conversation memory" in out
