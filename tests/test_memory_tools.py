"""Consent-gated save_patient_info (interrupt/resume) into the health record, long-term
memory across sessions, tool permissions, and shared tool declarations."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn, turn_input
from inquiry.graph.builder import build_graph
from inquiry.memory.long_term import list_entries, profile_ns

SAVE_ALLERGY = {
    "field": "allergies",
    "value": "penicillin",
    "evidence": "I'm allergic to penicillin",
}


async def run(graph: Any, payload: Any, session: str = "s1", user: str = "u1") -> dict[str, Any]:
    return await graph.ainvoke(payload, cfg(session), context=ctx(user=user, session=session))


async def record(store: Any, user: str = "u1") -> list[tuple[str, str, str]]:
    return [(e.section, e.text, e.source) for e in await list_entries(store, user)]


async def pending(graph: Any, session: str = "s1") -> list[Any]:
    snap = await graph.aget_state(cfg(session))
    return [i.value for i in snap.interrupts]


async def test_save_requires_consent_then_writes_memory(graph, fake_llm: FakeLLM, store):
    fake_llm.route("inquiry").reply(
        "inquiry",
        call_turn("save_patient_info", SAVE_ALLERGY),
        text_turn("Thanks, noted. How long have you had the cough?"),
    )
    await run(graph, turn_input("I have a cough. I'm allergic to penicillin."))

    # Paused before anything is saved; the UI gets the consent payload.
    assert await pending(graph) == [
        {
            "type": "confirm_save",
            "field": "allergies",
            "label": "Allergies",
            "value": "penicillin",
            "agent": "inquiry",
            "call": "c1",
        }
    ]
    assert await record(store) == []
    assert len(fake_llm.calls_for("inquiry")) == 1

    state = await run(graph, Command(resume=True))
    (entry,) = await list_entries(store, "u1")
    assert (entry.section, entry.text, entry.source) == (
        "allergies",
        "penicillin",
        "patient_confirmed",
    )
    assert entry.session_id == "s1" and entry.id.startswith("allergies-")
    fr = state["messages"][2]["parts"][0]["function_response"]
    assert fr["id"] == "c1" and "with the patient's consent" in fr["response"]["output"]
    assert state["messages"][-1]["parts"][0]["text"].startswith("Thanks, noted.")
    assert await pending(graph) == []


async def test_declined_save_writes_nothing(graph, fake_llm: FakeLLM, store):
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", SAVE_ALLERGY), text_turn("Understood.")
    )
    await run(graph, turn_input("I'm allergic to penicillin"))
    state = await run(graph, Command(resume=False))
    assert await record(store) == []
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert "declined" in out


async def test_fact_already_on_file_is_not_asked_again(graph, fake_llm: FakeLLM, store):
    await store.aput(profile_ns("u1"), "allergies", {"value": "Penicillin"})
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", SAVE_ALLERGY), text_turn("Noted.")
    )
    state = await run(graph, turn_input("I'm allergic to penicillin"))
    assert await pending(graph) == []
    assert (
        "Already on file"
        in state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    )


async def test_two_saves_in_one_turn_ask_twice_and_answer_in_one_content(
    graph, fake_llm: FakeLLM, store
):
    two = call_turn("save_patient_info", SAVE_ALLERGY)
    two.content["parts"].append(
        {
            "function_call": {
                "id": "c2",
                "name": "save_patient_info",
                "args": {
                    "field": "chronic_conditions",
                    "value": "asthma",
                    "evidence": "I have asthma",
                },
            }
        }
    )
    fake_llm.route("inquiry").reply("inquiry", two, text_turn("Got it."))
    await run(graph, turn_input("I'm allergic to penicillin and I have asthma"))
    assert [p["field"] for p in await pending(graph)] == ["allergies"]
    await run(graph, Command(resume=True))
    assert [p["field"] for p in await pending(graph)] == ["chronic_conditions"]
    state = await run(graph, Command(resume=False))

    tool_msg = state["messages"][2]
    assert len(tool_msg["parts"]) == 2  # invariant 12: one Content for both responses
    assert await record(store) == [("allergies", "penicillin", "patient_confirmed")]
    # The model was called exactly twice: once before consent, once after both answers.
    assert len(fake_llm.calls_for("inquiry")) == 2


async def test_a_second_allergy_is_added_not_overwritten(graph, fake_llm: FakeLLM, store):
    """Before the health record, one value per field: a second allergy replaced the first."""
    await store.aput(profile_ns("u1"), "allergies", {"value": "penicillin"})  # pre-record item
    peanuts = {"field": "allergies", "value": "peanuts", "evidence": "and peanuts too"}
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", peanuts), text_turn("Noted.")
    )
    await run(graph, turn_input("I'm also allergic to peanuts"))
    await run(graph, Command(resume=True))
    assert [(s, t) for s, t, _ in await record(store)] == [
        ("allergies", "penicillin"),
        ("allergies", "peanuts"),
    ]


async def test_one_value_sections_are_replaced(graph, fake_llm: FakeLLM, store):
    await store.aput(profile_ns("u1"), "age_range", {"value": "30s"})
    older = {"field": "age_range", "value": "40-49", "evidence": "I'm 44"}
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", older), text_turn("Thanks.")
    )
    await run(graph, turn_input("I'm 44 now"))
    state = await run(graph, Command(resume=True))
    assert await record(store) == [("age_range", "40-49", "patient_confirmed")]
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert "Set Age range: 40-49" in out


async def test_invalid_save_args_skip_consent_and_report_error(graph, fake_llm: FakeLLM, store):
    bad = {"field": "favorite_color", "value": "green", "evidence": "x"}
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", bad), text_turn("OK.")
    )
    state = await run(graph, turn_input("my favorite color is green"))
    assert await pending(graph) == []
    err = state["messages"][2]["parts"][0]["function_response"]["response"]["error"]
    assert err.startswith("Invalid arguments")


async def test_model_cannot_choose_whose_profile_is_written(graph, fake_llm: FakeLLM, store):
    forged = {**SAVE_ALLERGY, "user_id": "someone-else"}
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", forged), text_turn("OK.")
    )
    state = await run(graph, turn_input("I'm allergic to penicillin"))
    assert await pending(graph) == []  # extra field rejected before any consent prompt
    assert (
        "Invalid arguments"
        in state["messages"][2]["parts"][0]["function_response"]["response"]["error"]
    )
    assert await record(store, "someone-else") == []


async def test_saved_memory_reaches_the_next_session(graph, fake_llm: FakeLLM, store):
    fake_llm.route("inquiry").reply(
        "inquiry", call_turn("save_patient_info", SAVE_ALLERGY), text_turn("Noted.")
    )
    await run(graph, turn_input("I'm allergic to penicillin"), session="s1")
    await run(graph, Command(resume=True), session="s1")

    fake_llm.route("inquiry").reply("inquiry", text_turn("Hello again."))
    second = await run(graph, turn_input("I have a sore throat"), session="s2")
    first_part = second["messages"][0]["parts"][0]["text"]
    assert first_part.startswith("<patient_context>") and "penicillin" in first_part


async def test_agent_cannot_execute_another_agents_tool(graph, fake_llm: FakeLLM, store):
    fake_llm.route("general").reply(
        "general", call_turn("save_patient_info", SAVE_ALLERGY), text_turn("Let me hand off.")
    )
    state = await run(graph, turn_input("hello, I'm allergic to penicillin"))
    assert await pending(graph) == []  # general has no consent node and no save permission
    err = state["messages"][2]["parts"][0]["function_response"]["response"]["error"]
    assert "not available to you" in err
    assert await record(store) == []


async def test_shared_mode_declares_the_same_tools_to_every_agent(fake_llm: FakeLLM, settings):
    shared = settings.model_copy(update={"tool_declarations": "shared"})
    graph = build_graph(fake_llm, shared).compile(
        checkpointer=InMemorySaver(), store=InMemoryStore()
    )
    fake_llm.route("general").route("knowledge")
    fake_llm.reply("general", call_turn("handoff", {"reason": "medical question"}))
    fake_llm.reply("knowledge", text_turn("Answer."))
    await run(graph, turn_input("what is asthma"))
    names = [[t["name"] for t in c["tools"]] for c in fake_llm.calls if "tools" in c]
    assert (
        names[0]
        == names[1]
        == [
            "handoff",
            "save_patient_info",
            "get_health_record",
            "get_tracker_log",
            "search_past_conversations",
            "search_medlineplus",
            "get_preventive_checklist",
            "get_report",
            "ask_report",
            "get_lab_history",
            "get_nutrition_log",
        ]
    )


async def test_per_agent_mode_declares_only_own_tools(graph, fake_llm: FakeLLM, settings):
    """The default since 2026-11-28: ~650-1,240 fewer prompt tokens per request."""
    assert settings.tool_declarations == "per_agent"
    fake_llm.route("knowledge").reply("knowledge", text_turn("Answer."))
    await run(graph, turn_input("what is asthma"))
    (call,) = fake_llm.calls_for("knowledge")
    assert [t["name"] for t in call["tools"]] == [
        "handoff",
        "search_medlineplus",
        "get_preventive_checklist",
        "get_health_record",
        "search_past_conversations",
    ]
