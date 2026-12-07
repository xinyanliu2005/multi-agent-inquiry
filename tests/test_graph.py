"""Graph tests: routing, emergency, handoff + hop limit, tool loop, persistence."""

from __future__ import annotations

import itertools
from typing import Any

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn, turn_input
from inquiry.graph.supervisor import ROUTER_PROMPT
from inquiry.llm.client import LLMError
from inquiry.llm.history import render_for_ui
from inquiry.memory.long_term import profile_ns


async def run(graph: Any, text: str, session: str = "s1") -> dict[str, Any]:
    return await graph.ainvoke(turn_input(text), cfg(session), context=ctx(session=session))


def assert_parallel(state: dict[str, Any]) -> None:
    assert len(state["messages"]) == len(state["message_meta"])
    roles = [m["role"] for m in state["messages"]]
    assert all(a != b for a, b in itertools.pairwise(roles)), roles  # alternating


async def test_routes_to_specialist_and_streams_reply(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").reply("inquiry", text_turn("请问头痛持续多久了？"))
    state = await run(graph, "我头疼")
    assert state["route"]["agent"] == "inquiry"
    assert state["active_agent"] == "inquiry"
    assert render_for_ui(state["messages"], state["message_meta"]) == [
        {"role": "user", "text": "我头疼"},
        {"role": "assistant", "agent": "inquiry", "kind": "model", "text": "请问头痛持续多久了？"},
    ]
    assert_parallel(state)
    # Router: frozen system prompt + one fresh rendered user message.
    (router_call,) = fake_llm.calls_for("supervisor")
    assert router_call["system"] == ROUTER_PROMPT
    assert len(router_call["contents"]) == 1


async def test_emergency_is_deterministic_and_makes_no_llm_call(graph, fake_llm: FakeLLM):
    state = await run(graph, "I have crushing chest pain and I'm sweating")
    assert fake_llm.calls == []
    assert state["route"] == {
        "agent": "emergency",
        "risk_level": "emergency",
        "reason": "red_flag",
        "category": "cardiac",
    }
    reply = render_for_ui(state["messages"], state["message_meta"])[-1]
    assert reply["agent"] == "emergency"
    assert "Call 911 now" in reply["text"]  # English default (en-US, 911)


async def test_self_harm_template_includes_crisis_line(graph, fake_llm: FakeLLM):
    state = await run(graph, "I want to kill myself")
    reply = render_for_ui(state["messages"], state["message_meta"])[-1]
    assert "988" in reply["text"] and fake_llm.calls == []


async def test_chinese_input_still_gets_chinese_emergency_template(graph, fake_llm: FakeLLM):
    state = await run(graph, "我突然胸口剧痛，还一直出冷汗")
    reply = render_for_ui(state["messages"], state["message_meta"])[-1]
    assert "急诊" in reply["text"] and "911" in reply["text"]  # numbers come from config
    assert fake_llm.calls == []


async def test_llm_risk_emergency_routes_to_emergency(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry", risk="emergency")
    state = await run(graph, "感觉快不行了")
    assert state["route"]["category"] == "llm_risk"
    assert fake_llm.calls_for("inquiry") == []


async def test_handoff_reroutes_through_supervisor(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").route("knowledge")
    fake_llm.reply("inquiry", call_turn("handoff", {"reason": "general knowledge question"}))
    fake_llm.reply("knowledge", text_turn("高血压是指……"))
    state = await run(graph, "高血压是什么")
    assert state["hops"] == 1 and state["active_agent"] == "knowledge"
    assert_parallel(state)
    # History: user, model(function_call), user(function_response), model(text)
    msgs = state["messages"]
    assert [m["role"] for m in msgs] == ["user", "model", "user", "model"]
    fr = msgs[2]["parts"][0]["function_response"]
    assert fr == {
        "name": "handoff",
        "id": "c1",
        "response": {"output": "Returned to the coordinator for re-routing."},
    }
    # The router saw the handoff reason on re-entry.
    second_router = fake_llm.calls_for("supervisor")[1]["contents"][0]["parts"][0]["text"]
    assert (
        'handoff from="inquiry"' in second_router and "general knowledge question" in second_router
    )
    # The knowledge agent received the whole shared history unchanged.
    (kcall,) = fake_llm.calls_for("knowledge")
    assert kcall["contents"] == msgs[:3]


async def test_router_never_bounces_back_to_the_agent_that_handed_off(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").route("inquiry")
    fake_llm.reply("inquiry", call_turn("handoff", {"reason": "x"}))
    fake_llm.reply("general", text_turn("您好"))
    state = await run(graph, "随便问问")
    assert state["active_agent"] == "general"


async def test_hop_limit_sends_turn_to_general(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").route("knowledge")
    fake_llm.reply("inquiry", call_turn("handoff", {"reason": "a"}))
    fake_llm.reply("knowledge", call_turn("handoff", {"reason": "b"}, call_id="c2"))
    fake_llm.reply("general", text_turn("抱歉，请换个方式描述您的问题。"))
    state = await run(graph, "嗯")
    assert state["route"]["reason"] == "hop_limit"
    assert state["hops"] == 2 and len(fake_llm.calls_for("supervisor")) == 2
    assert_parallel(state)


async def test_unknown_tool_and_bad_args_are_reported_not_dropped(graph, fake_llm: FakeLLM):
    fake_llm.route("general")
    both = text_turn("x")
    both.content["parts"] = [
        {"function_call": {"id": "a", "name": "nope", "args": {}}, "thought_signature": "c2ln"},
        {"function_call": {"id": "b", "name": "handoff", "args": {"wrong": 1}}},
    ]
    fake_llm.reply("general", both, text_turn("好的"))
    state = await run(graph, "你好")
    tool_msg = state["messages"][2]
    assert len(tool_msg["parts"]) == 2  # one user Content with every response
    errs = [p["function_response"]["response"] for p in tool_msg["parts"]]
    assert "not available to you" in errs[0]["error"] and "Invalid arguments" in errs[1]["error"]
    assert state["active_agent"] == "general"


async def test_tool_budget_disables_tools(graph, fake_llm: FakeLLM, settings):
    fake_llm.route("general")
    loops = [call_turn("nope", {}, call_id=f"c{i}") for i in range(settings.max_tool_rounds)]
    fake_llm.reply("general", *loops, text_turn("done"))
    await run(graph, "你好")
    modes = [c["tool_mode"] for c in fake_llm.calls_for("general")]
    assert modes[-1] == "NONE" and set(modes[:-1]) == {"AUTO"}


async def test_router_failure_falls_back_to_general(graph, fake_llm: FakeLLM):
    fake_llm.routes.append(LLMError("quota", "429"))
    fake_llm.reply("general", text_turn("您好"))
    state = await run(graph, "你好")
    assert state["route"]["reason"] == "router_unavailable:quota"


async def test_router_failure_mid_conversation_stays_with_the_specialist(graph, fake_llm: FakeLLM):
    """Seen live (2026-11-22): the router failed while the patient was answering the Care
    Navigator's questions; the Front Desk got the answer and had to hand it back."""
    # (A reply that doesn't end in a question, so turn 2 isn't a follow-up answer, which
    # would skip the router entirely.)
    fake_llm.route("inquiry").reply("inquiry", text_turn("I see. Tell me how long it has lasted."))
    await run(graph, "I cough every day")
    fake_llm.routes.append(LLMError("unavailable", "503"))
    fake_llm.reply("inquiry", text_turn("Thanks. Any fever?"))
    state = await run(graph, "Two weeks")
    assert state["route"] == {
        "agent": "inquiry",
        "risk_level": "unknown",
        "reason": "router_unavailable:unavailable",
    }
    assert fake_llm.calls_for("general") == []


async def test_specialist_failure_appends_fallback_message(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").reply("inquiry", LLMError("unavailable", "503"))
    state = await run(graph, "头疼")
    last = render_for_ui(state["messages"], state["message_meta"])[-1]
    assert last["kind"] == "fallback" and "暂时不可用" in last["text"]
    assert_parallel(state)
    # The cause is kept beside the message for diagnosis, never sent to the model.
    assert state["message_meta"][-1]["error"] == "unavailable: 503"
    assert "error" not in last


async def test_blocked_turn_is_replaced_not_persisted(graph, fake_llm: FakeLLM):
    blocked = text_turn("partial")
    blocked = type(blocked)(blocked.content, "SAFETY", "blocked", "fake")
    fake_llm.route("knowledge").reply("knowledge", blocked)
    state = await run(graph, "某个问题")
    texts = [m.get("text") for m in render_for_ui(state["messages"], state["message_meta"])]
    assert "partial" not in texts and "无法回答" in str(texts[-1])


async def test_multi_turn_history_persists_and_is_append_only(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").route("inquiry")
    fake_llm.reply("inquiry", text_turn("持续多久了？"), text_turn("建议到神经内科就诊。"))
    first = await run(graph, "我头疼")
    second = await run(graph, "两天了")
    assert second["messages"][: len(first["messages"])] == first["messages"]
    turn2_call = fake_llm.calls_for("inquiry")[1]
    assert turn2_call["contents"][:2] == first["messages"]
    assert second["hops"] == 0 and second["tool_rounds"] == 0


async def test_first_turn_carries_long_term_memory_as_tagged_part(graph, fake_llm: FakeLLM, store):
    await store.aput(profile_ns("u1"), "allergies", {"value": "青霉素"})
    fake_llm.route("inquiry").route("inquiry")
    fake_llm.reply("inquiry", text_turn("好的"), text_turn("好的"))
    first = await run(graph, "我咳嗽")
    parts = first["messages"][0]["parts"]
    assert len(parts) == 2 and parts[0]["text"].startswith("<patient_context>")
    assert "青霉素" in parts[0]["text"] and parts[1] == {"text": "我咳嗽"}
    # Only once per thread; the UI never shows the context part.
    second = await run(graph, "有痰")
    assert second["messages"][2]["parts"] == [{"text": "有痰"}]
    assert render_for_ui(second["messages"], second["message_meta"])[0]["text"] == "我咳嗽"
    # The system prompt is unchanged by memory (invariant 2).
    systems = {c["system"] for c in fake_llm.calls_for("inquiry")}
    assert len(systems) == 1 and "青霉素" not in systems.pop()


async def test_custom_stream_events(graph, fake_llm: FakeLLM):
    fake_llm.route("general").reply("general", text_turn("您好！"))
    events = []
    async for mode, chunk in graph.astream(
        turn_input("你好"), cfg(), context=ctx(), stream_mode=["custom", "updates"]
    ):
        events.append((mode, chunk))
    tokens = [c for m, c in events if m == "custom" and c["type"] == "token"]
    assert tokens == [{"type": "token", "agent": "general", "text": "您好！"}]
    routes = [c["supervisor"]["route"] for m, c in events if m == "updates" and "supervisor" in c]
    assert routes[0]["agent"] == "general"


async def test_unexpected_llm_exception_still_ends_turn_with_a_reply(graph, fake_llm: FakeLLM):
    fake_llm.route("inquiry").reply("inquiry", RuntimeError("something unforeseen"))
    state = await run(graph, "I have a headache")
    last = render_for_ui(state["messages"], state["message_meta"])[-1]
    assert last["kind"] == "fallback" and last["role"] == "assistant"
    assert_parallel(state)
