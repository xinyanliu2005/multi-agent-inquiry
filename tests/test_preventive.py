"""Preventive care checklist (MyHealthfinder v4, HHS): parsing, caching, attribution, the
patient's ticks, and the agents' read-only tool. No network: httpx.MockTransport."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import httpx
import pytest

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn
from inquiry import preventive
from inquiry.preventive import (
    PreventiveError,
    PreventiveProfile,
    get_checklist,
    mark,
    parse,
    recommendations,
    render_checklist,
    save_profile,
)


def resource(rid: str, title: str, category: str, url: str | None = None) -> dict[str, Any]:
    return {
        "Type": "Topic",
        "Id": rid,
        "Title": f"Page for {title}",
        "MyHFTitle": f"{title} ",  # the API pads some titles
        "MyHFCategory": category,
        "MyHFCategoryHeading": "<p>Schedule these screenings and other services:</p>",
        "AccessibleVersion": url or f"https://odphp.health.gov/myhealthfinder/topic-{rid}",
        "HealthfinderLogo": "https://odphp.health.gov/themes/custom/healthfinder/images/MyHF.svg",
        "HealthfinderUrl": "https://odphp.health.gov/myhealthfinder",
    }


SAMPLE = {
    "Result": {
        "Error": "False",
        "MyHFHeading": "Here are important ways for a woman age 44 to stay healthy.",
        "AboutTheseResults": "<p>The MyHealthfinder recommendations come from the USPSTF.</p>",
        "Resources": {
            "All": {
                "Resource": [
                    resource("533", "Blood pressure screening", "Screenings/visits/vaccines"),
                    resource("514", "Breast cancer screening", "Screenings/visits/vaccines"),
                    resource("540", "Depression", "Concerned about"),
                    resource("666", "Evil link", "Concerned about", "https://evil.example/x"),
                ]
            }
        },
    }
}


@pytest.fixture
def mock() -> Iterator[Callable[[Callable[[httpx.Request], httpx.Response]], list[httpx.Request]]]:
    seen: list[httpx.Request] = []

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> list[httpx.Request]:
        def wrapped(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return handler(request)

        preventive.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(wrapped)))
        return seen

    preventive.reset_state()
    yield install
    preventive.set_http_client(None)
    preventive.reset_state()


WOMAN_44 = PreventiveProfile(age=44, sex="female")


def test_titles_pass_through_unaltered_and_links_stay_on_health_gov():
    out = parse(SAMPLE)
    titles = [i["title"] for i in out["items"]]
    assert titles == [
        "Blood pressure screening",
        "Breast cancer screening",
        "Depression",
        "Evil link",
    ]
    assert out["items"][3]["url"] == "https://odphp.health.gov/myhealthfinder"  # not evil.example
    assert [c["name"] for c in out["categories"]] == [
        "Screenings/visits/vaccines",
        "Concerned about",
    ]
    assert out["about"].startswith("The MyHealthfinder recommendations")  # tags stripped
    assert out["logo"].endswith("MyHF.svg") and "MyHealthfinder" in out["attribution"]


async def test_requests_carry_the_inputs_and_answers_are_cached(mock):
    seen = mock(lambda r: httpx.Response(200, json=SAMPLE))
    a = await recommendations(
        PreventiveProfile(age=44, sex="male", pregnant=True, tobacco_use=True)
    )
    b = await recommendations(
        PreventiveProfile(age=44, sex="male", pregnant=True, tobacco_use=True)
    )
    assert a is b and len(seen) == 1
    params = dict(seen[0].url.params)
    assert params == {
        "age": "44", "sex": "male", "pregnant": "0", "sexuallyActive": "0", "tobaccoUse": "1"
    }  # fmt: skip
    assert seen[0].url.path == "/myhealthfinder/api/v4/myhealthfinder.json"


async def test_failures_raise_without_logging_the_inputs(mock, app_logging):
    """The query carries age and sex; at production log levels neither appears."""
    caplog = app_logging
    mock(lambda r: httpx.Response(503))
    with pytest.raises(PreventiveError):
        await recommendations(WOMAN_44)
    assert "age=44" not in caplog.text and "female" not in caplog.text
    mock(lambda r: httpx.Response(200, json={"Result": {"Error": "True"}}))
    with pytest.raises(PreventiveError):
        await recommendations(PreventiveProfile(age=45, sex="female"))


async def test_ticks_survive_a_profile_change(store):
    await save_profile(store, "u1", WOMAN_44)
    await mark(store, "u1", "533", True, "2026-10-02")
    await save_profile(store, "u1", WOMAN_44.model_copy(update={"tobacco_use": True}))
    checklist = await get_checklist(store, "u1")
    assert checklist["profile"]["tobacco_use"] is True
    assert checklist["done"] == {"533": {"on": "2026-10-02", "note": ""}}
    text = render_checklist(parse(SAMPLE), checklist["done"])
    line = "- Blood pressure screening (https://odphp.health.gov/myhealthfinder/topic-533)"
    assert f"{line} [patient marked done 2026-10-02]" in text
    assert text.endswith("Recommendations from the USPSTF, CDC (ACIP), and HRSA.")
    await mark(store, "u1", "533", False)
    assert (await get_checklist(store, "u1"))["done"] == {}


def responses(state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        p["function_response"]["response"]
        for m in state["messages"]
        for p in m["parts"]
        if "function_response" in p
    ]


async def test_the_librarian_reads_the_checklist_first(graph, fake_llm: FakeLLM, store, mock):
    mock(lambda r: httpx.Response(200, json=SAMPLE))
    await save_profile(store, "u1", WOMAN_44)
    fake_llm.route("knowledge").reply(
        "knowledge",
        call_turn("get_preventive_checklist", {}),
        text_turn(
            "- [Blood pressure screening](https://odphp.health.gov/...) Source: MyHealthfinder"
        ),
    )
    turn = {"turn_input": {"text": "which screenings should I get?", "attachments": []}}
    state = await graph.ainvoke(turn, cfg(), context=ctx())
    (out,) = responses(state)
    assert "Screenings/visits/vaccines:\n- Blood pressure screening" in out["output"]
    assert "Source: MyHealthfinder" in out["output"]
    first = fake_llm.calls_for("knowledge")[0]
    assert "get_preventive_checklist" in first["allowed_tools"]


async def test_without_a_profile_the_tool_asks_for_age_and_sex(graph, fake_llm: FakeLLM, mock):
    seen = mock(lambda r: httpx.Response(200, json=SAMPLE))
    fake_llm.route("general").reply(
        "general",
        call_turn("get_preventive_checklist", {}),
        call_turn("get_preventive_checklist", {"age": 52, "sex": "male"}, call_id="c2"),
        text_turn("Here is your list."),
    )
    turn = {"turn_input": {"text": "what checkups do I need", "attachments": []}}
    state = await graph.ainvoke(turn, cfg(), context=ctx())
    missing, found = responses(state)
    assert missing["output"].startswith("No checklist yet")
    assert "Blood pressure screening" in found["output"]
    assert dict(seen[0].url.params)["age"] == "52"
