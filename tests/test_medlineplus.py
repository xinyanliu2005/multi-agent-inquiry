"""search_medlineplus: XML parsing, URL allow-list, caching, rate limit, error handling."""

from __future__ import annotations

from collections.abc import Iterator

import httpx
import pytest

from conftest import FakeLLM, call_turn, cfg, ctx, text_turn, turn_input
from inquiry.tools import medlineplus

# Shape copied from a real response (2026-11-21), trimmed.
SAMPLE = """<?xml version="1.0" encoding="UTF-8"?>
<nlmSearchResult>
  <term>asthma</term><count>56</count><retstart>0</retstart><retmax>3</retmax>
  <list num="56" start="0" per="3">
    <document rank="1" url="https://medlineplus.gov/asthma.html">
      <content name="title">&lt;span class="qt0"&gt;Asthma&lt;/span&gt;</content>
      <content name="organizationName">National Library of Medicine</content>
      <content name="FullSummary">What is &lt;span class="qt0"&gt;asthma&lt;/span&gt;?&lt;p&gt;&lt;span class="qt0"&gt;Asthma&lt;/span&gt; is a chronic lung disease &amp;amp; it affects your airways.&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Dust mites&lt;/li&gt;&lt;li&gt;Pollen&lt;/li&gt;&lt;/ul&gt;</content>
    </document>
    <document rank="2" url="https://evil.example.com/asthma">
      <content name="title">Not allowed</content>
    </document>
    <document rank="3" url="https://medlineplus.gov/asthmainchildren.html">
      <content name="title">&lt;span class="qt0"&gt;Asthma&lt;/span&gt; in Children</content>
      <content name="snippet">Asthma is a chronic disease...</content>
    </document>
  </list>
</nlmSearchResult>"""


@pytest.fixture(autouse=True)
def isolated() -> Iterator[None]:
    medlineplus.reset_state()
    yield
    medlineplus.reset_state()
    medlineplus.set_http_client(None)


def mock(handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    medlineplus.set_http_client(httpx.AsyncClient(transport=httpx.MockTransport(wrapped)))
    return seen


def test_parse_cleans_html_and_filters_urls():
    results = medlineplus.parse_results(SAMPLE)
    assert [r["url"] for r in results] == [
        "https://medlineplus.gov/asthma.html",
        "https://medlineplus.gov/asthmainchildren.html",
    ]
    first = results[0]
    assert first["title"] == "Asthma" and first["source"] == "National Library of Medicine"
    assert first["summary"] == (
        "What is asthma?\nAsthma is a chronic lung disease & it affects your airways.\n"
        "- Dust mites\n- Pollen"
    )
    assert results[1]["summary"] == "Asthma is a chronic disease..."


async def test_search_sends_expected_query_and_caches():
    seen = mock(lambda r: httpx.Response(200, text=SAMPLE))
    first = await medlineplus.search("Asthma  ")
    second = await medlineplus.search("asthma")
    assert first == second and len(seen) == 1  # normalized key, served from cache
    params = dict(seen[0].url.params)
    assert params == {"db": "healthTopics", "term": "asthma", "retmax": "3"}
    assert str(seen[0].url).startswith("https://wsearch.nlm.nih.gov/ws/query")


async def test_rate_limit_stops_before_nlm_limit(monkeypatch):
    monkeypatch.setattr(medlineplus, "RATE_LIMIT_PER_MIN", 2)
    seen = mock(lambda r: httpx.Response(200, text=SAMPLE))
    await medlineplus.search("a1")
    await medlineplus.search("a2")
    with pytest.raises(RuntimeError, match="rate_limited"):
        await medlineplus.search("a3")
    assert len(seen) == 2


async def test_tool_reports_errors_and_empty_results(graph, fake_llm: FakeLLM):
    mock(lambda r: httpx.Response(503))
    fake_llm.route("knowledge").reply(
        "knowledge", call_turn("search_medlineplus", {"query": "asthma"}), text_turn("Answer.")
    )
    state = await graph.ainvoke(turn_input("what is asthma"), cfg(), context=ctx())
    err = state["messages"][2]["parts"][0]["function_response"]["response"]["error"]
    assert "MedlinePlus is unavailable" in err

    mock(lambda r: httpx.Response(200, text="<nlmSearchResult><list/></nlmSearchResult>"))
    fake_llm.route("knowledge").reply(
        "knowledge", call_turn("search_medlineplus", {"query": "zzzz"}), text_turn("Answer.")
    )
    state = await graph.ainvoke(turn_input("what is zzzz"), cfg("s2"), context=ctx(session="s2"))
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert out["results"] == []


async def test_knowledge_agent_gets_results_as_function_response(graph, fake_llm: FakeLLM):
    mock(lambda r: httpx.Response(200, text=SAMPLE))
    fake_llm.route("knowledge").reply(
        "knowledge",
        call_turn("search_medlineplus", {"query": "asthma"}),
        text_turn(
            "Asthma is a chronic lung disease.\n\nSources: [Asthma](https://medlineplus.gov/asthma.html)"
        ),
    )
    state = await graph.ainvoke(turn_input("what is asthma?"), cfg(), context=ctx())
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert out["results"][0]["url"] == "https://medlineplus.gov/asthma.html"
    # The second model call saw the search results in history (data, not system prompt).
    second_call = fake_llm.calls_for("knowledge")[1]
    assert second_call["contents"][-1]["parts"][0]["function_response"]["name"] == (
        "search_medlineplus"
    )
    assert "asthma.html" not in second_call["system"]


async def test_librarian_must_search_or_hand_off_before_answering(graph, fake_llm: FakeLLM):
    """Seen live: a fallback model answered without searching. The first call of the turn
    now forces a tool call (Gemini mode ANY) limited to its sources (MedlinePlus,
    MyHealthfinder) or handoff."""
    mock(lambda r: httpx.Response(200, text=SAMPLE))
    fake_llm.route("knowledge").reply(
        "knowledge",
        call_turn("search_medlineplus", {"query": "asthma"}),
        text_turn("Asthma is ... Sources: [Asthma](https://medlineplus.gov/asthma.html)"),
    )
    await graph.ainvoke(turn_input("what is asthma?"), cfg(), context=ctx())
    first, second = fake_llm.calls_for("knowledge")
    assert first["tool_mode"] == "ANY"
    assert first["allowed_tools"] == ["search_medlineplus", "get_preventive_checklist", "handoff"]
    assert second["tool_mode"] == "AUTO" and second["allowed_tools"] == []
