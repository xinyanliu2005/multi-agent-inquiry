"""PHI-safe logging: a full turn through the real SDK, and a MedlinePlus-style request,
leave no patient text in the logs; every line carries the request id."""

from __future__ import annotations

import httpx
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from conftest import cfg, ctx, turn_input
from inquiry.graph.builder import build_graph
from inquiry.observability import request_id
from test_gemini_client import Recorder, client_for, route_json, text_stream

SECRET = "ZEBRA-7731"  # stands in for anything the patient types


async def test_a_turn_through_the_real_sdk_logs_no_patient_text(app_logging, settings):
    def respond(url: str, body: dict) -> httpx.Response:
        return route_json("inquiry") if "flash-lite" in url else text_stream("How long?")

    graph = build_graph(client_for(Recorder(respond)), settings).compile(
        checkpointer=InMemorySaver(), store=InMemoryStore()
    )
    token = request_id.set("req-42")
    try:
        await graph.ainvoke(
            turn_input(f"My knee hurts, code {SECRET}"), cfg("s1"), context=ctx(session="s1")
        )
    finally:
        request_id.reset(token)
    assert "llm.turn" in app_logging.text  # we do log, just not content
    assert SECRET not in app_logging.text
    assert all(getattr(r, "request_id", None) == "req-42" for r in app_logging.records)


async def test_request_urls_with_search_terms_are_not_logged(app_logging):
    transport = httpx.MockTransport(lambda r: httpx.Response(200, text="<nlmSearchResult/>"))
    async with httpx.AsyncClient(transport=transport) as client:
        await client.get(f"https://wsearch.nlm.nih.gov/ws/query?term=knee+{SECRET}")
    assert SECRET not in app_logging.text
