"""Graph assembly. `build_graph()` returns an uncompiled StateGraph; the API lifespan
compiles it once per process with the shared saver and store (invariant 6).

    START → load_context → supervisor → compose ─┬─► emergency ───────────────► END
                                                 ├─► inquiry   ⇄ inquiry_tools   ─┐
                                                 ├─► knowledge ⇄ knowledge_tools ─┤→ END
                                                 ├─► report    ⇄ report_tools    ─┤
                                                 ├─► nutrition ⇄ nutrition_tools ─┤
                                                 └─► general   ⇄ general_tools   ─┘
    handoff: *_tools → supervisor → the named specialist (or the router's choice), directly

load_context stages the patient's turn; the supervisor routes it; compose appends it with
the routed agent's prefetched data (and compacts a long thread first).
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from inquiry.config import Settings
from inquiry.db.documents import DocumentRepo
from inquiry.graph.agents.base import AgentConfig, add_agent
from inquiry.graph.agents.general import GENERAL
from inquiry.graph.agents.inquiry import INQUIRY
from inquiry.graph.agents.knowledge import KNOWLEDGE
from inquiry.graph.agents.nutrition import NUTRITION
from inquiry.graph.agents.report import REPORT
from inquiry.graph.compose import make_compose
from inquiry.graph.emergency import emergency
from inquiry.graph.load_context import load_context
from inquiry.graph.state import GraphBuilder, InquiryState, RunContext
from inquiry.graph.supervisor import DESTINATIONS, NEXT, make_supervisor
from inquiry.llm.client import LLMClient
from inquiry.tools.base import ToolServices

AGENTS: tuple[AgentConfig, ...] = (INQUIRY, KNOWLEDGE, REPORT, NUTRITION, GENERAL)


def shared_declarations(agents: tuple[AgentConfig, ...]) -> tuple[dict[str, Any], ...]:
    """Union of all specialists' tool declarations, first occurrence wins, stable order."""
    seen: dict[str, dict[str, Any]] = {}
    for cfg in agents:
        for decl in cfg.declarations:
            seen.setdefault(decl["name"], decl)
    return tuple(seen.values())


def build_graph(
    llm: LLMClient, settings: Settings, documents: DocumentRepo | None = None
) -> GraphBuilder:
    builder: GraphBuilder = StateGraph(InquiryState, context_schema=RunContext)
    declared = shared_declarations(AGENTS) if settings.tool_declarations == "shared" else None
    services = ToolServices(llm=llm, settings=settings, documents=documents)
    builder.add_node("load_context", load_context)
    builder.add_node("supervisor", make_supervisor(llm, settings), destinations=NEXT)
    builder.add_node("compose", make_compose(llm, settings), destinations=DESTINATIONS)
    builder.add_node("emergency", emergency)
    for cfg in AGENTS:
        add_agent(builder, cfg, llm, settings, declared, services)
    builder.add_edge(START, "load_context")
    builder.add_edge("load_context", "supervisor")
    builder.add_edge("emergency", END)
    return builder
