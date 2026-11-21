"""Specialist factory: each agent is a `call_model` ⇄ `run_tools` node pair in the main graph.

Why node pairs instead of compiled subgraphs: with a plain append-only `messages`
channel (no message IDs), a subgraph node returns its *full* state and the parent
reducer appends history twice; and a `Command(graph=Command.PARENT)` handoff drops the
subgraph's pending writes, leaving an orphan function_response with no function_call.
Both were reproduced against langgraph 1.2.24 (see docs/architecture.md §3.4).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import Command
from pydantic import ValidationError

from inquiry.config import LLMRole, Settings
from inquiry.graph.state import GraphBuilder, InquiryState, RunContext, add_message
from inquiry.llm.client import LLMClient, LLMError
from inquiry.llm.history import last_user_text, render_for_agent
from inquiry.safety import templates
from inquiry.tools.base import Tool, ToolResult

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentConfig:
    name: LLMRole
    system_prompt: str  # frozen constant (invariant 2)
    tools: tuple[Tool, ...]
    declarations: tuple[dict[str, Any], ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "declarations", tuple(t.declaration() for t in self.tools))

    @property
    def tool_node(self) -> str:
        return f"{self.name}_tools"

    def tool(self, name: str) -> Tool | None:
        return next((t for t in self.tools if t.name == name), None)


def next_step(state: InquiryState) -> Literal["tools", "done"]:
    return "tools" if state.get("last_finish") == "tools" else "done"


def add_agent(builder: GraphBuilder, cfg: AgentConfig, llm: LLMClient, settings: Settings) -> None:
    async def call_model(state: InquiryState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        writer = runtime.stream_writer
        user_text = last_user_text(state.get("message_meta", []))
        over_budget = state.get("tool_rounds", 0) >= settings.max_tool_rounds

        def canned(kind: str, event: str) -> dict[str, Any]:
            text = templates.fallback(
                kind, user_text, emergency_number=runtime.context.emergency_number
            )
            writer({"type": event, "agent": cfg.name, "text": text, "kind": kind})
            return add_message(
                {"role": "model", "parts": [{"text": text}]}, agent=cfg.name, kind="fallback"
            ) | {"last_finish": "done", "active_agent": cfg.name}

        try:
            turn = await llm.stream_turn(
                label=cfg.name,
                model=settings.model_for(cfg.name),
                system=cfg.system_prompt,
                tools=cfg.declarations,
                contents=render_for_agent(state.get("messages", [])),
                thinking=settings.thinking_for(cfg.name),
                tool_mode="NONE" if over_budget else "AUTO",
                on_text=lambda t: writer({"type": "token", "agent": cfg.name, "text": t}),
            )
        except LLMError as e:
            log.warning("agent=%s llm error kind=%s", cfg.name, e.kind)
            return canned(e.kind, "error")

        if turn.outcome in ("blocked", "error"):
            # Partial output (if any) is discarded, never persisted; the UI is told to
            # replace what it streamed.
            log.warning("agent=%s outcome=%s finish=%s", cfg.name, turn.outcome, turn.finish_reason)
            return canned("blocked" if turn.outcome == "blocked" else "unavailable", "replace")

        return add_message(turn.content, agent=cfg.name, kind="model") | {
            "last_finish": "tools" if turn.function_calls else "done",
            "active_agent": cfg.name,
        }

    async def run_tools(state: InquiryState, runtime: Runtime[RunContext]) -> Command[str]:
        last = state.get("messages", [])[-1]
        calls = [p["function_call"] for p in last.get("parts", []) if "function_call" in p]
        responses: list[dict[str, Any]] = []
        handoff: str | None = None

        for call in calls:
            name = call.get("name", "")
            tool = cfg.tool(name)
            if tool is None:
                result = ToolResult(error=f"Unknown tool: {name}")
            else:
                try:
                    args = tool.args_model.model_validate(call.get("args") or {})
                except ValidationError as e:
                    result = ToolResult(error=f"Invalid arguments: {e.errors(include_url=False)}")
                else:
                    try:
                        result = await tool.handler(args, state, runtime)
                    except Exception as e:  # report, never drop (invariant 12)
                        log.exception("tool %s failed", name)
                        result = ToolResult(error=f"Tool failed: {type(e).__name__}")
            writer = runtime.stream_writer
            writer(
                {
                    "type": "tool",
                    "agent": cfg.name,
                    "name": name,
                    "status": "error" if result.error else "ok",
                }
            )
            fr: dict[str, Any] = {"name": name, "response": result.response()}
            if call.get("id"):
                fr["id"] = call["id"]
            responses.append({"function_response": fr})
            handoff = handoff or result.handoff

        # All responses for one model turn go back in ONE user Content (invariant 12).
        update = add_message({"role": "user", "parts": responses}, agent=cfg.name, kind="tool")
        update["tool_rounds"] = state.get("tool_rounds", 0) + 1
        if handoff is not None:
            update |= {"hops": state.get("hops", 0) + 1, "handoff_reason": handoff}
            return Command(goto="supervisor", update=update)
        return Command(goto=cfg.name, update=update)

    builder.add_node(cfg.name, call_model)
    builder.add_node(cfg.tool_node, run_tools, destinations=(cfg.name, "supervisor"))
    builder.add_conditional_edges(cfg.name, next_step, {"tools": cfg.tool_node, "done": END})
