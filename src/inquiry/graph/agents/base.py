"""Specialist factory: each agent is a node group in the main graph.

    {agent}          call_model: stream one Gemini turn, append it
    {agent}_confirm  only for agents with confirmation-gated tools: interrupt() for consent
    {agent}_tools    run_tools: execute every call, return ONE function_response Content

Why node groups instead of compiled subgraphs: with a plain append-only `messages`
channel (no message IDs), a subgraph node returns its *full* state and the parent
reducer appends history twice; and a `Command(graph=Command.PARENT)` handoff drops the
subgraph's pending writes, leaving an orphan function_response with no function_call.
Both were reproduced against langgraph 1.2.24 (see docs/architecture.md §3.4).
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.graph import END
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, ValidationError

from inquiry.config import LLMRole, Settings
from inquiry.graph.state import GraphBuilder, InquiryState, RunContext, add_message
from inquiry.llm.client import LLMClient, LLMError
from inquiry.llm.history import last_user_text, render_for_agent
from inquiry.safety import templates
from inquiry.tools.base import Decision, Tool, ToolContext, ToolResult, ToolServices

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class AgentConfig:
    name: LLMRole
    system_prompt: str  # frozen constant (invariant 2)
    tools: tuple[Tool, ...]  # what this agent may EXECUTE
    # If set, the agent's first model call in a turn MUST call one of these tools
    # (Gemini function-calling mode ANY), e.g. look something up before answering.
    must_start_with: tuple[str, ...] = ()
    # Tools withheld from the agent's first call when compose already prefetched its data
    # (Gemini mode VALIDATED: answer in text or call any other declared tool), so it can't
    # spend a round trip re-running the lookup it was given.
    prefetch_excludes: tuple[str, ...] = ()
    declarations: tuple[dict[str, Any], ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "declarations", tuple(t.declaration() for t in self.tools))

    @property
    def tool_node(self) -> str:
        return f"{self.name}_tools"

    @property
    def confirm_node(self) -> str:
        return f"{self.name}_confirm"

    @property
    def has_gated_tools(self) -> bool:
        return any(t.needs_confirmation for t in self.tools)

    def tool(self, name: str) -> Tool | None:
        return next((t for t in self.tools if t.name == name), None)


def function_calls(content: dict[str, Any]) -> list[dict[str, Any]]:
    return [p["function_call"] for p in content.get("parts", []) if "function_call" in p]


def call_key(index: int, call: dict[str, Any]) -> str:
    """Stable id for a call within one model turn (Gemini ids are optional)."""
    return str(call.get("id") or f"#{index}")


def acted_this_turn(state: InquiryState, agent: str) -> bool:
    """Has `agent` already produced a model message since the patient's last message?"""
    for meta in reversed(state.get("message_meta", [])):
        if meta.get("kind") == "user":
            return False
        if meta.get("agent") == agent and meta.get("kind") == "model":
            return True
    return False


def usage_of(usage: dict[str, Any]) -> dict[str, Any]:
    """Token counts of one model call, compactly (for message_meta and compaction)."""
    keys = {
        "prompt": "prompt_token_count",
        "cached": "cached_content_token_count",
        "out": "candidates_token_count",
        "thoughts": "thoughts_token_count",
    }
    return {k: int(usage[v]) for k, v in keys.items() if usage.get(v) is not None}


def next_step(state: InquiryState) -> Literal["tools", "confirm", "done"]:
    finish = state.get("last_finish")
    return finish if finish in ("tools", "confirm") else "done"


def add_agent(
    builder: GraphBuilder,
    cfg: AgentConfig,
    llm: LLMClient,
    settings: Settings,
    declarations: tuple[dict[str, Any], ...] | None = None,
    services: ToolServices | None = None,
) -> None:
    """`declarations` are the tools DECLARED to the model (all specialists' tools in
    "shared" mode); `cfg.tools` are the tools this agent may EXECUTE."""
    declared = declarations if declarations is not None else cfg.declarations

    def parsed(call: dict[str, Any]) -> tuple[Tool | None, BaseModel | None]:
        tool = cfg.tool(call.get("name", ""))
        if tool is None:
            return None, None
        try:
            return tool, tool.args_model.model_validate(call.get("args") or {})
        except ValidationError:
            return tool, None

    async def call_model(state: InquiryState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        writer = runtime.stream_writer
        user_text = last_user_text(state.get("message_meta", []))
        over_budget = state.get("tool_rounds", 0) >= settings.max_tool_rounds
        tool_mode: Literal["AUTO", "NONE", "ANY", "VALIDATED"] = "NONE" if over_budget else "AUTO"
        allowed: tuple[str, ...] = ()
        # A forced first lookup is pointless when compose already put this agent's data in
        # the patient's turn (prefetch): the first call can answer straight away.
        if (
            cfg.must_start_with
            and not over_budget
            and state.get("prefetched") != cfg.name
            and not acted_this_turn(state, cfg.name)
        ):
            tool_mode, allowed = "ANY", cfg.must_start_with
        elif (
            cfg.prefetch_excludes
            and not over_budget
            and state.get("prefetched") == cfg.name
            and not acted_this_turn(state, cfg.name)
        ):
            tool_mode = "VALIDATED"
            allowed = tuple(d["name"] for d in declared if d["name"] not in cfg.prefetch_excludes)

        def canned(kind: str, event: str, detail: str) -> dict[str, Any]:
            text = templates.fallback(
                kind, user_text, emergency_number=runtime.context.emergency_number
            )
            writer({"type": event, "agent": cfg.name, "text": text, "kind": kind})
            update = add_message(
                {"role": "model", "parts": [{"text": text}]}, agent=cfg.name, kind="fallback"
            )
            # Why the turn failed, kept beside the message (never sent to the model) so a
            # failure can be diagnosed from the checkpoint after the server log is gone.
            update["message_meta"][0]["error"] = f"{kind}: {detail}"[:300]
            return update | {"last_finish": "done", "active_agent": cfg.name}

        try:
            turn = await llm.stream_turn(
                label=cfg.name,
                model=settings.model_for(cfg.name),
                system=cfg.system_prompt,
                tools=declared,
                contents=render_for_agent(state.get("messages", []), state.get("window")),
                thinking=settings.thinking_for(cfg.name),
                tool_mode=tool_mode,
                allowed_tools=allowed,
                on_text=lambda t: writer({"type": "token", "agent": cfg.name, "text": t}),
            )
        except LLMError as e:
            log.warning("agent=%s llm error kind=%s detail=%s", cfg.name, e.kind, e.detail)
            return canned(e.kind, "error", e.detail)
        except Exception as e:
            # Last resort: every turn must still end with a model message (invariant 14).
            log.exception("agent=%s unexpected LLM failure", cfg.name)
            return canned("unavailable", "error", f"unexpected {type(e).__name__}")

        if turn.outcome in ("blocked", "error"):
            # Partial output (if any) is discarded, never persisted; the UI is told to
            # replace what it streamed.
            log.warning("agent=%s outcome=%s finish=%s", cfg.name, turn.outcome, turn.finish_reason)
            return canned(
                "blocked" if turn.outcome == "blocked" else "unavailable",
                "replace",
                f"{turn.model}: {turn.outcome} {turn.finish_reason}",
            )

        finish: str = "done"
        if turn.function_calls:
            gated = any(
                (t := cfg.tool(c.get("name", ""))) is not None and t.needs_confirmation
                for c in turn.function_calls
            )
            finish = "confirm" if gated else "tools"
        update = add_message(turn.content, agent=cfg.name, kind="model")
        usage = usage_of(turn.usage)
        # Context-size telemetry beside the message (never sent to the model).
        update["message_meta"][0]["usage"] = {**usage, "model": turn.model}
        return update | {
            "last_finish": finish,
            "active_agent": cfg.name,
            "confirmations": None,
            "last_prompt_tokens": int(usage.get("prompt", state.get("last_prompt_tokens", 0))),
        }

    async def confirm(state: InquiryState, runtime: Runtime[RunContext]) -> dict[str, Any]:
        """Ask the patient about each gated call. Nothing here has side effects, because
        the whole node re-runs on every resume (invariant 11); resume values are matched
        to interrupt() calls by order."""
        decisions: dict[str, Decision] = {}
        for i, call in enumerate(function_calls(state.get("messages", [])[-1])):
            tool, args = parsed(call)
            if tool is None or not tool.needs_confirmation or args is None:
                continue  # invalid/unknown calls are reported by run_tools instead
            key = call_key(i, call)
            ctx = ToolContext(state=state, runtime=runtime, call_key=key, services=services)
            pre = await tool.precheck(args, ctx) if tool.precheck else None
            if pre is not None:
                decisions[key] = pre
                continue
            payload = tool.confirm_payload(args) if tool.confirm_payload else {"tool": tool.name}
            approved = interrupt({**payload, "agent": cfg.name, "call": key})
            decisions[key] = "approved" if approved is True else "declined"
        return {"confirmations": decisions}

    async def run_tools(state: InquiryState, runtime: Runtime[RunContext]) -> Command[str]:
        calls = function_calls(state.get("messages", [])[-1])
        decisions = state.get("confirmations") or {}
        writer = runtime.stream_writer

        async def execute(i: int, call: dict[str, Any]) -> ToolResult:
            name = call.get("name", "")
            key = call_key(i, call)
            tool = cfg.tool(name)
            if tool is None:
                result = ToolResult(
                    error=f"Tool '{name}' is not available to you. If the request needs "
                    "it, call handoff so the right specialist can help."
                )
            else:
                try:
                    args = tool.args_model.model_validate(call.get("args") or {})
                except ValidationError as e:
                    result = ToolResult(error=f"Invalid arguments: {e.errors(include_url=False)}")
                else:
                    ctx = ToolContext(
                        state=state,
                        runtime=runtime,
                        call_key=key,
                        decision=decisions.get(key),
                        services=services,
                    )
                    try:
                        result = await tool.handler(args, ctx)
                    except Exception as e:  # report, never drop (invariant 12)
                        log.exception("tool %s failed", name)
                        result = ToolResult(error=f"Tool failed: {type(e).__name__}")
            status = "error" if result.error else "ok"
            writer({"type": "tool", "agent": cfg.name, "name": name, "status": status})
            return result

        # Calls in one round are independent lookups (MedlinePlus, the store, an
        # ask_report side call), so they run concurrently; consent-gated writes run one
        # at a time after them. Responses keep the calls' order either way.
        results: dict[int, ToolResult] = {}
        gated = {
            i
            for i, c in enumerate(calls)
            if (t := cfg.tool(c.get("name", ""))) is not None and t.needs_confirmation
        }
        free = [i for i in range(len(calls)) if i not in gated]
        for i, result in zip(
            free, await asyncio.gather(*(execute(i, calls[i]) for i in free)), strict=True
        ):
            results[i] = result
        for i in sorted(gated):
            results[i] = await execute(i, calls[i])

        responses: list[dict[str, Any]] = []
        handoff: str | None = None
        handoff_to: str | None = None
        for i, call in enumerate(calls):
            result = results[i]
            fr: dict[str, Any] = {"name": call.get("name", ""), "response": result.response()}
            if call.get("id"):
                fr["id"] = call["id"]
            responses.append({"function_response": fr})
            if handoff is None and result.handoff is not None:
                handoff, handoff_to = result.handoff, result.handoff_to

        # All responses for one model turn go back in ONE user Content (invariant 12).
        update = add_message({"role": "user", "parts": responses}, agent=cfg.name, kind="tool")
        update["tool_rounds"] = state.get("tool_rounds", 0) + 1
        update["confirmations"] = None
        if handoff is not None:
            update |= {
                "hops": state.get("hops", 0) + 1,
                "handoff_reason": handoff,
                "handoff_to": handoff_to,
            }
            return Command(goto="supervisor", update=update)
        return Command(goto=cfg.name, update=update)

    builder.add_node(cfg.name, call_model)
    builder.add_node(cfg.tool_node, run_tools, destinations=(cfg.name, "supervisor"))
    routes: dict[Hashable, str] = {"tools": cfg.tool_node, "done": END}
    if cfg.has_gated_tools:
        builder.add_node(cfg.confirm_node, confirm)
        builder.add_edge(cfg.confirm_node, cfg.tool_node)
        routes["confirm"] = cfg.confirm_node
    else:
        routes["confirm"] = cfg.tool_node  # unreachable: no gated tool can be permitted
    builder.add_conditional_edges(cfg.name, next_step, routes)
