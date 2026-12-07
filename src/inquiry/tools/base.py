"""Client-side tool plumbing: a typed args model, an async handler, a frozen declaration."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langgraph.runtime import Runtime
from pydantic import BaseModel

from inquiry.config import Settings
from inquiry.db.documents import DocumentRepo
from inquiry.graph.state import Decision, InquiryState, RunContext
from inquiry.llm.client import LLMClient, json_schema_for

__all__ = ["Decision", "Tool", "ToolContext", "ToolResult", "ToolServices"]


@dataclass(frozen=True)
class ToolServices:
    """Process-wide dependencies some tools need (wired once in build_graph)."""

    llm: LLMClient
    settings: Settings
    documents: DocumentRepo | None = None  # None outside the API (e.g. LangGraph Studio)


@dataclass(frozen=True)
class ToolResult:
    output: Any = None
    error: str | None = None
    handoff: str | None = None  # set by `handoff`: reason to return to the supervisor
    handoff_to: str | None = None  # the specialist `handoff` named, if it named one

    def response(self) -> dict[str, Any]:
        # Gemini convention: "output" for results, "error" for failures. Failures are
        # reported, never dropped (invariant 12).
        return {"error": self.error} if self.error is not None else {"output": self.output}


@dataclass(frozen=True)
class ToolContext:
    state: InquiryState
    runtime: Runtime[RunContext]
    call_key: str  # stable id of this call within the turn (call id or index)
    decision: Decision | None = None  # only for confirmation-gated tools
    services: ToolServices | None = None


Handler = Callable[[Any, ToolContext], Awaitable[ToolResult]]
# Decides, before any interrupt, whether a gated call needs the patient at all
# (e.g. the fact is already on file). Must be side-effect free (invariant 11).
Precheck = Callable[[Any, ToolContext], Awaitable[Decision | None]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler
    # Confirmation-gated: the agent's `{agent}_confirm` node asks the patient (interrupt)
    # before `run_tools` executes the call with the recorded decision.
    needs_confirmation: bool = False
    precheck: Precheck | None = None
    confirm_payload: Callable[[Any], dict[str, Any]] | None = None

    def declaration(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters_json_schema": json_schema_for(self.args_model),
        }
