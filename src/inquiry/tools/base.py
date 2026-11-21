"""Client-side tool plumbing: a typed args model, an async handler, a frozen declaration."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from langgraph.runtime import Runtime
from pydantic import BaseModel

from inquiry.graph.state import InquiryState, RunContext
from inquiry.llm.client import json_schema_for


@dataclass(frozen=True)
class ToolResult:
    output: Any = None
    error: str | None = None
    handoff: str | None = None  # set by `handoff`: reason to return to the supervisor

    def response(self) -> dict[str, Any]:
        # Gemini convention: "output" for results, "error" for failures. Failures are
        # reported, never dropped (invariant 12).
        return {"error": self.error} if self.error is not None else {"output": self.output}


Handler = Callable[[Any, InquiryState, Runtime[RunContext]], Awaitable[ToolResult]]


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler

    def declaration(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters_json_schema": json_schema_for(self.args_model),
        }
