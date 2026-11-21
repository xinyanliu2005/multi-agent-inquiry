from __future__ import annotations

import base64
import itertools
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from inquiry.config import Settings
from inquiry.graph.builder import build_graph
from inquiry.graph.state import InquiryState, RunContext
from inquiry.llm.client import LLMError, ModelTurn

T = TypeVar("T", bound=BaseModel)
_sig = itertools.count(1)


def sig() -> str:
    return base64.b64encode(f"sig-{next(_sig)}".encode()).decode()


def text_turn(text: str, *, signed: bool = True) -> ModelTurn:
    parts: list[dict[str, Any]] = [{"text": text}]
    if signed:
        parts.append({"text": "", "thought_signature": sig()})
    return ModelTurn({"role": "model", "parts": parts}, "STOP", "ok", "fake")


def call_turn(name: str, args: dict[str, Any], *, call_id: str = "c1") -> ModelTurn:
    part = {
        "function_call": {"id": call_id, "name": name, "args": args},
        "thought_signature": sig(),
    }
    return ModelTurn({"role": "model", "parts": [part]}, "STOP", "ok", "fake")


@dataclass
class FakeLLM:
    """Scripted LLMClient. `routes` feed the supervisor; `turns[agent]` feed specialists.
    A value that is an Exception is raised instead of returned."""

    routes: deque[Any] = field(default_factory=deque)
    turns: dict[str, deque[Any]] = field(default_factory=lambda: defaultdict(deque))
    calls: list[dict[str, Any]] = field(default_factory=list)
    configured: bool = False

    def route(self, agent: str, risk: str = "medium") -> FakeLLM:
        self.routes.append({"agent": agent, "risk_level": risk, "reason": "test"})
        return self

    def reply(self, agent: str, *turns: ModelTurn | Exception) -> FakeLLM:
        self.turns[agent].extend(turns)
        return self

    def calls_for(self, label: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["label"] == label]

    async def stream_turn(
        self,
        *,
        label: str,
        model: str,
        system: str,
        tools: Sequence[dict[str, Any]],
        contents: list[dict[str, Any]],
        thinking: str,
        on_text: Callable[[str], None],
        tool_mode: str = "AUTO",
    ) -> ModelTurn:
        self.calls.append(
            {
                "label": label,
                "model": model,
                "system": system,
                "tools": list(tools),
                "contents": list(contents),
                "tool_mode": tool_mode,
            }
        )
        if not self.turns[label]:
            raise AssertionError(f"no scripted turn left for {label}")
        turn = self.turns[label].popleft()
        if isinstance(turn, Exception):
            raise turn
        for p in turn.content["parts"]:
            if p.get("text"):
                on_text(p["text"])
        return turn

    async def generate_json(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        schema: type[T],
        thinking: str,
    ) -> T:
        self.calls.append(
            {"label": label, "model": model, "system": system, "contents": list(contents)}
        )
        if not self.routes:
            raise AssertionError("no scripted route left")
        value = self.routes.popleft()
        if isinstance(value, Exception):
            raise value
        return schema.model_validate(value)


@pytest.fixture
def settings() -> Settings:
    values: dict[str, Any] = {"_env_file": None, "gemini_api_key": None}  # ignore local .env
    return Settings(**values)


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def store() -> InMemoryStore:
    return InMemoryStore()


@pytest.fixture
def graph(fake_llm: FakeLLM, settings: Settings, store: InMemoryStore):
    return build_graph(fake_llm, settings).compile(checkpointer=InMemorySaver(), store=store)


def ctx(user: str = "u1", session: str = "s1") -> RunContext:
    return RunContext(user_id=user, session_id=session)


def cfg(session: str = "s1") -> RunnableConfig:
    return {"configurable": {"thread_id": session}, "recursion_limit": 25}


def turn_input(text: str) -> InquiryState:
    return {"turn_input": {"text": text, "attachments": []}}


__all__ = ["FakeLLM", "LLMError", "call_turn", "cfg", "ctx", "text_turn", "turn_input"]
