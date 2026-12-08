from __future__ import annotations

import base64
import itertools
import logging
import uuid
from collections import defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from pydantic import BaseModel

from inquiry.config import Settings
from inquiry.db.documents import Document
from inquiry.graph.builder import build_graph
from inquiry.graph.state import InquiryState, RunContext
from inquiry.llm.client import LLMError, ModelTurn, UploadedFile
from inquiry.observability import QUIET_LOGGERS, RequestIdFilter, configure_logging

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
    files_api: bool = True
    extractions: deque[Any] = field(default_factory=deque)  # generate_json(label="extraction")
    estimates: deque[Any] = field(default_factory=deque)  # generate_json(label="*_estimate")
    summaries: deque[Any] = field(default_factory=deque)  # generate_json(label="title"|"episode")
    texts: deque[Any] = field(default_factory=deque)  # generate_text
    uploads: list[dict[str, Any]] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)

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
        allowed_tools: Sequence[str] = (),
    ) -> ModelTurn:
        self.calls.append(
            {
                "label": label,
                "model": model,
                "system": system,
                "tools": list(tools),
                "contents": list(contents),
                "tool_mode": tool_mode,
                "allowed_tools": list(allowed_tools),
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
        max_output_tokens: int | None = None,
    ) -> T:
        self.calls.append(
            {"label": label, "model": model, "system": system, "contents": list(contents)}
        )
        if label == "extraction":
            queue = self.extractions
        elif label.endswith("_estimate"):
            queue = self.estimates
        elif label in ("title", "episode", "visit_summary"):
            queue = self.summaries
        else:
            queue = self.routes
        if not queue:
            raise AssertionError(f"no scripted {label} result left")
        value = queue.popleft()
        if isinstance(value, Exception):
            raise value
        return schema.model_validate(value)

    async def generate_text(
        self,
        *,
        label: str,
        model: str,
        system: str,
        contents: list[dict[str, Any]],
        thinking: str,
    ) -> str:
        self.calls.append(
            {"label": label, "model": model, "system": system, "contents": list(contents)}
        )
        if not self.texts:
            raise AssertionError("no scripted text left")
        value = self.texts.popleft()
        if isinstance(value, Exception):
            raise value
        return value

    async def upload_file(self, *, data: bytes, mime_type: str, display_name: str) -> UploadedFile:
        n = len(self.uploads) + 1
        self.uploads.append(
            {"bytes": len(data), "mime_type": mime_type, "display_name": display_name}
        )
        if not self.files_api:  # Vertex AI: no Files API, the bytes go inline
            return UploadedFile.inline(data, mime_type)
        return UploadedFile(
            uri=f"https://fake.example/files/f{n}",
            name=f"files/f{n}",
            mime_type=mime_type,
            expires_at=datetime.now(UTC) + timedelta(hours=48),
        )

    async def delete_file(self, name: str) -> None:
        self.deleted.append(name)


class FakeDocs:
    """In-memory DocumentRepo (same ownership semantics as PgDocumentRepo)."""

    def __init__(self) -> None:
        self.rows: dict[uuid.UUID, Document] = {}

    async def create(
        self,
        *,
        user_id: str,
        session_id: uuid.UUID | None,
        filename: str,
        sha256: str,
        pages: int,
        content: bytes,
    ) -> Document:
        doc = Document(
            id=uuid.uuid4(),
            user_id=user_id,
            session_id=session_id,
            filename=filename,
            sha256=sha256,
            pages=pages,
            mime_type="application/pdf",
            status="processing",
            error=None,
            file_uri=None,
            file_name=None,
            file_expires_at=None,
            created_at=datetime.now(UTC),
            processed_at=None,
            content=content,
        )
        self.rows[doc.id] = doc
        return doc.model_copy(update={"content": None})

    async def get(
        self, user_id: str, doc_id: uuid.UUID, *, with_content: bool = False
    ) -> Document | None:
        doc = self.rows.get(doc_id)
        if doc is None or doc.user_id != user_id:
            return None
        return doc if with_content else doc.model_copy(update={"content": None})

    async def list_for_user(
        self, user_id: str, session_id: uuid.UUID | None = None, limit: int = 100
    ) -> list[Document]:
        return [
            d
            for d in self.rows.values()
            if d.user_id == user_id and (session_id is None or d.session_id == session_id)
        ][:limit]

    async def set_file(
        self, doc_id: uuid.UUID, *, uri: str, name: str, expires_at: datetime | None
    ) -> None:
        self.rows[doc_id] = self.rows[doc_id].model_copy(
            update={"file_uri": uri, "file_name": name, "file_expires_at": expires_at}
        )

    async def set_status(self, doc_id: uuid.UUID, status: str, error: str | None = None) -> None:
        self.rows[doc_id] = self.rows[doc_id].model_copy(
            update={"status": status, "error": error, "processed_at": datetime.now(UTC)}
        )

    async def delete(self, user_id: str, doc_id: uuid.UUID) -> Document | None:
        doc = await self.get(user_id, doc_id)
        if doc:
            del self.rows[doc_id]
        return doc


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
def docs() -> FakeDocs:
    return FakeDocs()


@pytest.fixture
def graph(fake_llm: FakeLLM, settings: Settings, store: InMemoryStore, docs: FakeDocs):
    return build_graph(fake_llm, settings, docs).compile(checkpointer=InMemorySaver(), store=store)


@pytest.fixture
def app_logging(caplog: pytest.LogCaptureFixture):
    saved = {n: logging.getLogger(n).level for n in QUIET_LOGGERS}
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    configure_logging(logging.DEBUG)
    caplog.handler.addFilter(RequestIdFilter())
    caplog.set_level(logging.DEBUG)
    yield caplog
    root.handlers, root.level = handlers, level
    for name, lvl in saved.items():
        logging.getLogger(name).setLevel(lvl)


def ctx(user: str = "u1", session: str = "s1") -> RunContext:
    return RunContext(user_id=user, session_id=session)


def cfg(session: str = "s1") -> RunnableConfig:
    return {"configurable": {"thread_id": session}, "recursion_limit": 25}


def turn_input(text: str) -> InquiryState:
    return {"turn_input": {"text": text, "attachments": []}}


__all__ = ["FakeDocs", "FakeLLM", "LLMError", "call_turn", "cfg", "ctx", "text_turn", "turn_input"]
