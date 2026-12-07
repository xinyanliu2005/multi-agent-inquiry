"""Graph state, run context and reducers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Literal, NotRequired, TypedDict

if TYPE_CHECKING:
    from langgraph.graph import StateGraph

AgentName = Literal["inquiry", "knowledge", "report", "general"]
MessageKind = Literal["user", "model", "tool", "emergency", "fallback"]
# Outcome of the patient's confirmation for a gated tool call.
Decision = Literal["approved", "declined", "unchanged"]


def append_only(left: list[Any] | None, right: list[Any] | Any | None) -> list[Any]:
    """The only way `messages` / `message_meta` change: append (invariant 1)."""
    base = list(left or [])
    if right is None:
        return base
    return base + (right if isinstance(right, list) else [right])


class Attachment(TypedDict):
    id: str
    filename: str
    pages: int


class TurnInput(TypedDict):
    text: str
    attachments: list[Attachment]  # validated (owned, ready) by the API before the run
    agent: NotRequired[str | None]  # specialist the UI asked for (validated by the API)


class PendingTurn(TypedDict):
    """The patient's turn as load_context composed it, before routing. `compose` appends it
    (plus the routed agent's prefetched data) once the destination is known."""

    parts: list[dict[str, Any]]  # context parts (tagged data), without the patient's text
    text: str
    attachments: list[dict[str, str]]  # [{id, filename}] for the UI


class ContextWindow(TypedDict):
    """Compaction of a long thread. Requests send a synthetic first user Content (the
    original <patient_context>, this summary, and messages[start]'s own parts) followed by
    messages[start + 1:]. `start` is always a patient turn, so no current-turn function
    call loses its thought signature, and the window only moves forward. Derived
    deterministically from state, so the sent prefix is stable between compactions."""

    start: int
    summary: str
    turns: int  # patient turns folded into the summary so far


class InquiryState(TypedDict, total=False):
    # Gemini Content dicts (JSON mode), exactly as sent to / received from the API.
    messages: Annotated[list[dict[str, Any]], append_only]
    # Parallel to `messages`: {"agent", "kind", "text"?}. Kept outside the Content because
    # the API rejects unknown keys, and because the UI needs the user's raw text without
    # the patient-context part that load_context prepends on the first turn.
    message_meta: Annotated[list[dict[str, Any]], append_only]
    turn_input: TurnInput | None  # graph input for a new turn; consumed by load_context
    route: dict[str, Any] | None  # last routing decision
    active_agent: str | None
    last_finish: Literal["tools", "done"] | None
    hops: int  # supervisor re-entries this turn (handoffs)
    tool_rounds: int  # tool rounds this turn
    handoff_reason: str | None
    # Patient decisions for confirmation-gated calls in the last model turn, keyed by call
    # key: "approved" | "declined" | "unchanged". Written by {agent}_confirm.
    confirmations: dict[str, Decision] | None
    context_loaded: bool  # long-term memory injected into this thread?
    # Health record entries this conversation has seen (id -> [section, updated_at]), so
    # load_context can say which sections the patient changed mid-conversation.
    record_seen: dict[str, list[str]]
    pending_attachments: list[str]  # document ids attached to this turn
    requested_agent: str | None  # this turn's TurnInput.agent, for the supervisor
    pending_turn: PendingTurn | None  # composed by load_context, appended by compose
    prefetched: str | None  # agent whose data compose put into this turn's user Content
    handoff_to: str | None  # specialist named by the last handoff (skips the router)
    window: ContextWindow | None  # compaction window (None: the whole thread is sent)
    last_prompt_tokens: int  # prompt size of the latest specialist call (compaction trigger)


@dataclass(frozen=True)
class RunContext:
    """Per-run context (context_schema). Comes from auth on every request, is never
    checkpointed, and can't be forged by the model (invariant 7)."""

    user_id: str
    session_id: str
    locale: str = "en-US"
    emergency_number: str = "911"
    crisis_hotline: str = "988"


type GraphBuilder = StateGraph[InquiryState, RunContext, InquiryState, InquiryState]


def add_message(
    content: dict[str, Any], *, agent: str | None, kind: MessageKind, text: str | None = None
) -> dict[str, Any]:
    """State update appending one message plus its parallel meta entry."""
    meta: dict[str, Any] = {"agent": agent, "kind": kind}
    if text is not None:
        meta["text"] = text
    return {"messages": [content], "message_meta": [meta]}
