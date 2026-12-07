# LangGraph Walkthrough and Technical Value

How each LangGraph concept maps onto this project, followed by what the project demonstrates technically. The snippets are condensed from the real code in `src/inquiry/` (`langgraph` 1.2.24, `langgraph-checkpoint-postgres` 3.2.1, `google-genai` 3.6.1). The design itself is in [architecture.md](architecture.md).

---

## Part 1: Why LangGraph for this system

An LLM app with one prompt and one call doesn't need a framework. This system does, because it needs all of the following at once:

| Need | Hand-rolled loop | LangGraph |
|---|---|---|
| Several agents with explicit routing | if/else spaghetti, hidden control flow | Nodes + edges + `Command`: control flow is a visible, testable graph |
| Agent ⇄ tool loops that must terminate | manual `while` + counters | Cycles in the graph + `recursion_limit` |
| Conversations that survive restarts | serialize state yourself, after every step | **Checkpointer** saves state after every step automatically |
| Browse history, regenerate an answer | build versioning yourself | `get_state_history` + fork from any checkpoint |
| Pause for user consent mid-run, resume later on any server | very hard | `interrupt()` + `Command(resume=...)` |
| Memory across sessions | ad-hoc tables | **Store** with namespaces, search, TTL |
| Token streaming + progress events | custom plumbing | `stream_mode=["custom", "updates"]` |
| Visual debugging | print statements | LangGraph Studio (`langgraph dev`) |

LangGraph is a **runtime for stateful, cyclic workflows**: a state machine with persistence built in. It is deliberately low-level. It doesn't hide prompts or LLM calls, which is why we can call the Gemini SDK directly inside nodes and keep full control over the API, down to the exact bytes of every thought signature.

---

## Part 2: Concepts, mapped to this project

### 2.1 State and reducers (the shared blackboard)

The **state** is a typed dict that every node reads and returns partial updates to. A **reducer** decides how an update merges into the existing value. Without one, the update overwrites the value.

```python
def append_only(left: list | None, right: list | Any | None) -> list:
    """The only way `messages` / `message_meta` change: append (invariant 1)."""
    base = list(left or [])
    if right is None:
        return base
    return base + (right if isinstance(right, list) else [right])


class InquiryState(TypedDict, total=False):
    messages: Annotated[list[dict], append_only]  # Gemini Content dicts
    message_meta: Annotated[list[dict], append_only]  # parallel {agent, kind, text?}
    turn_input: TurnInput | None  # graph input for a new turn
    route: dict | None  # overwrite semantics
    active_agent: str | None
    last_finish: Literal["tools", "done"] | None  # read by the tool-loop edge
    hops: int
    tool_rounds: int
    handoff_reason: str | None
    context_loaded: bool
    pending_attachments: list[str]


@dataclass(frozen=True)
class RunContext:  # per-run context, NOT stored in checkpoints
    user_id: str
    session_id: str
    locale: str = "en-US"
    emergency_number: str = "911"
    crisis_hotline: str = "988"
```

**In this project:** `messages` is the conversation every agent shares, in Gemini's own wire format (`{"role": "user" | "model", "parts": [...]}`). Because the reducer can only append, no node can accidentally rewrite history. That matters for Gemini's thought signatures and for implicit caching ([architecture §8.2](architecture.md#82-the-key-design-problem-one-shared-history-across-agents)). `message_meta` runs in parallel, because the API rejects unknown keys on a `Content`.

### 2.2 Nodes (units of work)

A node is a plain (async) function `(state, runtime) -> partial update`. `Runtime` gives it the run context, the store, and the stream writer.

```python
async def load_context(state: InquiryState, runtime: Runtime[RunContext]) -> dict:
    update = {"hops": 0, "tool_rounds": 0, "handoff_reason": None, "turn_input": None, ...}
    turn = state.get("turn_input")
    if not turn:
        return update  # resume / regenerate: nothing to stage
    parts = []
    if not state.get("context_loaded"):  # first turn: the health record rides along
        context, seen = await render_patient_context(runtime.store, runtime.context.user_id)
        if context:
            parts.append({"text": context})  # "<patient_context>…</patient_context>"
        update |= {"context_loaded": True, "record_seen": seen}
    else:  # later turns: say which record sections the patient changed since
        entries = await list_entries(runtime.store, runtime.context.user_id)
        changed = changed_sections(entries, state.get("record_seen") or {}, session_id)
        if changed:
            parts.append({"text": record_update_note(changed)})  # <health_record_updated>
        update["record_seen"] = record_seen(entries)
    # Staged, not appended: the supervisor routes first, then compose appends it with
    # the routed agent's prefetched data (see 2.3).
    return update | {"pending_turn": {"parts": parts, "text": turn["text"], ...}}
```

**In this project:** `load_context`, `supervisor`, `compose`, `emergency`, and for each specialist `{agent}` (call_model), `{agent}_tools` (run_tools), and for inquiry/report `{agent}_confirm` (consent).

### 2.3 Edges, conditional edges, and `Command` (routing)

- **Static edge:** always go A → B (`START → load_context → supervisor`).
- **Route, then compose.** The supervisor routes the *staged* message and hands over to `compose`, which appends it as one user `Content` plus the routed agent's data: the AI Nutrition Coach's 7-day log, or the Results Guide's attached report extractions. Their first model call can then answer instead of spending a round trip on a lookup (a Coach turn went from two or three model calls to one, measured live 2026-11-28). `compose` also compacts long threads (2.5). Routing before appending is what makes the prefetch possible without ever editing history.
- **Conditional edge:** a function inspects state and returns the next node name (used after `call_model`: tools or done).
- **`Command`:** a node returns *both* a state update *and* where to go next. It's ideal for a supervisor, because the routing decision and its bookkeeping happen in one place.

```python
async def supervisor(state: InquiryState, runtime: Runtime[RunContext]) -> Command[Destination]:
    text = last_user_text(state["message_meta"])
    if state.get("hops", 0) == 0:
        if hit := red_flags.match(text):  # 1. deterministic safety
            return go("emergency", reason="red_flag", category=hit.category)
        if state.get("pending_attachments"):  # 2. deterministic rule
            return go("report", reason="attachment")
    if state.get("hops", 0) >= settings.max_hops:  # 3. loop guard
        return go("general", reason="hop_limit")
    if hops and (to := state.get("handoff_to")) not in (None, state["active_agent"]):
        return go(to, reason="handoff")  # 3b. the handoff named its target: no router call
    try:  # 4. LLM: structured output
        decision = await llm.generate_json(
            label="supervisor", schema=RouteDecision, contents=router_input(state), ...
        )
    except LLMError:  # mid-conversation: stay with the specialist; else the front desk
        return router_down("router_unavailable")
    return go("emergency" if decision.risk_level == "emergency" else decision.agent, ...)
```

The return annotation (or `add_node(..., destinations=...)`) tells LangGraph which nodes are reachable, so the graph renders correctly in Studio and validates at compile time.

### 2.4 Factories instead of subgraphs (and why)

A compiled graph *can* be used as a node inside another graph, and the original design made each specialist a subgraph. In this project that turned out to be wrong, and the reason is worth knowing. Both behaviors below were reproduced against langgraph 1.2.24:

- A subgraph node returns its **entire** final state. With an append-only `messages` channel and no message IDs, the parent reducer appends the whole history again: `['user', 'user', 'model-msg']`.
- A handoff via `Command(graph=Command.PARENT, ...)` applies **only** the command's update. The model message the subgraph wrote a step earlier (the `function_call`) is lost, leaving an orphan `function_response`: `['user', 'handoff-result']`. The Gemini API rejects that.

So each specialist is a **node pair in the main graph**, created by one factory. Adding a fifth agent still means writing a config, not new control flow:

```python
def add_agent(builder: GraphBuilder, cfg: AgentConfig, llm: LLMClient, settings: Settings):
    async def call_model(state, runtime): ...  # stream a Gemini turn, append it
    async def run_tools(state, runtime) -> Command[str]: ...  # all function responses, one Content

    builder.add_node(cfg.name, call_model)
    builder.add_node(cfg.tool_node, run_tools, destinations=(cfg.name, "supervisor"))
    builder.add_conditional_edges(cfg.name, next_step, {"tools": cfg.tool_node, "done": END})
```

**Handoff back to the hub** is now an ordinary `Command` within the same graph:

```python
if handoff is not None:
    return Command(goto="supervisor", update=update | {"hops": hops + 1, "handoff_reason": handoff})
return Command(goto=cfg.name, update=update)  # keep looping
```

### 2.5 Cycles (the agent ⇄ tool loop)

`call_model → run_tools → call_model → ...` is a **cycle**, and graphs that allow cycles are LangGraph's core difference from DAG pipeline tools. Termination comes from the model replying with text and no function calls. Backstops are a per-turn tool budget (after `max_tool_rounds` the model is called with function-calling mode `NONE`) and the `recursion_limit` config. Within one round, `run_tools` runs the calls concurrently (`asyncio.gather`; consent-gated writes one at a time after them) and returns the responses in the calls' order.

**Compaction.** Each reply records its token usage in `message_meta` and `last_prompt_tokens`. When the previous request passed `CONTEXT_COMPACT_TOKENS` (24k by default), `compose` summarizes the older turns on the light model and moves a `window` forward. `render_for_agent` then sends one synthetic first user `Content` (the original `<patient_context>`, the summary, and the window's first patient turn) followed by the later messages unchanged. State stays append-only, and the cut always lands on a patient turn. Gemini validates thought signatures only from the latest patient turn on, and a live test confirms a compacted history with a current-turn tool call is accepted. See [context.md](context.md) §10.

```python
async def call_model(state: InquiryState, runtime: Runtime[RunContext]) -> dict:
    writer = runtime.stream_writer
    try:
        turn = await llm.stream_turn(
            label=cfg.name,
            model=settings.model_for(cfg.name),
            system=cfg.system_prompt,
            tools=cfg.declarations,  # frozen
            contents=render_for_agent(state["messages"], state.get("window")),  # signatures intact
            thinking=settings.thinking_for(cfg.name),
            tool_mode="NONE" if over_budget else "AUTO",
            on_text=lambda t: writer({"type": "token", "agent": cfg.name, "text": t}),
        )
    except LLMError as e:
        return canned(e.kind)  # append a fallback model reply; never raise
    if turn.outcome in ("blocked", "error"):
        return canned("blocked")  # partial output is never persisted
    return add_message(turn.content, agent=cfg.name, kind="model") | {
        "last_finish": "tools" if turn.function_calls else "done",
        "active_agent": cfg.name,
    }
```

### 2.6 Runtime context (`context_schema`)

Some data belongs to the *request*, not the conversation: who the authenticated user is, their locale, the local emergency numbers. `context_schema=RunContext` keeps it out of state and out of checkpoints, and every node reads it from `runtime.context`. The request supplies it fresh each time, so the model can't forge it and it never goes stale in a stored checkpoint.

```python
async for mode, chunk in graph.astream(
    {"turn_input": {"text": text, "attachments": attachment_ids}},
    config={"configurable": {"thread_id": session_id}, "recursion_limit": 25},
    context=RunContext(user_id=current_user, session_id=session_id, locale="en-US"),
    stream_mode=["custom", "updates"],
):
    ...
```

### 2.7 Checkpointer: short-term memory and durable execution

Compiling with a checkpointer makes LangGraph save a snapshot of the full state **after every super-step**, keyed by `thread_id`. That one feature delivers four product capabilities:

```python
checkpointer = AsyncPostgresSaver(pool)  # shares the app's AsyncConnectionPool
graph = build_graph(llm, settings).compile(checkpointer=checkpointer, store=store)
```

| Capability | How |
|---|---|
| **Multi-turn memory** | The next `astream` call with the same `thread_id` starts from the latest snapshot. You send only the *new* turn input. |
| **Durable execution** | A crash mid-turn loses at most the in-flight step, and any worker can continue the thread. API servers stay stateless. (The integration suite restarts the app and continues a conversation.) |
| **History** | `[s async for s in graph.aget_state_history(config)]` returns every snapshot with `metadata.step`, `next`, `created_at`, and `config` (the `checkpoint_id`). |
| **Time travel / regenerate** | `graph.astream(None, snapshot.config)` re-runs from an earlier checkpoint (the one whose `next == ("supervisor",)`) and **forks** a new branch, while the old branch stays in history. |

Session deletion is `await checkpointer.adelete_thread(session_id)`. Write timing is tunable with `durability=` (`"async"` by default, or `"sync"` / `"exit"`).

Thought signatures survive this round trip because state holds JSON-mode dicts (`part.model_dump(mode="json", exclude_none=True)`), where signatures are base64 strings the SDK decodes back to the same bytes.

### 2.8 Store: long-term memory

The checkpointer is scoped to one thread. The **Store** is a key-value document store organized by **namespaces** (tuples) that any thread can read, which makes it the "remembers you next time" layer.

```python
store = AsyncPostgresStore(
    pool
)  # Phase 5: index=PostgresIndexConfig(...) with gemini-embedding-001

ns = ("patients", user_id, "profile")  # the health record: one item per entry
await store.aput(
    ns,
    "allergies-3f9c1a7b20",
    {"section": "allergies", "text": "penicillin", "source": "patient_entered", ...},
)
entries = await store.asearch(ns, limit=200)
items = await store.asearch(("patients", user_id, "episodes"), limit=3)
```

**Two layers working together:** a new session has an empty checkpoint history, but `load_context` pulls the health record and recent episodes from the Store into the first user turn, so the assistant already knows the patient. Within a conversation, the agents read the current record with the `get_health_record` tool, a plain Store read scoped by `runtime.context.user_id`.

### 2.9 Human-in-the-loop: `interrupt()` and `Command(resume=...)`

`interrupt(payload)` pauses the graph *inside a node*, checkpoints, and surfaces `payload` to the caller. The run resumes when the caller sends `Command(resume=value)`, even hours later and on a different server. The node then **re-runs from the top**, and each `interrupt()` call returns its resume value in order. So the confirm node does nothing but ask: it records decisions, and the actual save happens later in `run_tools`.

```python
async def confirm(state: InquiryState, runtime: Runtime[RunContext]) -> dict:
    decisions = {}
    for i, call in enumerate(function_calls(state["messages"][-1])):
        tool, args = parsed(call)  # only this agent's valid, confirmation-gated calls
        if tool is None or not tool.needs_confirmation or args is None:
            continue
        key = call_key(i, call)
        if pre := await tool.precheck(args, ctx):  # read-only: "already on file"?
            decisions[key] = pre
            continue
        approved = interrupt({**tool.confirm_payload(args), "agent": cfg.name, "call": key})
        decisions[key] = "approved" if approved is True else "declined"
    return {"confirmations": decisions}  # no side effects anywhere above (invariant 11)
```

`{agent}_tools` then runs every call of that model turn. `save_patient_info` reads its decision from `state["confirmations"]`, writes the store only if approved, and all function responses go back in one Content (invariant 12).

The API turns the interrupt into an SSE `interrupt` event, and the UI shows a consent card ("Remember this for future visits? Allergies: penicillin", **Remember** / **Don't remember**). `POST /resume {approved}` then calls `graph.astream(Command(resume=approved), config, context=...)`. Until then, `/chat` refuses new turns on that session (409).

### 2.10 Streaming

`astream` with a list of modes yields `(mode, chunk)` pairs:

- `"updates"`: per-node state deltas (supervisor picked `inquiry`, `__interrupt__`)
- `"custom"`: anything a node passes to `runtime.stream_writer(...)`, which for us means token deltas from the google-genai stream, plus `replace`, `error`, and `tool` events

We don't use `"messages"` mode, because it only hooks LangChain chat-model callbacks and we call the Gemini SDK directly. The API runs `astream` in a background task feeding a queue, so a browser disconnect doesn't cancel a half-finished turn.

### 2.11 Studio and `langgraph.json`

```json
{
  "dependencies": ["."],
  "graphs": { "inquiry": "./src/inquiry/graph/studio.py:graph" },
  "env": ".env"
}
```

`uv run langgraph dev` opens LangGraph Studio. It shows the graph visually, lets you step through runs, inspect state at every checkpoint, edit state, and replay. Provide the run context (`{"user_id": "studio", "session_id": "s1"}`) and the input `{"turn_input": {"text": "我头疼两天了", "attachments": []}}`.

---

## Part 3: One turn, step by step

A patient writes: *"我这两天一直头痛，还有点发烧"* ("I've had a headache for two days and a slight fever").

| Super-step | What runs | State change | Checkpoint |
|---|---|---|---|
| input | `turn_input` written | `turn_input = {...}` | ✓ |
| 1 | `load_context` (first turn) reads the Store (record, readings, summaries, concurrently) and stages the turn | `pending_turn = {parts: [<patient_context>], text}`, `hops = 0` | ✓ (the "Try again" fork point) |
| 2 | `supervisor`: no red flags (headache + mild fever isn't one), no attachments; Flash-Lite router returns `{agent: inquiry, risk: medium}` | `route` | ✓ → SSE `route` |
| 3 | `compose`: no compaction needed, no prefetch for inquiry; appends the turn | `messages += [user: <patient_context> + text]`, `pending_turn = None` | ✓ |
| 4 | `inquiry` (call_model): Gemini streams follow-up questions (how high is the fever? neck stiffness? sudden or gradual?) | `messages += [model]` (signature intact), `usage` in meta | ✓ → SSE `token`… |
| 5 | no function calls, so `next_step` → END | none | ✓ → SSE `done` |

Next turn: *"38.5度，没有脖子僵硬，对青霉素过敏"* ("38.5°C, no neck stiffness, allergic to penicillin"). The red-flag layer sees "没有脖子僵硬" as negated, so it doesn't fire. The router keeps the turn on `inquiry` (it is a follow-up answer). The agent calls `save_patient_info(allergies, penicillin)`, which leads to `inquiry_confirm`, then `interrupt`. The run pauses with a checkpoint, and the UI asks for consent. On resume the allergy is added to the health record, the agent continues, and in a **new session next week**, `load_context` already includes the allergy.

If the server restarts between the interrupt and the user's click, nothing is lost: the resume request lands on any worker, which loads the checkpoint from Postgres and continues.

---

## Part 4: Technical value

### 4.1 What the project demonstrates

1. **Multi-agent orchestration with explicit control flow.** Hub-and-spoke routing that mixes deterministic rules (safety, attachments, hop limit) with LLM classification, bounded cycles, and handoffs. It is an inspectable state machine, not a black-box "agent".
2. **Durable, stateful LLM applications.** Postgres-backed checkpoints make conversations survive crashes and deploys and let stateless API workers scale horizontally. Background-task turns and a per-session run lease keep threads consistent under disconnects and double submits.
3. **A two-tier memory architecture.** Thread-scoped working memory (checkpointer) plus user-scoped long-term memory (store, namespaces, optional vector search and TTL), with consent-gated writes and user-visible deletion.
4. **Production data-layer engineering.** An async psycopg3 pool shared across saver, store, and app code, sized against `max_connections`, PgBouncer-aware (with the real meaning of `prepare_threshold`), health-checked, lifecycle-managed in the FastAPI lifespan, and tested with 20 concurrent turns on 3 connections.
5. **LLM API engineering beyond "call the model".**
   - Streaming end to end (google-genai stream, then LangGraph custom stream, then SSE, then the UI)
   - Per-route `thinking_level`, per-agent models, and a quota-aware fallback model as cost and reliability levers on a free tier
   - Structured output for routing and extraction; explicit handling of every `finish_reason`
   - A real correctness constraint handled deliberately: thought signatures must round-trip byte-for-byte through checkpoints across agents with different prompts, backed by a contract test that runs the real SDK against a mocked transport
6. **Document AI pipeline.** Native PDF understanding, schema-validated extraction into structured lab data, and a design that copes with Files API expiry without breaking append-only history.
7. **Safety engineering in a high-stakes domain.** Deterministic emergency routing with negation- and framing-aware rules and a 100%-recall eval, clinical scope rules, prompt-injection boundaries, free-tier data-use controls, and ownership checks on every endpoint.
8. **Testability and evaluation discipline.** Fake-LLM unit and graph tests, a history contract test, Postgres integration tests, opt-in live tests, and eval sets for routing, emergency recall, and extraction. Quality is measured, not asserted.

### 4.2 Interview talking points

- *"Why LangGraph instead of a simple loop?"* Persistence, interrupts, time travel, and an explicit graph come built in. Building those by hand is where most agent projects become unmaintainable.
- *"Did LangGraph ever get in your way?"* Yes. Compiled subgraphs with an append-only, ID-less message list duplicate history, and `Command.PARENT` handoffs drop the subgraph's pending writes. I reproduced both, then switched to factory-built node pairs, which kept the ergonomics without the pitfalls.
- *"How do you keep multi-agent costs down on a free tier?"* Append-only history and frozen prompts for implicit caching, `thinking_level` per route, deterministic routing before LLM routing, the router on a separate Flash-Lite quota, and a 429 fallback model.
- *"How do you make it reliable?"* Checkpointed steps, bounded loops (hops, tool budget, `recursion_limit`), idempotent pre-interrupt code, a canned reply on every failure path so history never breaks, SDK retries, a run lease, and a pool with health checks.
- *"What was the hardest design problem?"* Sharing one conversation across agents with different system prompts when the model's reasoning state (thought signatures) must be replayed exactly. The answer was one sanctioned (identity) history function, capture-time merging rules that never touch signed parts, JSON-mode storage, and a contract test proving byte-identity end to end.
- *"How would it scale?"* Stateless workers, Postgres as the source of truth, PgBouncer in front, background extraction moved to a queue, and checkpoint pruning for old threads.

### 4.3 Skills it exercises

LangGraph (StateGraph, Command, conditional edges, checkpointer, store, interrupt, streaming) · async Python · PostgreSQL / psycopg3 / pgvector · FastAPI + SSE · Gemini API (streaming, function calling, structured output, thinking levels, thought signatures, Files API) · system design for stateful AI services · LLM evaluation · safety and privacy engineering.
