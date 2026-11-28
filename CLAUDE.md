# CLAUDE.md

Project memory for Claude Code and contributors. Read it at the start of every session and keep it current (see "Maintaining this file" at the bottom).

## What this is

**Multi-Agent Medical Inquiry Assistant** (智能医疗客服系统), a production-grade LangGraph application on the **Gemini API**. The product is in **English** (US defaults); Chinese input still works because red flags are bilingual and agents reply in the patient's language. Patients describe symptoms, ask medical questions, upload lab or exam reports (PDF), keep a health record the agents read, track weight and meals with an AI Nutrition Coach, and get help from a team of specialist agents coordinated by a supervisor. Conversations persist across sessions. Between sessions the system remembers the patient's health record (their own entries plus facts they confirm on a consent card) and short summaries of past conversations.

| Capability | Implementation |
|---|---|
| Hub-and-spoke multi-agent (中心辐射式架构) | One supervisor routes each turn to one specialist; specialists never call each other directly |
| Two-layer memory (双层记忆) | `AsyncPostgresSaver` (short-term, per thread) + `AsyncPostgresStore` (long-term, per user: health record, report extractions, conversation summaries searchable by meaning via pgvector) |
| Session management (会话管理) | App-owned `sessions` table + checkpoints: list, resume, history, fork/regenerate, delete, per-session run lease |
| Tool calling (工具调用) | Gemini function calling: `handoff`, consent-gated `save_patient_info`, `get_health_record`, `search_past_conversations`, `search_medlineplus` (NIH), `get_report`, `ask_report`, `get_nutrition_log` |
| Document processing (文档处理) | PDF attached in chat → validated, bytes in Postgres → Gemini Files API (re-uploaded on demand) → schema-validated extraction → AI Results Guide |
| Weight plan (体重管理) | Daily weight, food (AI-estimated calories, editable) and exercise log; the energy math is code (Mifflin-St Jeor, MET), and the AI Nutrition Coach plans tomorrow's meals |
| Production connection pool (生产级连接池) | One `psycopg_pool.AsyncConnectionPool` per process, shared by saver, store, and app queries |

**Status:** Phases 0–5 are built and tested; Phase 6 is under way (rate limits, PHI-safe logging, Docker, CI, load test done; auth and hosting wait on open decision 1) (see [Roadmap](#roadmap--status)). The live Gemini checks passed on 2026-11-22. UI screenshots: `docs/images/`. **Full design:** [docs/architecture.md](docs/architecture.md). **LangGraph concepts and technical value:** [docs/langgraph-walkthrough.md](docs/langgraph-walkthrough.md).

## Tech stack

Versions current on PyPI on 2026-11-21. Minimums pinned in `pyproject.toml`; `uv.lock` is committed.

- Python 3.12, managed with **uv**
- **langgraph** 1.2.x, **langgraph-checkpoint-postgres** 3.2.x, **langgraph-cli** for `langgraph dev` / Studio
- **google-genai** 3.6.x (official Google Gen AI SDK, `generateContent` API), called directly inside nodes: not `langchain-google-genai` (we need byte-exact parts, including signatures) and not the stateful Interactions API. Cost: our own tool loop, and `stream_mode="custom"` for tokens
- **psycopg** 3.3 + **psycopg-pool** 3.3; **PostgreSQL 17 + pgvector** (`pgvector/pgvector:pg17`); **FastAPI** + Uvicorn, SSE via `StreamingResponse`; **pydantic** v2 + **pydantic-settings**
- **pypdf** for page counting and validation only (Gemini reads PDFs natively). Frontend: **Streamlit** (MVP) + Altair charts. Tooling: ruff, pyright, pytest + pytest-asyncio

**Models (free tier):** specialists use `gemini-3.8-flash` (stable). The supervisor router uses `gemini-3.5-flash-lite`, because free-tier limits are per model, so the router gets its own quota bucket. On 429, 503, or a timeout the client moves down the `MODEL_FALLBACK` chain (`gemini-3.5-flash-lite,gemini-3.1-flash-lite`, two separate quota buckets). Light side calls (meal/exercise estimates, titles, summaries) use `gemini-3.5-flash-lite`; embeddings use `gemini-embedding-001`. Tune `thinking_level` per agent before changing models. Gemini 4 and `gemini-3.1-pro-preview` are paid-only. Tried on the free tier (2026-11-22): `gemini-3.7-flash` was as overloaded as 3.8; `gemini-3.5-flash`/`3.6-flash` worked but took 25–30 s; `gemini-3.1-flash-lite` answered in ~2 s.

> **Free tier = synthetic data only.** On the free tier Google may use prompts and responses to improve its products, and human reviewers may read them. Never send real patient data with a free-tier key. Production needs a billing-enabled project (or Vertex AI) and a data-processing review (HIPAA/PIPL).

## Architecture at a glance

```
            Streamlit UI ──HTTP/SSE──► FastAPI ──► compiled LangGraph (one per process)
                                         │                 │
                               sessions / documents         ├─ AsyncPostgresSaver  (checkpoints, per thread)
                                  (app tables)              ├─ AsyncPostgresStore  (memory, per user)
                                         └──────┬───────────┘
                                     AsyncConnectionPool ──► PostgreSQL + pgvector

Graph (one run per user turn):
  START → load_context → supervisor ─┬─► emergency ───────────────────────────────► END
                                     ├─► inquiry   ⇄ [inquiry_confirm →] inquiry_tools ─┐
                                     ├─► knowledge ⇄ knowledge_tools                    ─┤ node groups built by one factory
                                     ├─► report    ⇄ [report_confirm →]  report_tools   ─┤
                                     ├─► nutrition ⇄ nutrition_tools                    ─┤ ([*_confirm] = interrupt() for consent)
                                     └─► general   ⇄ general_tools                      ─┘ → END  (handoff: *_tools → supervisor, max 2 hops)
```

- **load_context**: resets per-turn counters and composes the turn's single user `Content`. On a thread's first turn it adds the health record and the 3 most recent conversation summaries as a tagged `<patient_context>` part; on later turns, a `<health_record_updated>` part names sections the patient changed since (`record_seen` in state; the conversation's own consent saves don't count).
- **supervisor**: deterministic checks first (red flags → `emergency`; attachments → `report`; a UI-requested specialist (`ChatIn.agent`, e.g. "Plan tomorrow") → that specialist; hop limit → `general`), then an LLM router with structured output `{agent, risk_level, reason}` on a fresh one-message request. If the router fails, a patient mid-conversation stays with the current specialist; otherwise the turn goes to `general`.
Patients see the specialists as an **AI care team** (no licensed titles such as doctor or nurse; see Decision log):
- **inquiry** = *AI Care Navigator*: multi-turn symptom collection, triage level, where to get care. Tools: `save_patient_info`, `get_health_record`, `handoff`.
- **knowledge** = *AI Health Librarian*: health Q&A citing MedlinePlus. Tools: `search_medlineplus`, `get_health_record`, `handoff`.
- **report** = *AI Results Guide*: explains uploaded or typed lab/exam reports with page references. Tools: `get_report`, `ask_report`, `save_patient_info`, `get_health_record`, `handoff`.
- **nutrition** = *AI Nutrition Coach*: weight plan feedback and tomorrow's meals from the patient's own log. Tools: `get_nutrition_log` (forced first, like the Librarian's search), `get_health_record`, `handoff`.
- **general** = *AI Front Desk*: greetings, service FAQ, off-topic, and the fallback route. Tools: `get_health_record`, `handoff`.
- Every specialist also has `search_past_conversations` (read-only recall of earlier conversations).
- **emergency**: fixed localized template (911 and the 988 crisis line by default, configurable), no LLM call.

## Repository layout

```
src/inquiry/
  config.py              # pydantic-settings: env → Settings (models, thinking levels, bounds)
  db/pool.py             # AsyncConnectionPool create/health
  db/migrate.py          # applies migrations/*.sql + saver/store .setup()
  db/sessions.py  db/documents.py  db/ratelimit.py   # repositories (ownership-scoped; run lease; PDF bytes; limits)
  documents/             # validate.py (upload checks), schema.py (MedicalReport), pipeline.py (upload, extract)
  llm/client.py          # LLMClient protocol + GeminiClient (streaming, fallback, finish reasons)
  llm/history.py         # render_for_agent() (the ONLY history prep) + router/UI renderers
  graph/state.py  graph/builder.py (build_graph(), compiled in the lifespan)  graph/studio.py (`langgraph dev`)
  graph/load_context.py  graph/supervisor.py  graph/emergency.py
  graph/agents/base.py   # AgentConfig + add_agent() factory (call_model, confirm, run_tools)
  graph/agents/{inquiry,knowledge,report,nutrition,general}.py
  tools/base.py          # Tool, ToolContext, ToolResult (needs_confirmation, precheck)
  tools/{handoff,patient_info,health_record,medlineplus,reports,nutrition,past_conversations}.py
  nutrition/             # energy.py (BMR, targets, MET, safety checks), log.py (store), estimate.py (text → JSON)
  memory/long_term.py    # namespaces, health record entries, first-turn context, change notes
  memory/episodes.py     # titles, conversation summaries, recall;  llm/embeddings.py (Gemini → pgvector index)
  prompts/*.md           # agent prompts + _safety.md, extraction.md, report_qa.md (loaded once)
  safety/red_flags.py    # deterministic emergency patterns (zh + en)
  safety/templates.py    # emergency + fallback replies
  api/main.py            # FastAPI app + lifespan;  api/streaming.py (background turn → SSE);  observability.py (logging, request ids)
  api/routes/            # health, sessions, chat (+resume), record, weight, documents
frontend/app.py          # Streamlit client (+ weight_page.py, common.py);  frontend/style.css (layout CSS)
.streamlit/config.toml   # UI theme tokens (colors, fonts, toolbar)
migrations/*.sql         # app-owned tables only;  Dockerfile (targets api, ui) + docker-compose.yml (`app` profile)
tests/ (unit, graph, contract; pdfgen.py = synthetic PDFs) tests/integration/ tests/live/   evals/   docs/images/
```

## Core invariants (do not break)

1. **Message history is append-only.** Never edit, reorder, or delete an earlier entry in `state["messages"]`. These are Gemini `Content` dicts (`role: "user" | "model"`). Gemini 3+ returns 400 when a function-call turn's `thought_signature` is missing or altered, and edits also break implicit caching. There is no system role in `contents`, so per-session context is a tagged part of the first user turn.
2. **Each agent's system prompt and tool list are frozen constants.** Never interpolate per-request data (dates, profile, memory) into `system_instruction`.
3. **Shared history is sent unchanged.** `llm/history.py::render_for_agent()` is the only place history is prepared for a request, and it is an identity transform (it validates and makes a shallow copy). The only part merging allowed happens at capture time in `PartAccumulator`: adjacent *unsigned* text parts from a stream are concatenated, and signed parts are never merged or dropped. (Decided 2026-11-21: Gemini's docs say to resend every signature exactly and don't bind them to the system prompt or tools, unlike Claude's thinking blocks, so the Claude-era strip transform is gone; the live test covers cross-agent replay.)
4. **Store SDK output as plain JSON dicts**, via `part.model_dump(mode="json", exclude_none=True)`. Signatures become base64 strings and round-trip byte-identically through checkpoints. Never store SDK objects.
5. **One connection pool per process**, opened in the FastAPI lifespan with `kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}` (what LangGraph's own `from_conn_string` uses). Note that `prepare_threshold=0` *prepares every statement*; `None` is what disables them. Behind PgBouncer in transaction mode, use PgBouncer ≥ 1.21 with `max_prepared_statements`.
6. **Compile the graph once per process**, in the lifespan, with the shared saver and store.
7. **`user_id` comes from `RunContext` (auth), never from model output.** Store namespaces use `runtime.context.user_id`.
8. **Untrusted content (PDF text, web results, user input) never goes into a system instruction** and never gains tool-calling authority. Treat it as tagged data.
9. **The emergency path is deterministic first.** Red-flag regexes run before any LLM call. They handle negation ("没有胸痛") and educational framing ("胸痛的常见原因"), and never skip self-harm or poisoning. `evals/red_flags.jsonl` must hit 100% recall (enforced in `tests/test_safety.py`).
10. **Medical scope.** No definitive diagnosis, prescribing, or dosing changes. `prompts/_safety.md` is appended to every agent prompt.
11. **Nodes containing `interrupt()` must be idempotent before the interrupt.** `{agent}_confirm` only runs side-effect-free prechecks and `interrupt()`s, recording decisions in `state["confirmations"]`. The gated tool then executes in `{agent}_tools` with that decision. Resume values match `interrupt()` calls by order.
12. **A tool round returns all `function_response` parts in ONE user Content**, echoing each call's `id`. Failures return `{"error": ...}` (Gemini's convention) and are never dropped; successes return `{"output": ...}`.
13. **Specialists are node groups in the main graph (`{agent}`, optional `{agent}_confirm`, `{agent}_tools`), not compiled subgraphs.** With an append-only list and no message IDs, a subgraph node duplicates history, and a `Command.PARENT` handoff drops the subgraph's pending writes. Both were reproduced on langgraph 1.2.24. (Decided 2026-11-21; cost: a flatter graph in Studio.)
14. **Every turn ends with a model message.** LLM errors, blocked responses, and quota exhaustion append a canned reply (`kind="fallback"`), so history keeps alternating and the outcome survives a refresh. Partial output from a blocked turn is never persisted.
15. **Declared is not permitted.** In `TOOL_DECLARATIONS=shared` mode, every specialist declares all specialist tools (so every function call in history is declared in every request), but `run_tools` executes only the agent's own `cfg.tools` and returns an error for anything else. Each prompt names its allowed tools.
16. **Logs never contain patient text.** App log lines carry ids, kinds, counts, and timings only (no messages, record entries, report contents, or search terms); `httpx`/`httpcore`/Gemini SDK loggers stay at WARNING because they print URLs (MedlinePlus `term=`) and bodies. `tests/test_logging.py` enforces it.

## Gemini API conventions

Check the current docs (ai.google.dev redirects to aistudio.google.com/docs) or inspect the installed SDK before changing LLM code. Model IDs and features move fast.

- Use `client.aio.models.generate_content_stream` / `generate_content` (stateless `generateContent`). Don't use the Interactions API, because our checkpoints are the source of truth for history.
- Thinking: `ThinkingConfig(thinking_level=LOW|MEDIUM|HIGH)`. It can't be disabled on current Flash models, and `minimal` returns 400 on `gemini-3.8-flash`. Thinking tokens count toward `max_output_tokens` (default 16384). Leave `include_thoughts` off.
- Levels per route (tune with evals): supervisor `low`, general `low`, inquiry `medium`, knowledge `medium`, report Q&A `medium`, report extraction `high`, titles/summaries `low`.
- Don't send `temperature`/`top_p`/`top_k`. For JSON, use `response_mime_type="application/json"` + `response_json_schema` (Pydantic schema with titles stripped), then `model_validate_json`.
- Tools: `FunctionDeclaration(parameters_json_schema=...)`, with automatic function calling disabled (the graph owns the loop). Mode is `AUTO`, `ANY` with `allowed_function_names` for an agent's first call when `AgentConfig.must_start_with` is set (Librarian, Coach), and `NONE` once `max_tool_rounds` is spent. Validate args server-side with the Pydantic model.
- Stream every agent turn, forwarding visible text via `runtime.stream_writer`. `finish_reason` handling: `STOP` → ok. `MAX_TOKENS` → keep the content. `SAFETY`/`PROHIBITED_CONTENT`/`BLOCKLIST`/`SPII`/`RECITATION` or `prompt_feedback.block_reason` → blocked, canned reply. `MALFORMED_FUNCTION_CALL`, `MISSING_THOUGHT_SIGNATURE` (a history bug), etc. → error, canned reply.
- Errors and overload: the SDK's default transport is **`httpx2`**, whose exceptions don't subclass `httpx`'s, so catch both (`_TIMEOUTS`, `_TRANSPORT` in `llm/client.py`). Free-tier models are often overloaded (503 "high demand", or a request queued without answering). So: no same-model retries for 429/503/timeouts (`LLM_RETRY_ATTEMPTS=1`); a streaming call must produce its first chunk within `LLM_FIRST_CHUNK_TIMEOUT_S` (30 s), and non-streaming calls finish within `LLM_TIMEOUT_S` (40 s). Then move down the `MODEL_FALLBACK` chain, one try per model, while nothing has been streamed. An empty or `MALFORMED_FUNCTION_CALL` turn also moves on; a 400 or a blocked reply never does. A failed model goes to the *back* of the chain for 10 minutes (in-process circuit breaker) but is never dropped from it, and no new model starts after 75 s. Canned replies store their cause in `message_meta[i].error`, which is never sent to the model. Error mapping: `ClientError` 429 → quota, other `ClientError` → bad_request (logged), `ServerError`/transport/deadline → unavailable. Any unexpected exception in a node still ends the turn with a canned reply.
- Caching is implicit (automatic) and depends on invariants 1–2. Each turn logs `cached_content_token_count`.
- Embeddings: `gemini-embedding-001` at `EMBEDDING_DIMS=768`, task type `RETRIEVAL_DOCUMENT` for summaries *and* queries (LangGraph's Postgres store embeds queries with `aembed_documents`, so a separate query type can't reach production; the in-memory store would score ~0.15 lower otherwise), normalized (truncated outputs aren't unit length). The dimension is fixed in `store_vectors` and the 0.77 match cutoff was calibrated on this model: changing either means a new vector table, re-embedding, and re-calibrating `MIN_SCORE` in `memory/episodes.py`.
- Search: Google Search grounding is "Not available" on the free tier for Gemini 3+, and the Gemini API can't filter domains (`exclude_domains` is Vertex-only). We use MedlinePlus instead (§ Tools below).
- PDFs: Files API files expire after **48 hours**. Keep bytes in Postgres, re-upload when within 10 min of expiry (`ensure_uploaded`), and never put `file_data` parts into shared history (they would go stale). Uploads use `display_name=report-<document id>`, never the filename (it may contain a patient's name). Poll until `ACTIVE`. Gemini has no document citations, so page references come from the extraction schema. (The SDK sends `fileData` with snake_case inner keys; that's its normal behavior.)
- Structured-output schemas avoid `Optional` (use empty strings/lists), and `json_schema_for` inlines `$defs`, so schemas stay in the subset every model accepts.

## LangGraph conventions

- `StateGraph(InquiryState, context_schema=RunContext)`. Nodes take `(state, runtime: Runtime[RunContext])` and use `runtime.store` / `runtime.stream_writer`.
- Route with `Command(goto=..., update=...)`, declaring targets with `-> Command[Literal[...]]` or `add_node(..., destinations=...)`. A handoff is `{agent}_tools` returning `Command(goto="supervisor")` within the same graph.
- New-turn input is `{"turn_input": {"text", "attachments": [{id, filename, pages}], "agent"?}}` (validated by the API; `agent` is a UI-requested specialist); `load_context` adds a tagged `<attached_documents>` part. Invoke with `config={"configurable": {"thread_id": session_id}, "recursion_limit": 25}`, `context=RunContext(...)`, and `stream_mode=["custom", "updates"]`. `"messages"` mode emits nothing for direct SDK calls.
- Bounds: `hops` ≤ 2, `tool_rounds` ≤ 4 (then tools are disabled), `recursion_limit`.
- Consent: resume with `Command(resume=True|False)`. Several gated calls in one model turn produce one interrupt each, in order, and the model is called again only after all of them are answered.
- History and branching: `aget_state`, `aget_state_history`. To regenerate, re-run with input `None` from the newest checkpoint whose `next == ("supervisor",)` and whose last message is the patient's (`last_turn_start`). Delete with `checkpointer.adelete_thread`. Never hand-edit `checkpoints*`/`store*`.

## API conventions

- A chat turn runs in a background task that feeds an SSE queue, so a client disconnect doesn't cancel it. Shutdown waits up to 30 s for in-flight turns. (Decided 2026-11-21, so a disconnect or double-submit can't leave a half-written or interleaved thread.)
- One turn per session at a time: an atomic `sessions.running_until` lease, with 409 on conflict. Chat is also refused (409) while an interrupt is pending.
- Per-user rate limits in Postgres (`rate_limits`, fixed windows, one upsert per request, shared by all workers): turns (chat/resume/regenerate) 10/min and 200/day, uploads 20/day, meal/exercise entries 20/min and 150/day (`RATE_*`, 0 disables); 429 with `Retry-After`. Every response echoes `X-Request-ID` (pure ASGI middleware), and background turns inherit it.
- Every session endpoint checks ownership (404 on mismatch). Dev auth is the `X-User-Id` header until Phase 6 (JWT).
- SSE events are `start`, `route`, `token`, `replace`, `tool`, `error`, `interrupt`, `done`, plus a `: ping` heartbeat every 15 s. The `interrupt` payload is `{type: "confirm_save", field, label, value, agent, call}`.
- `POST /api/sessions/{id}/resume {approved}` answers the pending prompt (409 if none). Health record: `GET /api/me/record` (all sections in display order), `POST` `{section, text}` (201; one-value sections are replaced; 409 when full), `PATCH /{entry_id}` `{text}`, `DELETE /{entry_id}`, `DELETE` (everything). Text is cleaned to one line, ≤ 300 chars (422).
- `POST /api/sessions/{id}/regenerate` (SSE) re-answers the latest message: it forks from the latest checkpoint with `next == ("supervisor",)` whose last message is the patient's (409 if none); the old reply stays in checkpoint history and its side effects aren't undone. After every turn a background task (in `runs`, so shutdown waits) writes an AI title while the title is still the default (a rename wins; emergency-only conversations make no call) and a summary at 4 messages, then each time the conversation doubles; it retries once after 20 s and catches up one other stale conversation. `GET /api/me/episodes` lists summaries. `GET|PUT /api/me/settings {conversation_memory}`: off stops new summaries, hides them from context and the recall tool, and deletes the saved ones (response counts them); titles continue.
- Weight plan: `GET /api/me/weight?day=&days=` (plan, the day with calculated totals, trend), `PUT /plan` (safety-checked: adult, screening, goal BMI ≥ 18.5, ≤ 1 kg/week; 422 explains), `PUT|DELETE /days/{day}/weight`, `POST /days/{day}/food` `{meal, text, kcal?}` and `/exercise` `{text, kcal?}` (model estimate unless `kcal` given; 422 not food, 503 estimate failed, 409 exercise before any weight), `PATCH|DELETE /entries/{id}`, `DELETE` (everything).
- Documents: `POST /api/documents` (multipart `file`, optional `session_id`; ≤ `MAX_UPLOAD_MB`, ≤ `MAX_PDF_PAGES`, magic-byte and pypdf checks; 202 + background extraction tracked with turns), `GET /api/documents[/{id}]` (status, error, extraction), `DELETE /api/documents/{id}`. Chat `attachments` must be the caller's and `ready` (404 / 409).

## Tools

- **`save_patient_info`** (inquiry, report): `{field, value, evidence}`, with `field` an enum of record sections. It adds an entry to the health record (age range, sex and pregnancy status are replaced instead). It has no user id argument, and `extra="forbid"` rejects one. Its precheck skips the prompt when the same text is already in that section. Saved entries carry `source: "patient_confirmed"`.
- **`get_health_record`** (all specialists): `{sections: [...]}` (empty = all) → the caller's record as compact text, one line per section, `<`/`>` neutralized. Read-only; the namespace comes from `RunContext`.
- **`get_nutrition_log`** (nutrition): `{days}` (1–30) → plan, weights, meals, exercise, baseline burn, suggested intake, and each day's balance, all computed by `nutrition/` (the model never does arithmetic). Estimates are separate structured side calls (`food_estimate`, `exercise_estimate`, `MODEL_ESTIMATE` = Flash-Lite); exercise returns MET + minutes and the code applies `(MET − 1) × 3.5 × kg / 200 × min`.
- **`search_past_conversations`** (all specialists): `{query}` → up to 3 summaries by cosine similarity ≥ 0.77 (calibrated on `gemini-embedding-001`, 768 dims: related 0.80–0.85, unrelated 0.67–0.74), excluding this conversation; with no close match (or no index/key) the most recent ones, labeled as such. Only the `search_text` field is embedded, so record and weight writes cost no embedding call.
- **`search_medlineplus`** (knowledge): `GET https://wsearch.nlm.nih.gov/ws/query?db=healthTopics&term=…&retmax=3`. It parses the XML (highlight HTML stripped) and passes through only `https://medlineplus.gov/` URLs. NLM allows ≤ 85 requests/min per IP with daily updates, so we cache for 6 h and cap at 80/min per process (lower it, or share a cache, with several workers behind one IP). Failures return `{"error": ...}` telling the model to answer without sources. The prompt requires citing only returned URLs, and the Librarian's first call in a turn is forced (`AgentConfig.must_start_with` → Gemini mode `ANY`) to call `search_medlineplus` or `handoff`, because a fallback model was seen answering without searching.
- **`get_report`** (report): `{document_id}` → the stored extraction (or, with an empty id, a list of the patient's reports). Reads only the caller's `reports` namespace.
- **`ask_report`** (report): `{document_id, question}` → a stateless side call with the PDF attached (`prompts/report_qa.md`), returning a short answer with page citations. Ownership is checked through the documents repo. Only the answer text enters history.
- **`handoff`** (all specialists): `{reason}` → back to the supervisor.

## UI conventions (Streamlit)

- Theme tokens live in `.streamlit/config.toml`: white `#FFFFFF`, mist `#F2F7F4`, pine `#0B5D45` (primary), fern `#E3F1E9` (patient bubbles), sage lines `#D3E3DA`, ink `#13221C`; Source Serif 4 for headings, IBM Plex Sans for body. Layout CSS is in `frontend/style.css`. Red (`#B42318`) is reserved for emergency guidance.
- Signature element: the pine "Your AI care team" header, which lights the role handling the conversation (compact inside a conversation). Each role has one line icon (compass = Care Navigator, book = Health Librarian, report = Results Guide, leaf = Nutrition Coach, speech bubble = Front Desk) used on its welcome card and as the reply avatar ("AI <role>"). Roles live in `ROLES` in `frontend/app.py`, matching each prompt's first line. The welcome view is four "meet the team" cards plus a Front Desk strip; each one-tap example goes straight to its role.
- Messages render in keyed containers (`st-key-msg-u-*` patient, `-a-*` assistant, `-e-*` emergency), not `st.chat_message`, so styling doesn't depend on Streamlit internals. No emoji in UI chrome; icons are Material (`:material/...:`).
- Health record page (`?view=record`): "About you" (one-value sections) plus six section cards (allergies first, with an amber top edge, never red), inline edit, remove, and add. The sidebar links to it with a count, and the welcome view nudges while it's empty. Forms don't get `st-key-*` classes, so the add forms sit in keyed containers (`addbox-*`). Below the cards, "From your past conversations" lists summaries under a **Remember my conversations** switch.
- Weight page (`?view=weight`, `frontend/weight_page.py`): setup form, day picker, stat tiles (weight, eaten with a meter, burnt, balance), food/weight/exercise cards, "Plan tomorrow" (new conversation with `agent="nutrition"`), two charts (weight line + goal; daily balance bars, green `#1B8A5F` deficit / amber `#D9892B` surplus, validated with the dataviz palette script) and a table view. Streamlit doesn't reload imported page modules: restart it after editing them.
- Reports are attached with the **+** in the chat input (`accept_file`, PDF only); the UI uploads, polls until ready ("Reading your report…"), then sends the turn with `attachments`. Sidebar shows "Reports" with Remove.
- `toolbarMode = "minimal"` hides Deploy and the developer menu. The dev user switcher lives in the sidebar "Developer" expander. `?c=<session id>` deep-links to a conversation.

## Data & memory

- **Short-term:** checkpoints keyed by `thread_id` (= `sessions.id`).
- **Long-term namespaces:** `("patients", user_id, "profile")` is the **health record**, one item per entry: key = section for one-value sections, else `<section>-<10 hex>` → `{section, text, source: "patient_entered"|"patient_confirmed", evidence?, session_id?, created_at, updated_at}` (≤ 100 entries; pre-record `{value}` items are read as entries); `("patients", user_id, "reports")` key=document id → `{document_id, filename, pages, uploaded_at, extraction: MedicalReport}` (no patient identifiers); `("patients", user_id, "episodes")` key=thread id → `{summary, topic, title, agent, message_count, ended_at, search_text}`; `("patients", user_id, "settings")` key `privacy` → `{conversation_memory}` (absent = on); `("patients", user_id, "weight_plan")` key `plan`; `("patients", user_id, "weight_log")` one item per weight (`w-<day>`), meal (`f-<day>-<hex>`), or workout (`x-<day>-<hex>`), `day` an 8-digit number so range filters sort the same in memory (numeric) and Postgres (text).
- **App tables:** `sessions(id, user_id, title, status, last_agent, running_until, ...)`; `documents(id, user_id, session_id, filename, sha256, pages, content bytea, file_uri, file_name, file_expires_at, status, error, processed_at, ...)`.
- Deleting a session removes its documents' Files API uploads and stored extractions, its checkpoints, `documents` rows (cascade), and its `episodes` entry (with its vector). Deleting a user removes everything under `("patients", user_id, ...)`.

## Commands

```bash
uv sync --all-extras                            # install deps (incl. Streamlit)
cp .env.example .env                            # then set GEMINI_API_KEY
docker compose up -d db                         # Postgres 17 + pgvector
uv run python -m inquiry.db.migrate             # app tables + saver/store .setup()  (idempotent)
uv run uvicorn inquiry.api.main:app --reload    # API on :8000
uv run streamlit run frontend/app.py            # UI on :8501 (run from repo root; restart after editing imported modules)
uv run langgraph dev                            # LangGraph Studio (uses langgraph.json)
uv run pytest                                   # unit + graph + contract tests, no network
uv run pytest -m integration                    # needs docker db + migrate
uv run pytest -m live                           # real Gemini API, ~10 calls, needs key
uv run python evals/run_routing.py              # routing accuracy (real router); also run_extraction.py, loadtest.py (no key)
docker compose --profile app up -d --build      # API + UI containers (API_PORT/UI_PORT to remap); plain `up -d db` = db only
uv run ruff check . && uv run ruff format . && uv run pyright
# uv not on PATH? On this Mac it was installed with `pip install --user uv`: ~/Library/Python/3.12/bin/uv
```

**Git (owner's rules):** work on a feature branch (currently `feature/gemini-mvp`), commit only when the owner asks, never add a `Co-Authored-By` trailer or other Claude attribution, and never push unless asked. Keep `.env` (the API key) out of git and out of logs.

Env vars (see `.env.example`): `GEMINI_API_KEY`, `DATABASE_URL`, `DB_POOL_MIN_SIZE`, `DB_POOL_MAX_SIZE`, `MODEL_DEFAULT`, `MODEL_<AGENT>`, `MODEL_FALLBACK`, `THINKING_<AGENT>`, `LLM_MAX_OUTPUT_TOKENS`, `LLM_TIMEOUT_S`, `LLM_FIRST_CHUNK_TIMEOUT_S`, `LLM_RETRY_ATTEMPTS`, `LOCALE`, `EMERGENCY_NUMBER`, `CRISIS_HOTLINE`, `TOOL_DECLARATIONS`, `MAX_UPLOAD_MB`, `MAX_PDF_PAGES`, `MODEL_EXTRACTION`/`THINKING_EXTRACTION`, `MODEL_ESTIMATE`/`THINKING_ESTIMATE`, `MODEL_SUMMARY`/`THINKING_SUMMARY`, `MEMORY_SEARCH`, `EMBEDDING_MODEL`, `EMBEDDING_DIMS`, `RATE_TURNS_PER_MIN`/`_PER_DAY`, `RATE_UPLOADS_PER_DAY`, `RATE_ESTIMATES_PER_MIN`/`_PER_DAY`, `DEV_DEFAULT_USER` (API and frontend), `API_URL` and `EMERGENCY_NUMBER` (frontend).

## Testing

- **Unit + graph:** `FakeLLM` in `tests/conftest.py` (scripted routes and turns), with graphs compiled on `InMemorySaver` + `InMemoryStore`. No network.
- **History contract (`tests/test_gemini_client.py`):** the real graph and real google-genai SDK over an `httpx.MockTransport`. It asserts that turn 2's request carries turn 1's `contents` byte-identically (signatures included), with identical `systemInstruction` and `tools`. Gemini has no server-side "prefix mismatch → error" switch, so this test plus `tests/live/` are the guard.
- **Feature tests:** `test_memory_tools.py` (consent approve/decline/unchanged, append vs replace, multiple prompts per turn, forged user id, memory across sessions, tool permissions, declaration modes), `test_health_record.py` (entries, legacy items, size cap, rendering, every specialist reads it, caller-only, mid-conversation change notes), `test_weight.py` (hand-checked energy math, floors and caps, refused plans, carried-forward weight, range queries, requested-agent routing, red flags beat it, caller-only log), `test_medlineplus.py` (parsing, URL allow-list, cache, rate limit, errors), `test_documents.py` (upload validation, extraction pipeline, re-upload on expiry, report tools and ownership, attachment routing, SDK upload protocol and `generate_text` over a mocked transport), `test_logging.py` (a full turn through the real SDK and a search URL leave no patient text in logs; request ids on every line), and `test_phase5.py` (regenerate incl. after a handoff, summary schedule, transcript safety, recall by meaning / words / recency, only summaries embedded, recent summaries in context, tool excludes this conversation).
- **Integration (`-m integration`):** real Postgres. Covers the API end to end, persistence across an app restart, ownership checks, the run lease, full delete, 20 concurrent turns on a 3-connection pool, consent → resume → record → next session → forget, the record page API, the weight plan API (estimates, typed calories, not-food, model down, MET at the logged weight), rate limits (429 + Retry-After, per user, regenerate counts), regenerate + AI titles (rename wins) + summaries + delete, summary catch-up after a failure, and upload → extraction → attach → Results Guide → session delete cleanup. They need no network besides the db: don't script the Librarian (MedlinePlus is real HTTP), and use `wait_quiet` for after-turn background work. UI checks use Playwright with system Chrome; Streamlit renders a hidden duplicate of buttons that have `help`, so target `button:visible`.
- **Live (`-m live`):** checks that the real API accepts our stored history, including replay under a different system prompt (the handoff case), and whether history may contain function calls the current request doesn't declare (if it passes, `TOOL_DECLARATIONS=per_agent` is safe), and a real Files API upload + extraction, and that real embeddings still clear (and unrelated queries miss) the 0.77 recall cutoff. CI: `ci.yml` (lint, types, tests, integration, and a Docker build of both targets) and `live.yml` (weekly + manual: live tests and evals, skipped without the `GEMINI_API_KEY` secret).
- **Load (`evals/loadtest.py`):** real API + graph + Postgres with a scripted model (no quota). 2026-11-24: 100 concurrent patients × 3 turns, 1.5 s simulated model, pool 5: 0 errors, p50 2.17 s / p95 2.87 s, ~0.22 s app overhead; pool 10 changed nothing, so the model quota, not the pool, is the limit.
- **Evals:** `evals/red_flags.jsonl` (recall 100%, in CI), `evals/routing.jsonl` + `run_routing.py` (target ≥ 95%; `--tail N` runs the newest cases), `evals/extraction.jsonl` + `run_extraction.py` (synthetic CBC, lipid panel, non-medical invoice). **Synthetic data only. Never commit real patient data.**

## Roadmap & status

- [x] **Phases 0–2: Scaffolding, vertical slice, hub-and-spoke.** pyproject/uv, docker-compose, config, pool + lifespan, `/healthz`, migrate, CI; AsyncPostgresSaver, SSE chat, sessions CRUD + checkpoints view, run lease, Streamlit UI; supervisor (rules + structured-output router), 4 specialists (a 5th, nutrition, came in Phase 5), emergency node, handoff + hop limit, routing eval set
- [x] **Phase 3: Tools + long-term memory.** Consent-gated `save_patient_info` (`interrupt()` + `/resume`), profile API, MedlinePlus search tool, shared tool declarations, white-and-green UI with consent card and "What I remember" panel (now the Health record page)
- [x] **Phase 4: Documents.** Upload endpoint + validation, Files API with re-upload, structured extraction, `get_report`/`ask_report`, attachments in chat (UI "+"), Reports sidebar, extraction evals, AI care-team role names
- [x] **Phase 5: Records and sessions.** Patient health record (page, API, `get_health_record`, change notes); weight plan with the AI Nutrition Coach; regenerate ("Try again"); AI titles; conversation summaries; search by meaning over summaries (pgvector + `gemini-embedding-001`)
- [ ] **Phase 6: Hardening.** Done: rate limits, PHI-safe logging + request ids, Dockerfile/compose, load test, live evals in CI. Next: auth (open decision 1), hosting, tracing beyond request ids. Done too: the conversation memory switch

**Live verification (2026-11-22, record 2026-11-23):** router structured output, Files API upload + extraction, cross-agent history replay with thought signatures, and undeclared tools in history all passed against the real API (so `TOOL_DECLARATIONS=per_agent` is safe; `shared` stays the default since it costs nothing). On 2026-11-23 Flash-Lite used the first-turn record (an ibuprofen allergy) and, after a mid-conversation edit, called `get_health_record` unprompted and flagged warfarin + aspirin. Phase 5 (2026-11-23): real embeddings ranked the right summary first for queries sharing no words ("blood fats" → cholesterol, "joint after jogging" → knee), titles and a summary were written in the background, and a new conversation recalled the earlier one. Still unverified: two consecutive user Contents after a crashed turn (Open decision 2). Run `uv run python evals/run_routing.py` and `evals/run_extraction.py` to score quality.

## Open decisions

1. **Auth provider and deployment target (Phase 6).** Login provider (for example Auth0, Clerk, Supabase Auth, Firebase Auth, or self-issued JWTs) to replace the dev `X-User-Id` header, and where to host the API, UI, and Postgres (for example Cloud Run + Cloud SQL, Render, Railway, Fly.io). Not needed until Phase 6.
2. **If consecutive user Contents return 400:** merge a dangling user turn at capture time (the shared-tool-set fallback is already implemented as the default).

## Decision log

- **2026-11-21: Switched the LLM provider from Claude to Gemini (free tier).** Reason: the project should run at no cost. What it costs us: free-tier data may be used by Google (so synthetic data only), tight per-model rate limits, no free web search, no document citations, and Files API expiry. This supersedes the Claude-era decisions on the SDK, thinking-block stripping, server-side refusal fallbacks, and the same-model-for-every-agent rule.
- **2026-11-21:** Red flags use clause-scoped negation and an educational-framing exemption for physical categories only. Otherwise every "没有胸痛" answer to a screening question would hijack the chat. Cost: some regex complexity, covered by 93 eval cases.
- **2026-11-21:** PDFs never enter shared history, because Files API files expire after 48 h. Bytes live in Postgres, and `ask_report` runs as a stateless sub-call that re-uploads on demand. Cost: no direct "look at the PDF" in the main loop, and page references come from the extraction.
- **2026-11-21:** **English is the primary language** (`LOCALE=en-US`, emergency 911, crisis line 988), replacing the zh-CN default. Prompts and UI are English. Chinese input keeps working (bilingual red flags, replies in the patient's language), and China numbers (120 / 12356) are one `.env` change away. Reason: owner's decision, and it matches the English-only MedlinePlus source.
- **2026-11-21:** **Knowledge search uses the NIH MedlinePlus web service** (free, no key, authoritative, English) because Google Search grounding is paid-only and unfilterable. It is a client-side function tool, so the source allow-list holds by construction. Google Search grounding stays out (paid-only, no domain filter). Cost: health-topic summaries rather than open-web results. Client limits: 6 h in-process cache (NLM updates daily) and an 80/min per-process cap (NLM allows 85/min per IP). Only `medlineplus.gov` URLs pass through, and results are function-response data, never prompt text.
- **2026-11-21:** **Consent flow:** a per-agent `{agent}_confirm` node only collects yes/no via `interrupt()` (plus a read-only "already on file" precheck), and the save happens in `run_tools` with the recorded decision. That keeps the interrupt node trivially idempotent (invariant 11) and all responses in one Content (invariant 12). While a prompt is pending, chat returns 409 and the UI disables input. Cost: one extra node per agent with gated tools.
- **2026-11-21:** **`TOOL_DECLARATIONS=shared` by default.** Every specialist declares all specialist tools, and execution stays per-agent. Unverified Gemini behavior (undeclared function calls in history) could otherwise 400 every multi-agent session once tools are used. Cost: larger tool lists in each request, and an occasional rejected out-of-role call. Switch to `per_agent` if the live test passes.
- **2026-11-21:** **UI identity: white and pine green, clinical.** Source Serif 4 (medical-journal register, headings only) + IBM Plex Sans. The signature is a "care desk" header that makes routing visible. Styling hangs off keyed containers and theme tokens, not Streamlit internals. Titles are the first message truncated to 40 characters (was 20). Reason: owner asked for white and green, as professional as possible. A 2026-11-22 refresh added role icons and avatars, "meet the team" cards, a compact header in conversations, and card-style sidebar items.
- **2026-11-21:** **Patient-facing roles are an "AI care team"** (Care Navigator, Health Librarian, Results Guide, Front Desk), not "AI doctor". California AB 489 (in force 2026-01-01) bars AI systems from using titles that imply a healthcare license, and "doctor" would contradict the no-diagnosis scope. Every label carries "AI". Internal agent ids are unchanged.
- **2026-11-21:** **Documents:** PDFs ≤ 10 MB / 30 pages, checked by magic bytes and pypdf (encrypted/corrupt rejected); filenames sanitized because they reach the model as data. Bytes stay in Postgres; Files API uploads are named by document id. Extraction is a separate structured-output call (thinking `high`) that drops patient identifiers and rejects non-medical files; Q&A on the PDF is a separate `ask_report` side call. Deleting a session deletes its documents and their extractions. Cost: one extra model call per question needing the original PDF.
- **2026-11-22:** **Free-tier resilience, then a fallback chain.** Testing with a real key, `gemini-3.8-flash` returned 503 "high demand" and held requests open for minutes, so we added fallback on 503/timeouts, deadlines, a 10-minute breaker, `httpx2` exception handling, and a last-resort canned reply. Then a patient's third message failed anyway. `gemini-3.8-flash` was cooling down after a 503, so Flash-Lite got the only try, and one 503 from it ended the turn. The router (Flash-Lite, with Flash-Lite as its fallback) had no backup at all, so its failure had sent a mid-conversation answer to the Front Desk. Now: a chain of separate quota buckets, cooling models tried last, a retry on malformed output, the router staying with the current specialist when it's down, and the error cause recorded on canned replies. Cost: the worst-case wait grows (capped at 75 s), and the last resort is a lighter model.
- **2026-11-23:** **Health record, read by every specialist.** Patients asked to record their own details and have the agents fetch them, and one-value-per-field memory overwrote a second allergy. Entries live in the existing profile namespace (old items read as entries, so no migration). Each conversation starts with the full record (allergies stay in context even on Flash-Lite); `get_health_record` returns the current version, and a `<health_record_updated>` note names what the patient changed mid-conversation. No embeddings yet: a record is ≤ 100 short entries, so fetching it whole beats search; semantic search waits for notes and episode summaries. Cost: one store read per turn, an extra model call after an edit, and a larger first turn (capped at 6,000 chars).
- **2026-11-23:** **Weight plan + AI Nutrition Coach.** Owner's choices: AI-estimated food calories (editable, or typed), baseline + logged exercise, lb by default with a metric switch, feedback on request. All arithmetic is code; the model only turns text into items/MET and writes advice from computed numbers. Safety is enforced in code, not just the prompt: adults only, screening checkbox (pregnancy, eating disorder), goal BMI ≥ 18.5, ≤ 1 kg/week, deficit ≤ 1,000, floor 1,200/1,500 kcal. Not "dietitian" (a licensed title). Log in the store (8-digit `day` keys) rather than app tables, so user deletion and tests stay uniform. Cost: a model call per meal (Flash-Lite), and estimates within roughly 15–25%.
- **2026-11-23:** **Phase 5 memory.** Summaries, not raw transcripts, are what later conversations see: short, identifier-free, cheap to embed. They're written in the background on the light model on a doubling schedule (4, 8, 16 messages) to spare the free-tier quota, with one retry and a catch-up because the light models 503 too. Search embeds only summaries and drops weak matches (≥ 0.77) instead of always returning the top 3, which would hand the agent unrelated history. Privacy stance: summaries are kept without a consent prompt (unlike record facts), but they're listed read-only on the Health record page and deleted with their conversation, emergency-only conversations are never summarized, and summaries carry no identifiers. Regenerate forks the checkpoint rather than editing history (invariant 1). The vector table is created at startup (idempotent) as well as by `migrate`. Cost: one or two light-model calls per conversation, one embedding per summary and per search.
- **2026-11-24:** **Phase 6, the parts that don't wait on auth or hosting.** Rate limits live in Postgres rather than process memory so several workers share them (cost: one upsert per limited request; fixed windows allow 2× at a boundary; until real auth, a client could rotate dev user ids). Logging is PHI-safe by rule (invariant 16) after finding that `httpx` logged MedlinePlus URLs containing the patient's search terms. One Dockerfile, two targets: the UI image installs only the `frontend` group and can't import server code; building it caught `python-multipart` missing from the declared dependencies (it only arrived indirectly in dev). One API worker per container: the lease, limits, and store are in Postgres, so scale by containers (MedlinePlus cap and model breaker stay per process). Embedding task types unified after finding the Postgres store embeds queries as documents.
- **2026-11-24:** **Patients can turn conversation memory off** (owner's decision; was open decision 3). One switch, on by default, on the Health record page. Off deletes the saved summaries rather than keeping them unused, stops new ones (and the catch-up), keeps them out of first-turn context, and makes `search_past_conversations` answer that memory is off. AI titles continue (a label in the patient's own list, not memory); the health record is unaffected. Cost: turning it back on starts from nothing.

## Maintaining this file

- Update **Status**, **Roadmap** checkboxes, and **Commands** whenever a phase lands or a command changes.
- Add a dated **Decision log** entry for every architectural choice, including why and what it costs.
- When a design detail changes, update `docs/architecture.md` too. This file stays the summary, and the docs hold the depth.
- Keep this file under about 250 lines. Move detail into `docs/`.
