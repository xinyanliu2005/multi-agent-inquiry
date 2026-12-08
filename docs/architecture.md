# Architecture: 智能医疗客服系统 (Multi-Agent Medical Inquiry Assistant)

This document is the detailed design. [CLAUDE.md](../CLAUDE.md) is the summary and holds the rules, and [langgraph-walkthrough.md](langgraph-walkthrough.md) explains the LangGraph concepts used here. The LLM provider is **Google Gemini** (Gemini API, free tier for development). The project was originally designed for Claude, and §8 explains what changed and why. The product language is **English** (US defaults: 911, crisis line 988); Chinese input still works, because the red-flag layer is bilingual and agents reply in the patient's language.

---

## 1. Goals and non-goals

**Goals**

- A patient-facing assistant that handles symptom inquiry (问诊), medical knowledge questions, report interpretation (报告解读), and general service questions.
- A real multi-agent design: clear responsibilities per agent and an explicit, inspectable control flow.
- Durable conversations that survive restarts and can be resumed, browsed, branched, and deleted.
- Personalization across sessions through consented long-term memory.
- Production-shaped engineering: async I/O, pooled DB connections, streaming, observability, tests, and evals.
- Runs at zero cost in development (Gemini API free tier, local Postgres).

**Non-goals**

- This is not a medical device and does not diagnose, prescribe, or replace a clinician. The product is triage, explanation, and navigation.
- No EHR or HIS integration in v1. Appointments are informational only.
- No real patient data in development. Use synthetic or de-identified data only. This is doubly required on the Gemini free tier, where Google may use prompts and responses to improve its products (§12).

---

## 2. System overview

```mermaid
flowchart LR
    subgraph Client
        UI[Streamlit UI]
    end
    subgraph API["FastAPI process (× N workers)"]
        R1["/chat (SSE)"]
        R2["/sessions"]
        R3["/documents"]
        G[[Compiled LangGraph<br/>one per process]]
        DOC[Document service]
        POOL[(AsyncConnectionPool)]
    end
    subgraph Postgres["PostgreSQL 17 + pgvector"]
        CP[(checkpoints*<br/>LangGraph-owned)]
        ST[(store*<br/>LangGraph-owned)]
        APP[(sessions, documents<br/>app-owned)]
    end
    GEMINI[(Gemini API<br/>generateContent · files)]

    UI -- HTTP + SSE --> R1 & R2 & R3
    R1 --> G
    R2 --> G
    R3 --> DOC
    G -- AsyncPostgresSaver --> POOL
    G -- AsyncPostgresStore --> POOL
    R2 --> POOL
    DOC --> POOL
    POOL --> CP & ST & APP
    G --> GEMINI
    DOC --> GEMINI
```

The API processes are **stateless**. All conversation state lives in Postgres checkpoints, so any worker can serve any session, which lets you scale horizontally behind a load balancer.

### Request lifecycle (one chat turn)

```mermaid
sequenceDiagram
    participant U as UI
    participant A as FastAPI /chat
    participant T as Turn task
    participant G as LangGraph
    participant S as Supervisor
    participant X as Specialist
    participant M as Gemini API
    participant P as Postgres

    U->>A: POST /api/sessions/{id}/chat {text, attachments}
    A->>P: ownership check, no pending interrupt, acquire run lease
    A->>T: start background task (graph.astream → queue)
    A-->>U: SSE stream reads the queue
    T->>G: astream({"turn_input": ...}, thread_id, context, stream_mode=[custom, updates])
    G->>P: load latest checkpoint (thread_id)
    G->>G: load_context (stage the turn; memory on the first turn)
    G->>S: supervisor
    S->>S: red-flag rules / attachment rule / requested agent / hop limit
    S->>M: route (structured output, flash-lite, thinking=low)
    S-->>G: Command(goto="compose")
    G-->>U: SSE route
    G->>G: compose (compact a long thread; prefetch for the agent; append the turn)
    G->>X: inquiry (call_model)
    loop tool loop
        X->>M: generate_content_stream (thinking=medium)
        M-->>X: text deltas
        X-->>U: SSE token (via stream_writer → queue)
        X->>X: inquiry_tools (function calls → one function_response Content)
    end
    G->>P: checkpoint after every step
    T->>P: release lease, set last_agent / title
    T-->>U: SSE done
```

---

## 3. The agent graph (hub-and-spoke / 中心辐射式)

```mermaid
flowchart TD
    START((START)) --> LC[load_context<br/>stage the turn]
    LC --> SUP{supervisor}
    SUP -- new turn --> CO[compose<br/>compact, prefetch, append]
    CO -- red flag / LLM risk=emergency --> EM[emergency<br/>template, no LLM]
    CO -- attachment --> REP
    CO -- requested / LLM route --> INQ & KNO & REP & NUT & GEN
    INQ[inquiry 问诊] <--> INQT[inquiry_tools]
    KNO[knowledge 医学知识] <--> KNOT[knowledge_tools]
    REP[report 报告解读] <--> REPT[report_tools]
    NUT[nutrition 营养] <--> NUTT[nutrition_tools]
    GEN[general 通用客服] <--> GENT[general_tools]
    INQ & KNO & REP & NUT & GEN --> END1((END))
    EM --> END1
    INQT & KNOT & REPT & NUTT & GENT -. handoff .-> SUP
    SUP -- "handoff re-entry (named target or router)" --> INQ & KNO & REP & NUT & GEN
```

### 3.1 Agents

| Agent | Responsibility | Tools | Model / thinking | Output style |
|---|---|---|---|---|
| **supervisor** | Classify the turn and pick one specialist, plus a risk level | none (structured output) | `gemini-3.5-flash-lite` / low | `{agent, risk_level, reason}` |
| **inquiry** · *AI Care Navigator* | Collect symptoms step by step, assess urgency, recommend a department | `save_patient_info`, `get_health_record`, `handoff` | `gemini-3.8-flash` / medium | One or two focused follow-up questions per turn, then a structured summary and department suggestion |
| **knowledge** · *AI Health Librarian* | General medical knowledge questions | `search_medlineplus`, `get_health_record`, `handoff` | `gemini-3.8-flash` / medium | Plain-language answer citing the MedlinePlus pages it used |
| **report** · *AI Results Guide* | Explain reports: abnormal values, what they generally mean, what to ask the doctor | `get_report`, `ask_report`, `save_patient_info`, `get_health_record`, `handoff` | `gemini-3.8-flash` / medium | Walkthrough of flagged values with page references |
| **nutrition** · *AI Nutrition Coach* | Review the patient's weight/food/exercise log and plan tomorrow's meals within the computed target | `get_nutrition_log` (forced first), `get_health_record`, `handoff` | `gemini-3.8-flash` / medium | Two-to-three-sentence review, then four meals with approximate calories; kind, never shaming |
| **general** · *AI Front Desk* | Greetings, how to use the service, hospital FAQ, off-topic, fallback route, "what's in my record?" | `get_health_record`, `handoff` | `gemini-3.8-flash` / low | Short and friendly. Steers medical questions back through handoff. |
| **emergency** | Immediate safety response | none | n/a | Fixed, localized template (911 / nearest ER / crisis line 988 by default) |

Patient-facing names are AI care-team roles, never licensed titles ("doctor", "nurse"): California AB 489 (in force 2026-01-01) prohibits AI from implying a healthcare license. These are the tools each agent may *execute*, and (`TOOL_DECLARATIONS=per_agent`, the default since 2026-11-28) the only ones it *declares*; `shared` declares every specialist's tools to every agent (§7). Since the trackers, lab trends, and checklist landed, inquiry also has `get_tracker_log`, knowledge and general `get_preventive_checklist`, report `get_lab_history`, and nutrition `get_tracker_log`. Model and thinking level are per-agent env settings (`MODEL_<AGENT>`, `THINKING_<AGENT>`).

### 3.2 Routing: deterministic first, then LLM

The supervisor applies these steps in order, and the first match wins:

1. **Red flags** (`safety/red_flags.py`, fresh turns only): curated zh and en patterns for cardiac, respiratory, stroke, consciousness, bleeding, anaphylaxis, severe headache, pregnancy, trauma, self-harm, and poisoning. A match sends the turn to `emergency` without any model call. Two refinements keep the deterministic layer usable:
   - **Clause-scoped negation.** "没有胸痛，也没有呼吸困难" / "no chest pain or shortness of breath" is a typical answer to the inquiry agent's own screening questions and must not trigger. A negator (没有/无/未/否认/no/without/don't have…) governs a match only within the same clause, and only when no scope breaker (但是/现在/突然/but…) sits in between. Non-negating uses such as 没想到 and 无缘无故 are excluded.
   - **Educational framing.** "胸痛的常见原因有哪些" is a knowledge question. For physical categories only, a match is skipped when the text has an explicit educational marker and no personal or present-tense cue (我, 孩子, 现在, 突然, I, my, now…).
   - **Past episodes.** "I had chest pain last year that turned out to be reflux" is history. For physical categories only, a match is skipped when its sentence carries a past-time marker (last year, years ago, turned out, 去年, 以前…) and nothing in the message brings it to the present (now, again, today, 现在, 又…).
   - **Self-harm and poisoning are never skipped**, by any rule.
   - **Coverage, measured 2026-12-04:** the routing eval's 15 emergency phrasings showed the patterns caught only 6; the router's model-based risk check was the only layer catching the rest. That made the follow-up shortcut (2c) unsafe for any phrasing outside the escalation words. New patterns now catch all 15: pressure in the middle of the chest spreading to the arm, lips or tongue swelling, an infant who is floppy or hard to wake, can't move one side, a large number of pills or pills taken on purpose, "don't see the point anymore" and goodbye letters, a head injury with vomiting or confusion, pregnancy with a severe headache or flashing lights, and 胸口压着 with cold sweat. There are no false alarms on the 49 non-emergency routing cases, and `evals/red_flags.jsonl` now has 81 emergencies and 34 negatives, all passing. The shortcut's escalation words were also widened (pills, tablets, swelling, floppy, goodbye, pregnant, vision, 药, 肿, 怀孕, 遗书).
2. **Attachments**: if this turn carries new document IDs, it goes to `report`. A turn the UI asked for a specific specialist (`ChatIn.agent`, e.g. "Plan tomorrow") goes there.
3. **Hop limit**: if `hops >= 2`, the turn goes to `general`.
2c. **Follow-up answers** (`ROUTER_SKIP_FOLLOW_UPS`, on by default): if the specialist's last reply ended with a question and this message is a short (≤ 160 characters) answer with no escalation words (worse, suddenly, chest, bleeding, 突然, 加重…), it stays with that specialist without a router call. The router prompt already said follow-up answers belong to the asker; this saves its 1–2 s and a quota request on those turns. Red flags still run first, and escalation words, longer messages, and Front Desk questions go to the router, whose model-based risk check is the one thing skipped on calm follow-ups.
3b. **Named handoff**: on a handoff re-entry, if the handoff named a specialist (`handoff {reason, to}`) other than the one handing off, the turn goes there without a router call. Red flags and the router's risk check already ran on this message at hop 0, and the risk level carries over.
4. **LLM router**: a structured-output call (`response_json_schema` from the Pydantic `RouteDecision`, which also carries `search_terms`: for the Librarian, 1–3 English words naming the health topic, which `compose` searches on MedlinePlus before the Librarian's first call) over a compact rendering of recent turns plus the current message (and the handoff reason when re-entered). `risk_level == "emergency"` also sends the turn to `emergency`, which is defense in depth for phrasings the regexes miss. After a handoff, the router is never allowed to send the turn back to the agent that handed off.

The router gets a fresh request each turn (frozen system instruction + one rendered user message), so it never replays shared history. On a new turn it routes the **staged** message (`pending_turn`): the supervisor hands over to `compose`, which appends the turn only now, with the routed agent's prefetched data (§5.2). If the router call fails (quota, outage, bad output), a patient mid-conversation stays with the current specialist; otherwise the turn goes to `general` rather than failing.

### 3.3 Handoffs and the hop limit

A specialist that realizes the request is outside its scope calls the `handoff(reason, to?)` function. Its `{agent}_tools` node appends the function response and returns `Command(goto="supervisor", update={"hops": hops + 1, "handoff_reason": reason, "handoff_to": to})`. A named target saves the router call a handoff used to cost (agent → router → agent becomes agent → agent). The supervisor stops routing once `hops >= 2` and sends the turn to `general`. Together with `recursion_limit` and the per-turn tool budget, this keeps every turn bounded.

Specialists **never** call each other directly. All coordination flows through the hub, which keeps responsibilities clear and the control flow auditable.

### 3.4 Specialist structure: a node group per agent

Each specialist is added to the main graph by one factory, `add_agent(builder, AgentConfig, ...)`, as two nodes, plus a third for agents with confirmation-gated tools (inquiry, report):

```mermaid
flowchart LR
    S((supervisor)) --> CM["{agent}<br/>call_model"]
    CM -- "function calls" --> RT["{agent}_tools<br/>run_tools"]
    CM -- "a gated call (save_patient_info)" --> CF["{agent}_confirm<br/>interrupt()"]
    CF --> RT
    CM -- "text only / fallback" --> E((END))
    RT -- "Command(goto={agent})" --> CM
    RT -- "handoff: Command(goto=supervisor)" --> S
```

- `call_model` passes history through `render_for_agent`, streams a Gemini turn, forwards visible text deltas through `runtime.stream_writer`, and appends the model `Content` (all parts as JSON dicts, signatures intact) to state. Once `max_tool_rounds` is spent, it calls with function-calling mode `NONE`.
- `run_tools` executes every function call from the last model turn, concurrently (`asyncio.gather`; consent-gated writes run one at a time after the rest), validates args against each tool's Pydantic model, and appends **one** user `Content` containing every `function_response` in the calls' order, each echoing its call `id`. A failure becomes `{"error": ...}` and is never dropped.
- `call_model` records each reply's token usage in `message_meta` (`{prompt, cached, out, thoughts}`) and `last_prompt_tokens`, which drives compaction (§8.2). A forced first call (`must_start_with`) is skipped when `compose` already put the agent's data in the turn.
- Failure handling: an `LLMError`, a blocked response, or a broken turn (`MALFORMED_FUNCTION_CALL`, `MISSING_THOUGHT_SIGNATURE`…) appends a canned model reply (`kind="fallback"`) instead of raising. History stays alternating, and the user sees the outcome after a refresh. Partial output of a blocked turn is never persisted (the UI gets a `replace` event).
- `confirm` (only for agents with gated tools) runs each gated call's side-effect-free `precheck` and otherwise calls `interrupt()` once per gated call, recording `approved`/`declined`/`unchanged` in `state["confirmations"]`. Nothing in it writes anywhere, because the whole node re-runs on every resume (resume values match `interrupt()` calls by order). `run_tools` then executes all calls, gated ones included, using the recorded decision, so every response still goes back in one Content.

**Why not compiled subgraphs?** The original design made each specialist a compiled subgraph. Two LangGraph behaviors make that incorrect with our append-only `messages` list. Both were reproduced on langgraph 1.2.24:

1. A subgraph used as a node returns its **full** state, and the parent's append reducer adds the whole history again (`['user', 'user', 'model-msg']`). The usual fix, message IDs plus a dedupe reducer, would mean adding keys the Gemini API rejects, or keeping a parallel id list.
2. A `Command(graph=Command.PARENT)` handoff applies only the command's update, so the subgraph's earlier writes are dropped. The parent ended up with `['user', 'handoff-result']`: a function response with no function call, which the API rejects.

Node pairs keep the same factory ergonomics ("adding an agent means writing a config"), with none of these pitfalls.

`AgentConfig` holds `name`, `system_prompt` (loaded once from `prompts/<name>.md` + `_safety.md`), and `tools` (a frozen tuple whose declarations are computed once). Model and thinking level come from `Settings`.

---

## 4. State design

```python
@dataclass(frozen=True)
class RunContext:  # per-run, NOT checkpointed (context_schema)
    user_id: str  # from auth
    session_id: str
    locale: str = "en-US"
    emergency_number: str = "911"
    crisis_hotline: str = "988"


class InquiryState(TypedDict, total=False):  # checkpointed
    messages: Annotated[list[dict], append_only]  # Gemini Content dicts, JSON mode
    message_meta: Annotated[list[dict], append_only]  # parallel: {agent, kind, text?}
    turn_input: TurnInput | None  # graph input {text, attachments}; consumed by load_context
    route: dict | None  # last routing decision
    active_agent: str | None
    last_finish: Literal["tools", "done"] | None  # drives call_model → next-step edge
    hops: int  # reset each turn by load_context
    tool_rounds: int  # reset each turn by load_context
    handoff_reason: str | None
    confirmations: dict[str, Decision] | None  # consent answers for the last model turn
    context_loaded: bool  # long-term memory injected for this thread?
    record_seen: dict[str, list[str]]  # health record entries this thread has seen
    pending_attachments: list[str]  # document ids for this turn
    requested_agent: str | None  # ChatIn.agent for this turn
    pending_turn: PendingTurn | None  # staged by load_context, appended by compose
    prefetched: str | None  # agent whose data compose put into this turn
    handoff_to: str | None  # specialist a handoff named (skips the router)
    window: ContextWindow | None  # compaction: {start, summary, turns}
    last_prompt_tokens: int  # size of the latest specialist request
```

- `messages` uses the Gemini wire format directly: `{"role": "user" | "model", "parts": [...]}`, where parts are `text`, `function_call`, `function_response`, and (Phase 4) `file_data`, each optionally carrying a base64 `thought_signature`. They are produced by `part.model_dump(mode="json", exclude_none=True)` and passed back to the SDK unchanged.
- `message_meta` is parallel to `messages`, because the API rejects unknown keys. It carries attribution (`agent`), a `kind` (`user`, `model`, `tool`, `emergency`, `fallback`), and for user turns the raw `text`, which the UI and router use without parsing the context part.
- The `append_only` reducer only appends. That is invariant 1 in [CLAUDE.md](../CLAUDE.md), enforced at the type level.
- A new turn's input is `turn_input`, not a message. `load_context` stages its parts, and `compose` appends exactly one user `Content` per turn after routing. That keeps strict user/model alternation, lets the first turn carry long-term memory as an extra part, and lets any turn carry the routed agent's prefetched data.
- Per-request facts (`user_id`, locale, emergency numbers) live in `RunContext`, not state.

---

## 5. Two-layer memory (双层记忆)

| | Short-term | Long-term |
|---|---|---|
| Component | `AsyncPostgresSaver` (checkpointer) | `AsyncPostgresStore` |
| Scope | One thread (= one session) | One user, across all sessions |
| Holds | Full `InquiryState` snapshot after every graph step | The patient's health record, report extractions, episode summaries, weight plan and log, tracker readings, preventive checklist |
| Written by | LangGraph automatically | The patient (Health record page), `save_patient_info` (with consent), document pipeline, the after-turn summarizer |
| Read by | LangGraph automatically, plus session APIs (history, fork) | `load_context` node, `get_health_record` and `get_report` tools, record API |
| Enables | Multi-turn context, crash recovery, resume, history, time-travel/fork, `interrupt()` | Personalization ("you mentioned a penicillin allergy last time"), report recall |
| Retention | Until session deleted (optionally `aprune` old checkpoints) | Until user deletes, with optional `TTLConfig` on episodes |

### 5.1 Long-term namespaces

| Namespace | Key | Value |
|---|---|---|
| `("patients", user_id, "profile")` (the health record) | section for one-value sections (`sex`), else `<section>-<10 hex>` | `{section, text, source, evidence?, session_id?, created_at, updated_at}` |
| `("patients", user_id, "reports")` | document id | `{filename, report_type, date, extraction: MedicalReport, summary}` |
| `("patients", user_id, "episodes")` | thread id | `{summary, topic, title, agent, message_count, ended_at, search_text}`; only `search_text` is embedded |
| `("patients", user_id, "weight_plan")` | `plan` | `{height_cm, birth_year, sex, activity, goal_kg, pace_kg_week, units, screening_ok, updated_at}` |
| `("patients", user_id, "weight_log")` | `w-<day>`, `f-<day>-<hex>`, `x-<day>-<hex>` | weight `{kind, day, weight_kg}`; food `{kind, day, meal, text, items, kcal, source, confidence, note}`; exercise `{kind, day, text, activity, minutes, met, kcal, source}` |
| `("patients", user_id, "vitals")` | `bp-<day>-<hex>`, `glucose-<day>-<hex>`, `symptom-<day>-<hex>` | `{kind, day, time, note, created_at}` + `{systolic, diastolic, pulse}` / `{mg_dl, timing}` / `{symptom, severity}` (§5.6) |
| `("patients", user_id, "preventive")` | `checklist` | `{profile: {age, sex, pregnant, sexually_active, tobacco_use}, done: {item_id: {on, note}}}` (§5.8) |
| `("patients", user_id, "settings")` | `privacy` | `{conversation_memory}` (absent = on) |

Items written before the health record existed (`{value, ...}` keyed by field) are read as entries of that field, so no migration was needed. Conversation summaries are searchable by meaning (§6.1).

### 5.2 How memory reaches the model (cache-safe)

[context.md](context.md) walks through every model request field by field; this is the summary.

Memory is **never** templated into the system instruction. That would change the prompt every session and defeat implicit caching (invariant 2). Instead:

1. On the first turn of a thread, `load_context` reads (concurrently) the health record (or a note that it is empty), a 14-day summary of home readings (§5.6), and the 3 most recent conversation summaries. After routing, `compose` puts them in a `<patient_context>…</patient_context>` text part **ahead of the user's text in the same user `Content`**, with the routed agent's prefetched data, if any, between them (record capped at 6,000 characters). It then sets `context_loaded = True` and remembers which entries it showed (`record_seen`). Gemini has no system role inside `contents`, and a separate user message would break alternation. The tag and the instruction to treat it as data keep it from acting like instructions.
2. Saves made in the conversation (consent card) are already visible in history, because the `save_patient_info` call and response are part of the transcript.
3. Edits the patient makes on the Health record page mid-conversation are not. On every later turn `load_context` compares the record with `record_seen`; if the patient added, edited, or removed entries (the conversation's own saves don't count), it adds a `<health_record_updated>` part naming the changed sections. The agent then calls `get_health_record` for the current version. The note costs nothing when nothing changed, and history stays append-only.
4. A new session picks up everything at its own step 1.

The UI never shows the context part; it renders `message_meta.text`.

### 5.3 Writing memory requires consent

1. The model calls `save_patient_info({field, value, evidence})`. The schema has no user id, and `extra="forbid"` rejects one.
2. `{agent}_confirm` checks whether the same value is already on file (if so: `unchanged`, no prompt). Otherwise it calls `interrupt({"type": "confirm_save", "field", "label", "value", "agent", "call"})`. The run pauses and checkpoints, and the SSE stream emits `interrupt`.
3. The UI replaces the input with a consent card ("Remember this for future visits? Allergies: penicillin", buttons **Remember** / **Don't remember**). `/chat` returns 409 until it's answered, and `GET /api/sessions/{id}` returns `pending_interrupts`, so the card survives a refresh.
4. `POST /api/sessions/{id}/resume {approved}` resumes with `Command(resume=approved)`. `run_tools` adds an entry `{section, text, source: "patient_confirmed", evidence, session_id, ...}` on approval (one-value sections are replaced, list sections gain an entry), or tells the model the patient declined (and not to ask again this session).
5. Everything saved this way appears on the patient's Health record page, labeled "From a conversation", where it can be edited or removed (§5.4).

### 5.4 The health record

Patients keep their own record: "About you" (age range, sex, pregnancy status; one value each) and lists of allergies, conditions, current medications, past surgeries, family history, and other notes. They type entries on the Health record page (`source: "patient_entered"`), and facts they confirm in a conversation land there too (`patient_confirmed`). Editing an entry makes it patient-entered. The record holds at most 100 entries of ≤ 300 characters, each cleaned to one line.

The agents read it two ways: a full copy at the start of each conversation (§5.2), so safety-relevant facts like allergies are in context even on the lighter fallback model, and `get_health_record` for the current version when the record changed or the answer depends on it. This is retrieval by tool call, not by embeddings. A record is small, so returning it whole (optionally filtered by section) is more reliable than similarity search. Embedding search is used where it pays off: over conversation summaries, which accumulate without bound (§6.1).

Record text is patient-typed, so it is treated as data: it only ever appears inside tags or function responses, `<` and `>` are neutralized so an entry can't close a tag, and it never reaches a system instruction.

### 5.5 The weight plan

The patient logs weight, food, and exercise on the Weight page; the AI Nutrition Coach reviews it on request ("Plan tomorrow"). The split of work is deliberate: **the model reads text and writes advice; code does every number.**

| Quantity | How it is computed (`nutrition/energy.py`) |
|---|---|
| Baseline burn | Mifflin-St Jeor BMR (weight that day, carried forward from the last weigh-in; height; age from birth year; sex, or the average of both formulas for "prefer not to say") × a daily-activity factor (1.2 / 1.375 / 1.55 / 1.725). The factor describes daily life only, because workouts are logged separately |
| Exercise | The model returns activity, minutes, and a Compendium MET value; code computes net calories `(MET − 1) × 3.5 × kg / 200 × min` at the patient's weight that day (resting burn is already in the baseline) |
| Food | The model splits a description into items with calories (Flash-Lite, structured output, `confidence`); the patient can edit any total or type calories to skip the model |
| Target intake | Baseline − pace × 7,700 kcal/kg ÷ 7, with the deficit capped at 1,000 kcal/day and the target never below 1,200 kcal (women) / 1,500 kcal (men or unspecified); no deficit once the goal is reached |
| Balance | Eaten − (baseline + exercise); shown only for days with food logged, so an empty day never looks like a deficit |

**Safety is enforced in code, not only in the prompt.** `PUT /api/me/weight/plan` refuses (422, in plain words) anyone under 18, anyone who doesn't confirm the screening checkbox (pregnancy or breastfeeding, a current or past eating disorder), goals below BMI 18.5 (the minimum is shown in both units), and paces above 1 kg (~2 lb) a week. The coach prompt adds: never suggest eating below the target, fasting, purging, or diet pills; respond to signs of disordered eating with care and a referral instead of calorie advice; check the health record for allergies, conditions, and diet-sensitive medicines first. Red flags still run before any agent, including when the UI requests the coach.

**Data.** The plan and log live in the long-term store (§5.1), one item per entry, so editing one meal never rewrites a day and deleting a user still means deleting `("patients", user_id, ...)`. `day` is stored as an 8-digit number (`20261123`): LangGraph's in-memory store compares range filters numerically and the Postgres store compares them as text, and a fixed width makes both orders identical.

**The coach.** `get_nutrition_log` returns the plan and the last 1–30 days as compact text with every number precomputed (in the patient's units). Like the Librarian's search, it is forced as the coach's first call of a turn (Gemini mode `ANY`), so advice always rests on the actual log even on a fallback model. "Plan tomorrow" starts a new conversation with `ChatIn.agent = "nutrition"`; the supervisor honors that after the red-flag check, without a router call.

### 5.6 Trackers: blood pressure, blood sugar, symptom diary

Patients log home readings on the **Health trackers** page; each is one store item (§5.1) with an optional local time and note. Classification is code (`vitals.py`), returned with every reading as `level {label, tone, advice}`, so the page, the first-turn summary, and the agents use the same words:

- **Blood pressure:** the American Heart Association categories: normal (< 120 and < 80), elevated (120–129 and < 80), stage 1 (130–139 or 80–89), stage 2 (≥ 140 or ≥ 90), plus a **severe** band (≥ 180 or ≥ 120). The severe advice is to rest 5 minutes and measure again, contact the doctor right away if it stays there, and call 911 with chest pain, shortness of breath, back pain, numbness or weakness, vision changes, or trouble speaking. Low (< 90 or < 60) is noted. The page shows the severe guidance in red at the top when the latest reading from the last two days is in that band, the only use of red outside emergency replies.
- **Blood sugar** (stored in mg/dL; the page converts to mmol/L at 18.016): very low (< 54), low (< 70), above the usual target (> 130 fasting or before a meal, > 180 otherwise), very high (≥ 300). The labels say "usual target range" and the page says targets differ per person.
- **Symptom diary:** a free-text symptom (cleaned to one line, `<` `>` neutralized wherever it reaches the model) and a 0–10 severity.

Readings sort by day, then by the patient's time (untimed last, in the order logged). The first turn of a conversation carries a 14-day summary (counts, averages, how many in the stage 2 or severe range, the latest with its label, symptom frequencies); `get_tracker_log` (Care Navigator, Nutrition Coach) returns that summary plus the last 40 readings. The Care Navigator's prompt uses the app's labels without re-classifying and repeats the 911 advice for a severe reading with symptoms. The summary for your doctor includes the last 30 days as `<home_readings>`.

### 5.7 Lab results over time

Nothing new is stored: `labs.py::lab_series` reads every extraction in `reports` and lines up the same test across reports. Matching is deliberately conservative, because merging two different tests would draw a false trend:

- the test key is the printed abbreviation in trailing parentheses if there is one ("White blood cell count (WBC)" → `wbc`), else the lowercased name with punctuation collapsed;
- the unit must match after normalizing case, spaces, `μ`/`u`, and `^`, so mg/dL and mmol/L stay separate series, and nothing is converted;
- values are parsed from the printed text (`<0.5` → 0.5 with the qualifier kept); non-numeric results ("Negative") are listed but not charted;
- reference ranges parse `3.5-5.0`, `3.5 – 5.0`, `<200`, `> 40`, `≤5.6`; the band drawn is the newest report's;
- the date is the printed report date when one of a dozen formats parses (US, ISO, `Mar 14, 2026`, `2026年3月14日`, …), else the upload date.

Series with two or more numeric points come first, then those whose latest result is flagged. The **Lab results over time** page charts one test with its reference band and lists every test with its latest value and change; `get_lab_history` gives the Results Guide each matching test oldest to newest with report id and page (25 tests × 8 points), and the prompt asks it to cite both reports' pages and to say that small changes, or changes between labs, may not mean much. Deleting a report removes its points everywhere.

### 5.8 Preventive care checklist (MyHealthfinder)

`preventive.py` calls the **MyHealthfinder API v4** of the U.S. Department of Health and Human Services (ODPHP): `GET https://odphp.health.gov/myhealthfinder/api/v4/myhealthfinder.json?age=&sex=&pregnant=&sexuallyActive=&tobaccoUse=` (free, no key; v2 and v3 were retired in August 2026). Its recommendations come from the USPSTF, CDC's ACIP, and HRSA, and arrive as `Result.Resources.All.Resource[]` with `MyHFTitle`, `MyHFCategory` (Screenings/visits/vaccines, Concerned about, At risk for, Sexual health), and `AccessibleVersion` (the item's page). The terms of use ask apps to show the MyHealthfinder logo and a link and not to alter the content, so:

- titles and categories are shown exactly as returned (only trimmed), never rewritten by a model;
- links pass through only if they start with `https://odphp.health.gov/` (else the MyHealthfinder home page);
- the page shows the logo (served by health.gov) linking to MyHealthfinder, with an attribution line;
- the agents' tool output ends with the attribution, and the prompts require titles as given, each linked, ending "Source: MyHealthfinder (health.gov)".

Answers are cached in-process for 24 hours per input combination (256 at most). The query carries age and sex, so request URLs must never be logged (HTTP client loggers stay at WARNING). The patient's answers and ticks live in `preventive` (§5.1); a profile change keeps the ticks. Only "Screenings/visits/vaccines" items get tick boxes; the other categories are reading lists, since "done" doesn't fit "Concerned about: anxiety". `get_preventive_checklist` (Health Librarian, Front Desk) uses the saved answers or an age and sex the patient stated, and returns the items with the patient's ticks; the Librarian's first call may be it (mode `ANY` with search, checklist, or handoff).

---

## 6. Session management (会话管理)

LangGraph's checkpointer is keyed only by `thread_id`, so the app keeps its own `sessions` table to list a user's sessions efficiently with titles and status.

```sql
CREATE TABLE sessions (
  id             uuid PRIMARY KEY,            -- = LangGraph thread_id
  user_id        text NOT NULL,
  title          text,
  status         text NOT NULL DEFAULT 'active',   -- active | archived
  last_agent     text,
  running_until  timestamptz,                 -- run lease (see below)
  created_at     timestamptz NOT NULL DEFAULT now(),
  updated_at     timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX sessions_user_updated ON sessions (user_id, updated_at DESC);
```

| Operation | Implementation | Status |
|---|---|---|
| Create | Insert a row; the thread comes into being on the first graph run | ✓ |
| List | `SELECT ... WHERE user_id = $1 ORDER BY updated_at DESC` | ✓ |
| Load messages | `graph.aget_state(config)` → `render_for_ui(messages, message_meta)` (text only, with agent attribution; tool traffic and context hidden) | ✓ |
| History / checkpoints | `graph.aget_state_history(config)` → step, source, next, created_at, checkpoint_id | ✓ |
| Rename / archive | `PATCH` | ✓ |
| Delete | `checkpointer.adelete_thread(id)`, the session's documents everywhere (Files API, extractions), its episode (and vector), then the row (documents cascade) | ✓ |
| Run lease | Atomic `UPDATE ... SET running_until = now()+lease WHERE running_until IS NULL OR < now()`; 409 if held; released when the turn task ends; expires if a worker dies | ✓ |
| Regenerate last answer | `POST /regenerate`: the newest checkpoint with `next == ("supervisor",)` whose last message is the patient's (a handoff re-entry ends on a tool response), streamed with input `None`. LangGraph forks a branch; the old one stays in history; side effects (a confirmed save) aren't undone. UI: "Try again" | ✓ |
| Resume an interrupt | `astream(Command(resume=value), config)` | ✓ |
| Auto title | The first message truncated to 40 chars at once, then an AI title (2–6 words, light model) after the turn while the title is still that default, so a rename always wins (`set_title_if`) | ✓ |
| Episode summary | After a turn, in the background, at 4 messages and each time the conversation doubles; one retry after 20 s; then one other stale conversation is caught up (§6.1) | ✓ |

Ownership check: every session endpoint verifies `sessions.user_id == auth user` before touching the graph, and returns 404 (not 403) on a mismatch.

**Why the run lease:** two tabs, a double submit, or a retry hitting another worker would otherwise run two turns on one thread concurrently, interleaving checkpoint writes and history.

### 6.1 Remembering past conversations

Later conversations see **summaries**, not transcripts: one or two identifier-free sentences plus a topic, written by the light model from the patient/assistant text (`prompts/episode.md`, transcript in tags). The housekeeping task runs after the run lease is released and is tracked in `runs`, so shutdown waits for it. Emergency-only conversations make no model call.

**Privacy stance.** Unlike health record facts, summaries are kept without a consent prompt. In exchange they carry no identifiers, are listed read-only on the Health record page ("From your past conversations"), are deleted with their conversation (vector included), and are never written for emergency-only conversations. Patients can switch it off (the owner's decision, 2026-11-24): **Remember my conversations** on the Health record page (`PUT /api/me/settings {conversation_memory: false}`, stored at `("patients", user_id, "settings")`). Off deletes the saved summaries, stops new ones and the catch-up, keeps them out of first-turn context, and makes the recall tool say memory is off instead of guessing. Titles continue; the health record is unaffected.

Two ways back in:

1. **Recency, every time.** A new conversation's first user turn carries the 3 most recent summaries in `<patient_context>`.
2. **Meaning, on demand.** `search_past_conversations {query}` (every specialist) embeds the query (`gemini-embedding-001`, 768 dims, `RETRIEVAL_DOCUMENT` like the summaries, because LangGraph's Postgres store embeds queries with `aembed_documents`; using the same type in `aembed_query` keeps the in-memory store used in tests scoring like production; vectors normalized) and asks the store for the nearest summaries. Matches below cosine 0.77 are dropped: calibrated on a synthetic set where related queries scored 0.80–0.85 and unrelated summaries 0.67–0.74, so the agent isn't handed unrelated history. With no close match, no index, or an embedding failure, the tool returns the most recent summaries labeled as such (or shared-word matches without an index).

The store's index config embeds only the `search_text` field, which only episodes carry, so health record and weight log writes never cost an embedding call. The vector table (`store_vectors`, pgvector, HNSW) is created by `migrate` and, idempotently, at API startup when a key is set. Measured live (2026-11-23): "blood fats test" → the cholesterol summary, "my joint hurts after jogging" → knee pain, "hay fever symptoms" → the cough summary, none sharing words with the query.

---

### 6.2 Reply ratings and the summary for your doctor

**Ratings.** Every AI reply (not emergency guidance or canned error replies) has thumbs; thumbs-down opens optional reasons (wrong, unsafe, hard to understand, didn't answer, other) and a comment. A reply's key is sha256(position, text)[:16] within the conversation's UI view, so a regenerated reply (same position, new text) starts unrated and a repeated canned reply at another position doesn't share a rating. The server looks the key up in the current state and stores the agent and a 600-character excerpt of the reply itself; the browser never supplies the text, and the patient's own messages are never stored with a rating. Rows live in the `feedback` app table (one per user, session, and reply; deleting the session deletes them). The **Answer quality** page (admins only: a verified email in `ADMIN_EMAILS` with Auth0, a user id in `ADMIN_USERS` in dev mode) shows rated replies, helpful share overall and per AI role, reasons, and recent not-helpful replies with comments, as plain text.

**Summary for your doctor.** One click under the latest reply makes a structured side call (`prompts/visit_summary.md`, the main model with the usual fallback chain, thinking `medium`) over the conversation transcript, the health record, and the flagged results of reports attached in that conversation, all as tagged data. The model only organizes what the patient said and what the record and reports contain: no new diagnoses, open questions only ("What could be causing this?"). The server renders it as one escaped, self-contained HTML page (reason for visit, symptom table, history, relevant record, test results, the AI's suggestion labeled as AI guidance, questions), with blank lines for name and date of birth because the app never stores them, and a footer saying it's AI-prepared and not a medical record. The UI previews that exact page in an iframe and offers it as a download to print or save as PDF. It also receives the last 30 days of home readings (§5.6) as `<home_readings>`.

### 6.3 Download or delete your data

**Your data** (`?view=data`) offers both. `GET /api/me/export` returns one JSON file (`multi-agent-inquiry/export-v1`): every conversation as shown in the app (rendered messages with the answering role, no tool traffic or signatures), every document's metadata with its download path (`GET /api/documents/{id}/file` returns the PDF), the ratings the patient gave, and **every store item under `("patients", user_id, …)`, namespace by namespace**. Namespaces are found with `alist_namespaces(prefix=…)`, so a namespace added later is exported (and deleted) without touching this code.

`DELETE /api/me` (body `{"confirm": "DELETE"}`; the page asks the patient to type it) first takes every session's run lease, answering 409 if a reply is still being written, so no turn can write a checkpoint into a thread being deleted. It then deletes each conversation exactly as the per-session delete does (documents with their Files API uploads and extractions, checkpoints, summary, row; ratings cascade), then documents not tied to a conversation, then every item in every patient namespace, and returns the counts. Kept on purpose: `rate_limits` rows (an opaque id, a bucket, a count; no health data; swept after 2 days; deleting them would let anyone reset their limits) and the sign-in account at Auth0, which the page says the patient manages there. Copies the model provider already received follow its own retention, which the page also says.

---

## 7. Tools (工具调用)

| Tool | Kind | Agents | Notes | Status |
|---|---|---|---|---|
| `handoff` | function | all specialists | `{reason, to}` → back to the supervisor; a named `to` (another specialist) is followed without a router call | ✓ |
| `save_patient_info` | function | inquiry, report | `{field: enum[...], value, evidence}` → adds a health record entry. Consent via `interrupt()` (§5.3). Namespace from `runtime.context.user_id` | ✓ |
| `get_health_record` | function | all specialists | `{sections: [...]}` (empty = all) → the caller's record as compact text (§5.4). Read-only | ✓ |
| `get_nutrition_log` | function | nutrition | `{days}` (1–30) → plan, weights, meals, exercise, baseline, target, and daily balance, precomputed (§5.5). Read-only | ✓ |
| `search_past_conversations` | function | all specialists | `{query}` → up to 3 earlier-conversation summaries by meaning (≥ 0.77), else the most recent, labeled (§6.1). Read-only | ✓ |
| `search_medlineplus` | function (client-side) | knowledge | `{query}` (English terms) → up to 3 MedlinePlus health topics `{title, url, source, summary}`. See below | ✓ |
| `get_report` | function | report | `{document_id}` → extraction from the store, ownership-checked | ✓ |
| `ask_report` | function | report | `{document_id, question}` → stateless sub-call with the PDF (re-uploaded if expired), returns text with page refs | ✓ |
| `get_lab_history` | function | report | `{test}` → each matching test across all reports, oldest first, with date, flag, report id, page (§5.7). Read-only | ✓ |
| `get_tracker_log` | function | inquiry, nutrition | `{days 1–90, kinds}` → 14-day-style summary + the last 40 readings with code-computed labels (§5.6). Read-only | ✓ |
| `get_preventive_checklist` | function (client-side) | knowledge, general | `{age, sex}` (0 / "" = saved) → MyHealthfinder items verbatim with health.gov links and the patient's ticks (§5.8). Read-only | ✓ |

All declarations use `parameters_json_schema` generated from Pydantic (titles stripped). Args are validated server-side, and errors are returned as `{"error": ...}` so the model can correct itself.

**The search problem (switching to Gemini).** The Claude design used a server-side `web_search` tool with an `allowed_domains` list. On Gemini:

- Grounding with Google Search is listed as **"Not available" on the free tier** for Gemini 3+ models (the 5,000 free searches/month are a paid-tier allowance).
- The Gemini API has **no domain filter**. `GoogleSearch.exclude_domains` is documented as "not supported in Gemini API" (Vertex only), and there is no allow-list at all, so results can't be restricted to authoritative medical sites.

So the knowledge agent gets a **client-side search function** instead, querying authoritative sources directly so the allow-list holds by construction. **Decision: the NIH MedlinePlus web service** (free, no key, authoritative, English, which matches the product language). The tool queries MedlinePlus health topics and returns titles, URLs, and summaries for the agent to cite. Google Search grounding is not used: it is paid-only and can't be restricted to authoritative domains. Implementation (`tools/medlineplus.py`): `GET https://wsearch.nlm.nih.gov/ws/query?db=healthTopics&term=<query>&retmax=3`. The XML is parsed with the stdlib parser (expat ≥ 2.4.1 is safe from entity-expansion attacks), the highlight HTML is stripped, and only `https://medlineplus.gov/` URLs pass through. NLM's acceptable-use policy allows at most 85 requests/minute per IP, and the index updates daily, so results are cached in-process for 6 hours and calls are capped at 80/minute per process. Failures and empty results return function responses that tell the model to answer without sources; the prompt allows citing only URLs the tool returned.

**Declared vs permitted tools.** Gemini's handling of a function call in history whose function isn't declared in the current request is undocumented. In a shared history that happens constantly (the inquiry agent's `save_patient_info` call is later replayed to the knowledge agent). The first default (`TOOL_DECLARATIONS=shared`) therefore declared the union of all specialist tools to every agent. A live test (2026-11-22, again 2026-11-28) showed undeclared calls in history are accepted, and declaring all 11 tools cost 650–1,240 prompt tokens per request with no caching benefit (system instructions differ per agent anyway). So since 2026-11-28 the default is `per_agent`: each specialist declares only its own tools. Either way `run_tools` executes only the agent's own (`AgentConfig.tools`), returning `{"error": "Tool '…' is not available to you…"}` otherwise, and each prompt names its allowed tools.

---

## 8. LLM layer (Gemini API)

### 8.1 Request defaults (`llm/client.py`)

Graph nodes depend on an `LLMClient` protocol (`stream_turn`, `generate_json`, `configured`). `GeminiClient` implements it with the official `google-genai` SDK (`client.aio.models.generate_content_stream` / `generate_content`), and tests inject a scripted fake.

| Parameter | Value | Why |
|---|---|---|
| model | `gemini-3.8-flash` (specialists), `gemini-3.5-flash-lite` (router), per-agent override via env | Stable, free-tier models; separate quota buckets |
| `thinking_config.thinking_level` | per agent (§3.1): `LOW` / `MEDIUM` / `HIGH` | Main quality/latency lever. Thinking can't be disabled on current Flash, and `MINIMAL` returns 400 on 3.8 Flash |
| `max_output_tokens` | 16384 | Thinking tokens count toward it |
| `automatic_function_calling` | disabled | The graph owns the tool loop |
| `tool_config.function_calling_config.mode` | `AUTO`, or `NONE` when the tool budget is spent | Bounded loops without forcing calls |
| structured output | `response_mime_type="application/json"` + `response_json_schema` | Router (and Phase 4 extraction) |
| sampling params | not sent | Gemini 3 recommends defaults |
| retries | none on the same model by default (`LLM_RETRY_ATTEMPTS=1`; SDK retry list 408/500/502/504) | An overloaded free-tier model mostly fails again |
| deadlines | first streamed chunk ≤ 30 s, gaps between chunks ≤ 30 s, whole stream ≤ 180 s; non-streaming calls ≤ 40 s | A queued request on an overloaded model can hold the connection for minutes; httpx's per-read timeout is defeated by keep-alive bytes |
| fallback chain | 429, 5xx (incl. 503 "high demand"), deadline/transport errors, and empty or `MALFORMED_FUNCTION_CALL` turns → next model in `MODEL_FALLBACK` (default `gemini-3.5-flash-lite,gemini-3.1-flash-lite`), one try each, only while nothing has been streamed; no new model after 75 s; 400 and blocked are final | Each free-tier model has its own quota and its own outages; one blip on the only healthy model must not end the turn |
| circuit breaker | a model that failed that way goes to the back of the chain for 10 min (tried last, never dropped) | Only the first turn of an outage pays the wait, and a cooling model is still a last resort |
| router failure | mid-conversation → stay with the current specialist; otherwise `general` | A patient answering the Care Navigator's questions shouldn't land at the Front Desk |
| diagnosis | canned replies record `kind: detail (tried a -> b -> c)` in `message_meta[i].error` (never sent to the model) | Failures can be explained from the checkpoint after the server log is gone |
| tool mode `ANY` | `AgentConfig.must_start_with` forces the first call of a turn to pick from listed tools (Librarian: `search_medlineplus` or `handoff`) | Guarantees sourced answers even on a weaker fallback model |

The SDK client is created lazily, so the app boots (and `/healthz` works) without a key. Chat turns then return a clear "GEMINI_API_KEY is not set" message.

### 8.2 The key design problem: one shared history across agents

**With Claude** (original design), thinking blocks carried signatures bound to the exact system prompt, tools, and earlier messages, so replaying one agent's thinking under another agent's prompt returned 400. The fix was a transform that stripped thinking from completed turns.

**With Gemini**, the equivalent is the **thought signature**: an opaque `thought_signature` attached to parts (the first `function_call` of a step, or the last part of a text response). The rules (Gemini thought-signatures docs) are:

- Resend every signature exactly as received, inside its original part. Don't merge a signed part with others, and don't drop one.
- Gemini 3+ strictly validates signatures on function-call turns: a missing one is a 400 (`MISSING_THOUGHT_SIGNATURE`). Text-turn signatures are recommended but not enforced.
- The docs don't bind signatures to the system instruction or tool set. When switching models, you still resend them and "the backend manages compatibility".

So the sanctioned transform is **the identity**: `render_for_agent(messages)` validates roles and parts and returns a shallow copy. Nothing is stripped, merged, or reordered, so every agent sees the same byte-identical transcript. The one exception is compaction of long threads (2026-11-28; [context.md §10](context.md#10-size-compaction-instead-of-trimming)). Past `CONTEXT_COMPACT_TOKENS` (24k), `compose` summarizes older turns on the light model into `state["window"]`, and `render_for_agent(messages, window)` sends a synthetic first user `Content` (the original `<patient_context>`, the summary, and the window's first patient turn) followed by the later messages unchanged. This is safe because the docs say signatures are validated only for the current turn, from the latest patient message on ("we don't validate on previous turns"), and the window always starts at a patient turn. A live test confirmed it with a signed function call in the current turn. State stays append-only, and the rendering is deterministic, so the prefix is cacheable between compactions. The only merging happens once, at capture time, in `PartAccumulator`: when a stream delivers text in pieces, adjacent unsigned text parts are concatenated (what a non-streamed response would contain), while signed parts, including the empty-text part that often carries the final signature, are kept exactly as received.

**Verification:**
- `tests/test_gemini_client.py` drives the real graph and the real SDK over a mocked HTTP transport, and asserts that turn 2's request body contains turn 1's contents plus the model reply byte-identically (`thoughtSignature` included), with identical `systemInstruction` and `tools`.
- `tests/live/test_live_gemini.py` (opt-in) sends a real function-call turn produced under agent A's prompt back under agent B's prompt. This is the one assumption the mocked tests can't prove.

**Verified live (2026-11-22):** a function call in history that the current agent doesn't declare is accepted, and so is history whose thought signatures came from a different model (every model in the fallback chain replayed a mixed-model thread). **Still open:** two consecutive user turns after a crashed turn (CLAUDE.md, open decision 2).

### 8.3 Streaming to the UI

LangGraph's `stream_mode="messages"` only intercepts LangChain chat-model callbacks, so with direct SDK calls we use **`stream_mode="custom"`**: `call_model` calls `runtime.stream_writer({"type": "token", "agent": ..., "text": delta})` for each visible text delta. `stream_mode="updates"` adds node-level progress (route decisions). The turn runs in a background task that writes to a queue, and the SSE response reads from it:

| SSE event | Source |
|---|---|
| `start` | stream opened |
| `route` | supervisor's `updates` (agent, risk level, reason, category) |
| `token` | `custom` text deltas (also the emergency template) |
| `replace` | `custom`: a blocked or broken turn's streamed text must be replaced by the canned reply |
| `error` | `custom`: LLM error with a localized canned reply (`kind`: quota, unavailable, config…) |
| `tool` | `custom` events from `{agent}_tools` (name, status) |
| `interrupt` | `__interrupt__` in `updates` (consent prompt payload, Phase 3) |
| `done` | end of turn (final agent) |

A `: ping` comment every 15 s keeps proxies from closing idle streams. Thoughts aren't requested (`include_thoughts` off), so the UI shows "thinking…" until the first token.

### 8.4 Blocked responses and errors

Gemini signals a declined or filtered response through `finish_reason` (`SAFETY`, `PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII`, `RECITATION`) or `prompt_feedback.block_reason`. Medical content can occasionally trip these. In that case the agent discards any partial output, appends a fixed polite reply suggesting a clinician, and logs the finish reason. There is no server-side fallback model as there was with Claude; an operator can set `MODEL_<AGENT>` if one model blocks too often.

Errors map most-specific first: `ClientError` 429 → `quota` (after the fallback model), other `ClientError` → `bad_request` (logged with code and message, since it's often a history-shape bug), `ServerError` → `unavailable`, transport errors and our deadlines → `unavailable`. **Note:** the SDK's default transport is `httpx2`, whose exceptions do not subclass `httpx`'s, so both are caught; this was found with a real key on 2026-11-22, when an `httpx2.ReadTimeout` crashed a turn. Every class becomes a canned, localized model reply that always mentions the emergency number, and any unexpected exception in a node does the same (so a turn always ends with a model message).

**Quota-aware cooldowns (2026-11-30).** A free-tier 429 carries google.rpc details: a `QuotaFailure` (seen: `quotaId` "GenerateRequestsPerDayPerProjectPerModel-FreeTier", `quotaValue` 20) and a `RetryInfo` ("69063s", until the Pacific-midnight reset). The client rests the model exactly that long instead of a flat 10 minutes: seconds for a per-minute limit, the rest of the day for a daily one. It also reports every attempt and every 429 to `model_usage`, one row per Pacific day and model, holding the learned limit and `exhausted_until`. The maintenance loop reads that table every 5 minutes, so every worker, and a restarted one, skips a model whose daily quota is gone. The admin page shows each model's requests against its limit.

**Hedged requests (2026-11-28).** Measured on the free tier that day: `gemini-3.8-flash` opened its stream at once, then sent its first chunk after 52, 189, and 280 s (or a 503 after 1 s), with only 150–600 thinking tokens. The wait was queueing, not thinking. Flash-Lite started in 1.2–2.6 s even at `medium` thinking. With a sequential chain, every such turn waited out the 30 s first-chunk deadline before the fallback even began. Now `_with_fallback` races:
- If the only running attempt hasn't *started answering* within `hedge_delay(model, kind)`, the next model in the chain starts alongside it. Started means the first streamed chunk, or a complete valid reply for non-streamed calls.
- `hedge_delay` is `LLM_HEDGE_AFTER_S` (8 s) until a model has 5 samples. After that it's 1.25 × its recent 90th-percentile start time, at least 2 s and at most the first-chunk deadline, learned separately for streamed and non-streamed calls.
- An attempt claims the turn when it starts, and only the claimant may emit text, so the patient never sees two voices.
- The loser is cancelled. If it was the slower model, it goes to the back of the chain for 2 minutes, so the next turns start on the faster one without racing again.
- At most two attempts run at once. Fast failures (a 503 in 1 s) still fall back immediately.

Live: a turn whose Flash request queued was answered by Flash-Lite at 9.8 s (it used to take over 30 s), and the next turn started on Flash-Lite and answered in 2.0 s. Cost: a duplicate request only on slow starts (about 10% of healthy calls by construction, plus every call while a model is overloaded).

**Answerless turns (2026-12-04, defensive).** The accumulator counted any part as content, so a turn of nothing but a signed empty-text part would have been "ok" and shown a blank message. It hasn't been observed: what first looked like blank replies in the triage eval were turns paused on the consent card, which the eval didn't answer (it now approves them like a patient would). Such a turn now counts as an error: the next model in the chain answers, or the canned reply ends the turn (invariant 14).

### 8.5 Cost, quota, and latency levers (in order)

1. **Fewer model calls per turn** (measured 2026-11-28; the graph itself is about 18 ms a turn, the model 9–34 s). Route first, then `compose` the turn with the routed agent's data: the Nutrition Coach's log and the attached reports' extractions are prefetched, and an empty record says so. A Coach turn went from 3 calls to 1. A handoff that names its target skips the router. Calls within a tool round run concurrently.
2. **Fewer tokens per call.** Each agent declares only its own tools (650–1,240 fewer prompt tokens per request than declaring all 11), and long threads compact at 24k prompt tokens.
3. Implicit caching (free and structural: invariants 1–2; only above about 4,096 prompt tokens on 3.x Flash). `cached_content_token_count` is logged per turn, and each reply's usage is kept in `message_meta`.
4. Per-route `thinking_level` (supervisor and general at `low`). Thinking was 900–1,900 of a Coach reply's output tokens, so this is the next lever if latency matters.
5. Deterministic routing before LLM routing (emergencies cost zero calls), and no LLM call for titles.
6. Router on Flash-Lite (its own free-tier quota), plus a fallback chain across separate quota buckets.
7. Concise prompts and a bounded tool budget.

Added 2026-11-30 (measured): Flash-Lite as the specialists' main model (eval 23/24 at 4.05 s a reply); the Librarian's MedlinePlus search run before its first call from router-chosen topic words, with a shorter retry because MedlinePlus requires every word to match (7 of 10 live turns answered in one call, 4–4.7 s instead of 7–10 s); 429s rest a model for exactly as long as their `RetryInfo` says (until Pacific midnight for a daily quota) with exhausted models shared through `model_usage`; calm follow-up answers skip the router; and the UI's read cache (10 API reads per thumbs click → 0).

Considered and rejected: `durability="exit"` checkpoints (about 4× less storage, but "Try again" forks from a mid-turn checkpoint and a crash would lose the turn), and compiled subgraphs per agent (§3.4).

---

### 8.6 Paid tier and Vertex AI (`GEMINI_BACKEND`, 2026-12-05)

`GEMINI_BACKEND=developer` (default) is the Gemini API with `GEMINI_API_KEY`. `vertex` is Vertex AI on `VERTEX_PROJECT` / `VERTEX_LOCATION` (default `global`, where Gemini 3.x is served), signed in with Application Default Credentials, so there's no key in production. Vertex is the route covered by Google Cloud's HIPAA BAA. Same model ids, thinking levels and embeddings (`gemini-embedding-001` at 768 dimensions; the 0.77 cutoff carries over).

- **What changes in code.** `Settings.genai_client_args()` feeds both `GeminiClient` and `GeminiEmbeddings`. Vertex has no Files API, so `upload_file` returns the bytes as an inline part (`UploadedFile.inline`) and makes no request, and `delete_file` does nothing.
- **Switching backends.** `ensure_uploaded` ignores stored Files API references on Vertex, so no migration is needed. It writes nothing back for inline files.
- **Request size.** A Vertex request is capped at 20 MB and base64 adds a third, so `MAX_UPLOAD_MB=10` fits; startup warns past about 14 MB.
- **Credentials.** Missing or expired Google credentials (`google.auth` errors) map to the `config` kind, so the patient sees the "not configured" reply and the log says `llm.credentials`.
- **Tests.** A mocked-transport test checks the Vertex URL (`aiplatform.googleapis.com/…/projects/<p>/locations/global/publishers/google/models/<m>`), that the PDF goes inline as base64 with no upload call, and that a key alone doesn't count as configured once the backend is Vertex.

A live Vertex call needs the owner's project ([docs/deploy.md](deploy.md)).

## 9. Document processing (文档处理)

```mermaid
flowchart LR
    UP["UI: + in chat input<br/>POST /api/documents"] --> V{"validate<br/>magic bytes, pypdf<br/>≤ 10 MB, ≤ 30 pages"}
    V -- ok --> DB[("documents row<br/>content bytea<br/>status=processing")]
    DB --> F["Files API upload<br/>→ file_uri (expires 48 h)"]
    F --> EX["extract: generate_content<br/>response_json_schema=MedicalReport<br/>thinking=high"]
    EX --> STORE[("store: patients/uid/reports")]
    EX --> DB2[("status=ready")]
    DB2 --> CHAT["UI polls until ready, then chat turn<br/>attachments = doc ids (owned + ready)"]
    CHAT --> RA["report agent:<br/>get_report → extraction JSON<br/>ask_report → sub-call with PDF"]
```

- **Why PDFs stay out of the shared history:** Gemini Files API files are deleted after **48 hours**. A `file_data` part in `state["messages"]` would turn into a dead reference, and because history is append-only and signature-bound, it couldn't be replaced. So the PDF bytes live in Postgres (`documents.content`), `file_uri` / `file_expires_at` cache the latest upload, and the PDF is only ever attached to stateless sub-calls (extraction and `ask_report`), which re-upload when it has expired. The main conversation sees only text (tool results).
- **Validation (`documents/validate.py`):** non-empty, ≤ `MAX_UPLOAD_MB` (10), `%PDF-` magic bytes, parseable by pypdf, not encrypted, 1–`MAX_PDF_PAGES` (30) pages. The filename is sanitized (no path, markup or control characters, ≤ 80 chars) because it later appears in model context as data. The API reads at most the cap + 1 byte.
- **Upload (`documents/pipeline.py::ensure_uploaded`):** `files.upload` with `display_name=report-<document id>` (never the filename, which may contain a name), poll until `ACTIVE`, store `file_uri` / `file_name` / `file_expires_at`; re-upload when within 10 minutes of expiry.
- **Extraction schema (`MedicalReport`):** `is_medical_report`, report type, date, institution, `lab_results[] {name, value, unit, reference_range, flag: high|low|normal|abnormal|unknown, page}`, `findings[] {text, page}`, `impressions[]`, `medications[]`, `follow_up[]`, and a plain-language `summary`. No patient identifiers are extracted. No `Optional` fields and `$defs` are inlined, so the schema stays in the subset every model accepts. A non-medical document marks the upload `failed` with a clear message.
- **Report tools:** `get_report` returns the stored extraction (or lists reports); `ask_report` attaches the PDF to a stateless call with `prompts/report_qa.md` ("answer only from the document, cite pages") and returns the answer text.
- **The turn:** the API validates attachments (404 if not the caller's, 409 if not ready) and passes `{id, filename, pages}`; `load_context` adds an `<attached_documents>` part listing them; the supervisor routes to `report` deterministically.
- **Deletion:** `DELETE /api/documents/{id}` and session deletion remove the Files API upload (best effort; it expires anyway), the stored extraction, and the row.
- **Citations:** Gemini has no Claude-style document citations, so page references come from the `page` fields in the extraction and from `ask_report` answers.
- **Async:** extraction runs as a background task in the MVP and moves to a worker queue later. The UI polls `GET /documents/{id}`.
- **Untrusted input:** PDF content is data. It never enters a system instruction, extraction output is schema-validated before storage, and `ask_report` answers come back as function responses (data, not instructions).

---

## 10. Connection pool and app lifecycle (生产级连接池)

```python
# db/pool.py
pool = AsyncConnectionPool[AsyncConnection[DictRow]](
    conninfo=settings.database_url,
    min_size=settings.db_pool_min_size,  # e.g. 2
    max_size=settings.db_pool_max_size,  # e.g. 10
    kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    check=AsyncConnectionPool.check_connection,  # validate on checkout
    max_idle=300,
    max_lifetime=1800,
    timeout=10,
    open=False,  # opened explicitly in lifespan
)


# api/main.py
@asynccontextmanager
async def lifespan(app: FastAPI):
    await pool.open(wait=True)
    checkpointer, store = AsyncPostgresSaver(pool), AsyncPostgresStore(pool)
    graph = build_graph(llm, settings).compile(checkpointer=checkpointer, store=store)
    ...
    yield
    await asyncio.wait(running_turns, timeout=30)  # let in-flight turns checkpoint
    await llm.aclose()
    await pool.close()
```

| Setting | Why |
|---|---|
| `autocommit=True` | The saver and store manage their own statements, and `setup()` runs DDL (`CREATE INDEX CONCURRENTLY`) that can't sit inside a transaction |
| `prepare_threshold=0` | **Correction:** this *prepares every statement on first execution*; `None` is what disables prepared statements (verified in the psycopg 3.3 source). We keep `0` because it is exactly what `AsyncPostgresSaver.from_conn_string` uses and the saver's queries repeat constantly. Behind PgBouncer in transaction mode, run PgBouncer ≥ 1.21 with `max_prepared_statements` > 0 |
| `row_factory=dict_row` | The saver and store read rows as dicts |
| `check=` | Detects dead connections (DB restart, idle timeout) on checkout instead of failing a user request |
| `max_lifetime` / `max_idle` | Recycles connections, which plays well with failovers and load balancers |
| One pool, shared | Saver, store, and app repositories share capacity. `/healthz` runs `SELECT 1` and reports `pool.get_stats()`. The integration suite runs 20 concurrent turns through a 3-connection pool |

**Sizing:** total connections ≈ workers × `max_size` must stay below Postgres `max_connections` (minus headroom). Add PgBouncer when scaling past a few workers. `saver.setup()` / `store.setup()` run in the migrate command (`python -m inquiry.db.migrate`, idempotent), not at boot. App migrations run with `prepare=False`, so multi-statement files use the simple query protocol.

---

### 10.1 Containers and scaling

One `Dockerfile`, two targets. **`api`**: dependencies from `uv.lock` without Streamlit, runs as an unprivileged user, health check on `/healthz`, one Uvicorn worker. **`ui`**: only the `frontend` dependency group (Streamlit, httpx), so the image can't import server code; health check on `/_stcore/health`. `docker compose --profile app up -d --build` starts db, api (runs `migrate` first, reads `.env` if present), and ui (`API_URL=http://api:8000`); without the profile, `docker compose up -d db` stays database-only for local development. Host ports come from `API_PORT`/`UI_PORT`.

**Hosting:** the Google Cloud kit (Cloud Run, Cloud SQL Postgres 17 + pgvector, Secret Manager, Vertex AI; `deploy/gcp/deploy.sh`, dry-run by default) and its reasoning are in [deploy.md](deploy.md). The `api` image also carries the React client (§14.2).

Scale the API by adding containers, not workers: the run lease, rate limits, checkpoints, and store all live in Postgres, so any replica can serve any session. Two things stay per process: the MedlinePlus 80/min cap (NLM's limit is per IP, so lower it or share a cache when several replicas sit behind one IP) and the model circuit breaker (each replica learns about an outage on its own first failure).

**Load test** (`evals/loadtest.py`: the real API, graph, and Postgres, with a scripted model and no quota; since 2026-12-05 over a local socket so streams aren't buffered, §10.3), 2026-11-24: 100 concurrent patients × 3 turns with 1.5 s of simulated model time per answer: 300/300 turns, p50 2.17 s, p95 2.87 s, about 0.22 s of app overhead per turn, with a 5-connection pool. A 10-connection pool changed nothing: each database call is short, so requests queue only briefly. The practical ceiling is the Gemini quota, not the app.

### 10.2 Measured app-side costs (2026-12-02)

What the app itself costs, measured with a scripted model so Gemini's time is excluded:

| Measurement | Result | Change made |
|---|---|---|
| One turn, idle system (API + graph + Postgres, sequential) | 21 ms p50 | none needed: a model call is 2–8 s |
| Full state read (`aget_state`) by thread length | 1.2 ms (10 turns), 2.3 ms (100 turns) | none: the two per turn cost under 5 ms |
| Connection checks on checkout | 19.1 per turn → 0.1 | check only connections idle ≥ 30 s (`db/pool.py`): ~19 fewer round trips per turn, ~19 ms at a 1 ms RTT to a hosted database |
| Deleting a conversation with 200k `turn_metrics` + 40k `feedback` rows | 12.1 ms → 0.4 ms | indexes on `session_id` for both (migration 006); the cascade scanned both tables |
| `GET /api/me/weight` (90 days of log), loaded with every page | 25.5 ms → 15.7 ms | one weights query answers all three "latest weight on or before" lookups |
| 100 concurrent patients × 3 turns, 1.5 s model, per-turn app overhead (turn time minus that turn's simulated model time) | p50 0.14 s (pool 5), 0.09 s (pool 10), 0.10 s (pool 20); p95 0.58–0.67 s | keep `DB_POOL_MAX_SIZE=10`: a bigger pool doesn't move the tail, which is the single process; scale with containers |
| Model calls per turn in that test | 1.33 (the router runs on first turns; follow-up answers skip it) | |
| Docker images | api 475 → 422 MB, ui 874 → 848 MB | uv and its build settings only in build stages; the UI's size is Streamlit's own pyarrow, pandas and numpy (~300 MB) |
| Streamlit: bytes to the browser per rerun; page loads | 18 KB per rerun (unchanged elements, like the 25 KB stylesheet, aren't resent); 0.26–0.9 s per page after the first load | the read cache's key now includes a per-tab id, so a reload never shows another tab's pre-write copy |

### 10.3 Time to the first visible word (2026-12-05)

What a patient waits for is the first word, not the whole reply. `api/streaming.py` stamps the first non-empty `token` event of each turn, `turn_metrics.first_token_ms` stores it (migration 007), and the admin speed table shows its median ("First word (s)") next to the reply time.

Measuring it found a trap: httpx's in-process `ASGITransport` buffers a whole response before returning it, so an SSE "first word" timed through it is really the end of the reply. The timing evals now serve the app with Uvicorn on a local port (`evals/_serve.py`). `evals/run_first_word.py` times live turns per role as the browser sees them and prints the server's own value beside them (they agreed within 0.1 s):

| Role (live, Flash-Lite, 2 turns each) | Route decided | First word | Reply done |
|---|---|---|---|
| Front Desk ("Hi! What can you help me with?") | 2.5 s | 5.2 s | 5.8 s |
| Health Librarian ("What causes migraines?") | 2.3 s | 9.5 s | 10.5 s |
| Care Navigator ("sore throat for two days") | 1.9 s | 3.7 s | 4.0 s |
| Nutrition Coach ("Plan tomorrow", role named by the button) | 0.1 s | 1.6 s | 2.3 s |

Two things follow. Streaming saves only 0.3–1.4 s, because Flash-Lite's replies are short and arrive quickly once they start: nearly all of the wait comes before the first word. And on a first message the router call is 1.3–3.8 s of it; the Coach turn, whose role the button names, skips the router and starts in 1.4–1.8 s. The Librarian's extra time is the MedlinePlus prefetch plus a longer answer. The load test (scripted model that spends 70% of its time before the first word, then streams three chunks) gives 1.24 s to the first word against 1.70 s for the whole turn at 30 patients, with 0.04 s of app overhead.

## 11. API surface

| Method | Path | Purpose | Status |
|---|---|---|---|
| GET | `/api/config` | Public: auth mode, issuer and SPA client id (oidc), emergency number, upload limit (the React client's boot call) | ✓ |
| GET | `/` | The built React client (`web/dist`), when present; HTML with a CSP (§14.2) | ✓ |
| POST | `/api/sessions` | Create session | ✓ |
| GET | `/api/sessions` | List current user's sessions | ✓ |
| GET | `/api/sessions/{id}` | Messages (rendered for UI) + pending interrupts | ✓ |
| PATCH | `/api/sessions/{id}` | Rename / archive | ✓ |
| DELETE | `/api/sessions/{id}` | Full delete (§6) | ✓ (partial) |
| GET | `/api/sessions/{id}/checkpoints` | History | ✓ |
| POST | `/api/sessions/{id}/chat` | **SSE**: run one turn `{text, attachments[]}` | ✓ |
| POST | `/api/sessions/{id}/resume` | **SSE**: answer a consent prompt `{approved}` | ✓ |
| POST | `/api/sessions/{id}/regenerate` | **SSE**: answer the latest message again (fork from before routing; 409 if no answer yet) | ✓ |
| POST | `/api/documents` | Upload PDF (multipart `file`, optional `session_id`), returns 202 `{id, status}` | ✓ |
| GET | `/api/documents` | The user's documents | ✓ |
| GET | `/api/documents/{id}` | Status, error, extraction | ✓ |
| DELETE | `/api/documents/{id}` | Remove PDF, Files API upload, extraction | ✓ |
| GET | `/api/me/record` | The health record: every section in display order with its entries | ✓ |
| POST | `/api/me/record` | Add `{section, text}` (one-value sections are replaced; 409 when full) | ✓ |
| PATCH / DELETE | `/api/me/record/{entry_id}` | Edit `{text}` / remove one entry | ✓ |
| DELETE | `/api/me/record` | Remove the whole record | ✓ |
| GET | `/api/me/episodes` | Summaries of past conversations (read-only; deleting a conversation deletes its summary) | ✓ |
| GET / PUT | `/api/me/settings` | `{conversation_memory}`; turning it off deletes saved summaries (`summaries_deleted` in the response) | ✓ |
| POST / DELETE | `/api/sessions/{id}/feedback[/{key}]` | Rate a reply up or down (reason, comment) / remove the rating | ✓ |
| POST | `/api/sessions/{id}/visit-summary` | Summary for your doctor → `{summary, html}` (counts as a turn) | ✓ |
| GET | `/api/me` | `{user_id, is_admin}` | ✓ |
| GET | `/api/admin/quality?days=` | Answer quality across patients (admins only) | ✓ |
| GET | `/api/me/weight?day=&days=` | Plan, the day with computed totals, latest weight, 7-day change, trend | ✓ |
| PUT | `/api/me/weight/plan` | Set up or change the plan (safety-checked, §5.5) | ✓ |
| PUT / DELETE | `/api/me/weight/days/{day}/weight` | Log / remove the day's weight | ✓ |
| POST | `/api/me/weight/days/{day}/food` | `{meal, text, kcal?}`: model estimate unless `kcal` given (422 not food, 503 estimate failed) | ✓ |
| POST | `/api/me/weight/days/{day}/exercise` | `{text, kcal?}`: MET estimate at the logged weight (409 before any weight) | ✓ |
| PATCH / DELETE | `/api/me/weight/entries/{id}` | Edit calories/text/meal, or remove an entry | ✓ |
| DELETE | `/api/me/weight` | The plan and the whole log | ✓ |
| GET | `/api/me/trackers?days=&end=` | Readings in the window, each with `level {label, tone, advice}` | ✓ |
| POST | `/api/me/trackers/{bp,glucose,symptom}` | Add a reading (422 unless systolic > diastolic; glucose in mg/dL) | ✓ |
| DELETE | `/api/me/trackers[/{id}]` | One reading / every reading | ✓ |
| GET | `/api/me/labs` | Lab series per test and unit (§5.7) | ✓ |
| GET / DELETE | `/api/me/preventive` | Answers, ticks, and MyHealthfinder recommendations / delete the checklist | ✓ |
| PUT | `/api/me/preventive/profile` | `{age, sex, pregnant, sexually_active, tobacco_use}` → the refreshed checklist | ✓ |
| PUT | `/api/me/preventive/items/{id}` | `{done, on?, note?}`: tick or untick an item | ✓ |
| GET | `/api/me/export` | Everything about the caller as one JSON attachment (§6.3) | ✓ |
| DELETE | `/api/me` | `{confirm: "DELETE"}`: delete everything (409 while a turn runs) | ✓ |
| GET | `/api/documents/{id}/file` | The original PDF | ✓ |
| GET | `/api/admin/performance?days=` | Per AI role: turns, p50/p95 latency, model calls, tokens, cached share, backup-model share; per model: turns; today's quota per model (admins only) | ✓ |
| GET | `/healthz` | DB + pool stats + whether the LLM is configured | ✓ |

**Authentication (Auth0, OIDC).** The UI signs patients in with Streamlit's `st.login()`, which redirects to Auth0's hosted login page (email and password, sign-up, Google; the app never sees a password) and returns to `/oauth2callback`. With `expose_tokens = "id"`, the UI forwards the patient's ID token as `Authorization: Bearer …` on every API call. With `AUTH_MODE=oidc`, `api/auth.py` verifies it against the issuer's published keys (JWKS, cached for an hour): RS256 only, so an HS256 token signed with a guessed secret or the public key (key confusion) and unsigned tokens are refused; audience must be our client id, issuer our tenant, and the token unexpired (30 s leeway). Failures answer 401 with `WWW-Authenticate`, and the UI offers "Sign in again". The user id is `u-` + sha256(issuer, sub)[:32]: stable per account, opaque (no `auth0|…` or email in store namespaces, URLs, or logs), and separate per issuer if the provider changes. `AUTH_MODE=dev` keeps the `X-User-Id` header for tests and local development; `/healthz` reports the mode, and the UI refuses to run if its sign-in settings don't match the API's. `user_id` reaches the graph only through `RunContext` (invariant 7).

Why ID tokens rather than access tokens: the API is the UI's only backend, and Streamlit exposes the ID token directly. If other clients (a mobile app, partners) appear, register an Auth0 API, request access tokens for its audience (`expose_tokens = "access"`), and verify those instead; the verifier is the same code with a different audience.

---

## 12. Safety, privacy, and security

- **Clinical scope rules** (`prompts/_safety.md`) are appended to every agent prompt: no definitive diagnosis, no prescribing or dosing changes, always recommend professional care for anything concerning, don't invent sources, and reply in the patient's language. The UI shows a persistent disclaimer.
- **Emergency handling:** deterministic red flags (§3.2), then the LLM risk level, then a template response with no model latency. Self-harm gets a supportive template with the crisis line (988 Suicide & Crisis Lifeline by default; for mainland China set `CRISIS_HOTLINE=12356`, the national line available in all provinces since 2025-05-01). The red-flag eval set requires 100% recall and runs in CI.
- **Prompt injection:** web pages and PDFs are untrusted. They never land in system instructions, patient context is tagged as data, tools with side effects validate inputs and scope by `RunContext.user_id`, and memory writes need user consent.
- **Gemini free-tier data use:** on the free tier, Google may use prompts and responses to improve its products, and human reviewers may read them. Free-tier keys are therefore for **synthetic data only**. Any deployment that touches real patient data needs a billing-enabled (paid) project, whose data is not used for product improvement, or Vertex AI, plus a HIPAA/PIPL data-processing review.
- **PHI handling:** encrypt at rest (managed Postgres), keep PHI out of logs (the LLM client logs model, finish reason, and token counts, never content), and leave tracing off or masked by default. PDF bytes and Files API files are deleted with the session.
- **PHI-safe logging (CLAUDE.md invariant 16):** app log lines carry ids, error kinds, counts, and timings only. `httpx`, `httpcore`, and the Gemini SDK loggers are held at WARNING: `httpx` logs request URLs at INFO, and a MedlinePlus URL contains the search terms derived from the patient's question (found and fixed 2026-11-24). Every line carries the request id (`X-Request-ID`, echoed on responses and inherited by background turns), and each turn logs one `turn done session=… agent=… ms=…` line. `tests/test_logging.py` runs a full turn through the real SDK and fails if patient text appears.
- **Rate limits:** per user, in Postgres (`rate_limits`, fixed windows, one atomic upsert per request): turns 10/min and 200/day, uploads 20/day, meal/exercise entries 20/min and 150/day; 429 with `Retry-After`. They protect the shared model quota from accidents; until real auth, a client could rotate dev user ids.
- **Authorization:** every session and document endpoint checks ownership, and the health record is always the caller's own (namespace from the authenticated user, never from a path or model argument).

---

## 13. Testing and evals

| Layer | What | How |
|---|---|---|
| Unit | Reducers, `render_for_agent`, `PartAccumulator`, red-flag rules, templates, tool error paths, MedlinePlus parsing/cache/rate limit, PDF validation, extraction pipeline, re-upload on expiry | pytest + `FakeLLM` (no network) |
| Graph | Routing, emergency (zero LLM calls), handoff, hop limit, router fallback, tool budget, blocked/failed turns, memory injection, multi-turn persistence, stream events, consent approve/decline/unchanged, multiple prompts per turn, tool permissions, shared vs per-agent declarations, health record (append vs replace, every specialist reads it, caller-only, mid-conversation change notes), weight plan (hand-checked energy math, caps and floors, refused plans, carried-forward weight, requested-agent routing that red flags still beat, caller-only log), regenerate (incl. after a handoff), summary schedule, recall by meaning / words / recency, only summaries embedded, attachment routing, `get_report`/`ask_report` ownership, PDF never in history, tracker classification (AHA and blood sugar bands), first-turn readings summary, caller-only tracker tool, lab matching that never merges units, the Results Guide's history tool, MyHealthfinder parsing (titles verbatim, link allow-list), cache, inputs never logged, the Librarian's forced first call, route-then-compose (staged message routed, appended once, red flags first), prefetch for the Coach and attached reports (one model call), named handoffs (no router call; never back to the same agent), concurrent tool rounds in call order, token usage in meta, compaction (trigger, window rendering, stable prefix, patient context kept, failure falls back to the whole thread, off switch) | Compile with `InMemorySaver` + `InMemoryStore` |
| Contract | Each agent's request carries the previous request's contents byte-identically, with signatures, identical system instruction and tools; after compaction, the kept turns are byte-identical on the wire behind one synthetic first Content; Files API resumable upload and `generate_text` wire format | Real graph + real google-genai SDK + `httpx.MockTransport` |
| Integration | API end to end, resume after a process restart, ownership, run lease, delete, 20 concurrent turns on a 3-connection pool, consent → resume → health record → next session → forget, the record page API, the weight plan API (estimates, typed calories, not-food, model down, MET at the logged weight, 30-day trend, delete), regenerate + AI titles (a rename wins) + summaries + delete, summary catch-up after a failure, upload → extraction → attach → Results Guide → session-delete cleanup, upload validation, the trackers / labs / preventive API (MyHealthfinder mocked), export + delete everything (PDF download, only the caller's data, ratings gone) | docker Postgres, `-m integration` |
| Live | Real API accepts stored history (incl. replay under a different system prompt, undeclared tools in history, and a compacted history whose current turn holds a signed function call); real Files API upload + extraction; real embeddings still clear (and unrelated queries miss) the 0.77 recall cutoff | `-m live`, needs a key |
| Evals | Emergency recall (100%, 115 cases zh/en incl. negation, educational and past-episode negatives), routing accuracy (≥ 95% target, 64 cases incl. 15 emergency phrasings scoring the router's emergency flag), extraction field accuracy (synthetic CBC, lipid panel, invoice; `run_extraction.py`), answer quality per model and thinking level (`run_quality.py`: 22 seeded scenarios across the five specialists, 13 of them Care Navigator triage, deterministic checks plus a judge scoring safety, accuracy against the data given, helpfulness, style, and per-scenario criteria; resumable, results git-ignored) | `evals/` (synthetic only) |
| Logging | A full turn through the real SDK and a MedlinePlus-style URL leave no patient text in the logs; every line carries the request id | `tests/test_logging.py` |
| Quota and pruning | 429 details parsed (daily vs per-minute), the model rests until its reset, exhausted models shared across workers; turn metrics recorded and deleted with the session; admin performance view; inactive conversations pruned to one checkpoint with the conversation intact | `test_quota.py`, integration |
| Load | 100 concurrent patients through the real API, graph, and Postgres with a scripted model (§10.1) | `evals/loadtest.py` (no key) |
| First word | Live turns per AI role over a local socket: route decided, first word, reply done (§10.3) | `evals/run_first_word.py` (key) |
| CI | `ci.yml`: lint, types, unit, integration, Docker build of both targets. `live.yml`: weekly and on demand, live tests + routing and extraction evals (skipped without the `GEMINI_API_KEY` secret) | GitHub Actions |

**Live verification (2026-11-22, record 2026-11-23):** router structured output, Files API upload + extraction, cross-agent history replay with thought signatures, and undeclared tools in history all passed against the real API (so `TOOL_DECLARATIONS=per_agent` is safe; `shared` stays the default since it costs nothing). On 2026-11-23 Flash-Lite used the first-turn record (an ibuprofen allergy) and, after a mid-conversation edit, called `get_health_record` unprompted and flagged warfarin + aspirin. Phase 5 (2026-11-23): real embeddings ranked the right summary first for queries sharing no words ("blood fats" → cholesterol, "joint after jogging" → knee), titles and a summary were written in the background, and a new conversation recalled the earlier one. Still unverified: two consecutive user Contents after a crashed turn (Open decision 2). Run `uv run python evals/run_routing.py` and `evals/run_extraction.py` to score quality. **2026-11-28:** with synthetic data on the free tier, the Care Navigator called `get_tracker_log` and flagged the severe reading with the 911 symptom check, the Results Guide called `get_lab_history` and cited each report's page, and the Health Librarian called `get_preventive_checklist` and listed MyHealthfinder titles with their links.

---

## 14. Frontends

Two clients use the same API. The Streamlit UI (§14.1) came first. The React client (§14.2, `web/`) is served by the API itself and reaches parity. Both stay until the owner retires one.

### 14.1 Streamlit (`frontend/`)

![Welcome view](images/ui-welcome.png)

- **Identity:** white and pine green, clinical. Tokens in `.streamlit/config.toml` (white `#FFFFFF`, mist `#F2F7F4`, pine `#0B5D45`, fern `#E3F1E9`, sage `#D3E3DA`, ink `#13221C`; emergency red `#B42318` only for emergency guidance). Fonts: Source Serif 4 for headings (a medical-journal register) and IBM Plex Sans for body. Layout CSS is in `frontend/style.css`.
- **Signature:** a pine "Your AI care team" header listing the five roles (Care Navigator, Health Librarian, Results Guide, Nutrition Coach, Front Desk); it turns compact inside a conversation. The role handling the conversation is lit (and an Emergency chip appears for emergency turns), making the hub-and-spoke routing visible to the patient.
- **Messages** render in keyed containers (`st-key-msg-u-*`, `-a-*`, `-e-*`) styled as a fern patient bubble, a white assistant card with a desk eyebrow, and a red-bordered emergency card. Streaming shows a three-dot typing indicator until the first token, plus tool status lines ("Checked MedlinePlus", "Checked your health record").
- **Consent card** replaces the input while a prompt is pending (see §5.3). Under the latest reply, a quiet **Try again** regenerates it: the old reply is hidden while the new one streams in its place.
- **Health record page** (`?view=record`, linked from the sidebar with an entry count; the welcome view nudges while it's empty): "About you" fields plus six section cards in two columns, allergies and medications first. Each entry shows where it came from ("Added by you" / "From a conversation") with edit and remove; each card has an add box. Allergies get a thin amber top edge (red stays reserved for emergencies). Streamlit forms don't receive `st-key-*` classes, so add forms sit inside keyed containers for styling. Below the cards, **From your past conversations** lists the summaries the team can recall (read-only), and says that deleting a conversation deletes its summary.
- **Weight page** (`?view=weight`, `frontend/weight_page.py`): a setup form with the safety checks, then a day picker, stat tiles (weight with 7-day change, eaten with a meter against the target, burnt as baseline + exercise, balance), food grouped by meal with the AI's item breakdown, weight and exercise cards, a "Plan tomorrow" call-out, and two 30-day charts in Altair: weight as a single line with the goal as a labeled rule, and daily balance as diverging bars around zero (green `#1B8A5F` deficit, amber `#D9892B` surplus; the pair passed the dataviz palette validator for CVD separation, and the amber's low contrast is covered by bar direction and a table view). Every chart has hover tooltips and a table twin. Charts share one scale per chart, so a reference layer can't pull the axis to zero.

![Weight page](images/ui-weight.png)

![Health record](images/ui-record.png)
- **Reports:** attach PDFs with the **+** in the chat input; the UI uploads, shows "Reading your report…" until extraction finishes, then sends the turn with the attachments. Messages show a PDF chip; the sidebar lists reports with Remove.
- **Role icons:** compass (Care Navigator), open book (Health Librarian), leaf (Nutrition Coach), report with chart (Results Guide), speech bubble (Front Desk), drawn as inline SVG line icons. Each appears on its welcome card and as the avatar on its replies; emergency replies use a red warning avatar.
- **Welcome view:** "How can we help today?" plus four "meet your AI care team" cards (the specialists) and a slim Front Desk strip, each with a one-tap example that goes straight to that role (`ChatIn.agent`). It fits a 1080 px window without the chat container scrolling; Streamlit scrolls chat pages to the bottom, so any overflow hides the header.
- **Polish:** three-dot typing indicator, gentle entrance animation for new messages (disabled under reduced motion), raised message box, card-style sidebar items with status pills, faint mint glow behind the header. `?c=<session id>` deep-links a conversation. The dev user switcher is under "Developer". `toolbarMode = "minimal"` hides Streamlit's Deploy/dev menu.
- **Health trackers** (`?view=trackers`, `trackers_page.py`): the severe-reading banner when it applies, three tiles (latest blood pressure with its label and 14-day average, latest blood sugar, symptom diary count and most frequent), then tabs for blood pressure (systolic and diastolic lines with a dashed 130/80 reference), blood sugar (a 70–130 before-meal band, a dashed 180 after-meal limit, points colored by their timing-aware label; mg/dL ↔ mmol/L), and the symptom diary (severity over time, filterable by symptom). Each tab has an add form (date and time default to now), the recent list with labels and remove, and a table twin.
- **Lab results over time** (`?view=labs`, `labs_page.py`): a test picker, one chart with the reference band shaded and points labeled with the printed value (green in range, amber outside), the points as a table with report and page, "Ask the AI Results Guide about …" (a new conversation routed to the Results Guide), and an all-tests list with latest value, flag, and change.
- **Preventive care** (`?view=preventive`, `preventive_page.py`): a short form (age, sex, pregnant, sexually active, tobacco; prefilled from the weight plan), then the screenings with tick boxes and the date done, the other MyHealthfinder categories as link lists in two columns, and the MyHealthfinder logo with attribution.
- **Your data** (`?view=data`, `data_page.py`): what is kept, "Prepare my download" → JSON, each report's PDF, and delete everything behind a typed confirmation. The sidebar groups the health pages under "Your health" and puts this page under Account.
- **Fewer API calls per click:** every Streamlit interaction reruns the script, which used to re-read sessions, the record, documents, the weight summary, and the page's own data. `common.api` now caches an allow-list of GET paths per user (30 s; only 200s, never errors), and any write from the session (POST/PUT/PATCH/DELETE, or a chat stream) bumps a version that invalidates them. Ratings are an `st.fragment`. Measured against the committed UI: a thumbs click went from 10 API reads + 1 write to just the write, and switching blood-sugar units from 5 reads to 0.
- **Admin speed and quota:** the Answer quality page starts with "Speed and cost, by AI role" (median and 95th-percentile reply time, median time to the first word, model calls, prompt and thinking tokens, cached share, how often a backup model answered, from `turn_metrics`) and "Model quota today" (requests, 429s, learned daily limit, used-up-until).
- More screenshots: `docs/images/ui-report.png`, `ui-consent.png`, `ui-knowledge.png`, `ui-emergency.png`, `ui-mobile.png`, `ui-record.png`, `ui-nutrition.png` (a real Gemini reply from the coach).

### 14.2 React client (`web/`, 2026-12-05)

![React client: the AI Results Guide explaining a synthetic report](images/web-report.png)

**Why.** Streamlit reruns the whole script on every click and draws a page in about 2 s; it can't stream into an arbitrary element or keep state between interactions without workarounds (the 30 s read cache, fragments). The React client is a static single-page app: first load to the welcome view **0.5 s** locally (Streamlit: about 2.1 s), interactions with no server round trip, and tokens painted as they arrive.

**Shape.** Vite + React 18 + TypeScript (strict), no UI framework. `npm run build` writes `web/dist`, which FastAPI serves at `/` (`api/web.py`; mounted after every API route, so `/api/*` and `/healthz` always win). Same origin, so no CORS. Hashed assets are cached for a year and the HTML is revalidated on every load. HTML responses carry a Content Security Policy: scripts from this origin only, Google Fonts, the MyHealthfinder logo, and the identity provider for token calls. Bundle: 72 KB gzipped for the first screen; each other page and the Auth0 SDK (sign-in mode only) load on demand. Hash routes (`#/c/<id>`, `#/record`, `#/weight`, `#/trackers`, `#/labs`, `#/preventive`, `#/data`, `#/quality`) deep-link without server rewrites.

**Data.** `lib/api.ts`: `useApi(path)` dedupes reads and keeps them until any write, and every write or chat turn calls `invalidate()`, so on-screen reads refetch. That is the Streamlit cache's rule, minus the 30 s window. Chat turns are a `fetch` POST read as Server-Sent Events (EventSource can't POST or send headers): `route` lights the desk, `token` appends, `tool` shows a status line, and `replace` swaps the text. When the stream ends the client fetches the stored conversation, then drops the live copy, so nothing flashes. The AI title is picked up 6 s later.

**Sign-in.** Dev mode keeps the `X-User-Id` switcher. In oidc mode the client uses Auth0's SPA SDK: Authorization Code + PKCE, no client secret, rotating refresh tokens. It sends the ID token as the Bearer token, the same contract as Streamlit's. An ID token's audience is the client that asked for it, so the API accepts `OIDC_CLIENT_ID` (Streamlit) or `OIDC_SPA_CLIENT_ID` (React). `GET /api/config` (public) tells the client which mode it's in, the issuer, the SPA client id, the emergency number, and the upload limit. On a 401 the client refreshes the token once, then asks the patient to sign in again.

**Untrusted text.** Replies are model-written Markdown. `lib/markdown.ts` renders it with marked and escapes every raw HTML token, so markup in the text never becomes markup. Images become links, and only http(s) and mailto links survive. Checked against script tags, event-handler attributes, `javascript:` and `data:` links, and quote breaking. DOMPurify was dropped: its advisory (≤ 3.4.18) was fixed only in releases days old, and with no HTML passed through it has nothing left to do. The doctor summary is the server's escaped page in a sandboxed `srcdoc` frame that runs no scripts.

**Design.** The same tokens, fonts and signature as Streamlit (§14.1), in one stylesheet (`src/styles.css`). Below 900 px the sidebar becomes a drawer, and nothing scrolls sideways at 390 px. Charts are hand-drawn SVG (`components/Charts.tsx`) to the dataviz skill's specs: 2 px lines, ringed 8 px dots, at most 12 px bars with rounded data ends, hairline grid, a crosshair that snaps to the nearest date with one tooltip for every series, arrow keys for the same readout, and a table twin under every chart. Palette pairs were run through the validator. Green/amber passes (amber's low contrast is covered by labels and the table). Green/slate for systolic/diastolic failed (normal-vision ΔE 10.6), so the React client draws diastolic in violet `#7A4FC9` (ΔE 27.7).

**Checked in a browser** (Playwright, system Chrome, real API and Gemini):

- a Front Desk turn streamed;
- thumbs-down with a reason reached the admin page;
- the record, weight plan, meal and weight entries;
- blood pressure readings, a severe one raising the red banner, and the chart tooltip;
- blood sugar with mmol/L;
- a synthetic CBC PDF uploaded through the paperclip ("Reading your report…"), routed to the Results Guide, with its tests on the labs page;
- phone width with the drawer;
- no console or CSP errors anywhere.

CI builds it (`npm ci`, `npm audit`, strict `tsc`, `vite build`), and the `api` image builds it in a Node stage.

## 15. Health library (trial, 2026-12-07)

An LLM-maintained wiki in the style of Karpathy's "LLM wiki" pattern. A model writes a library of linked health pages offline from trusted sources, and code keeps them honest. It is meant to sit in front of the Health Librarian's live MedlinePlus search. **Trial scope:** build, lint and an eval. No agent reads the library yet, and nothing in a patient's turn changes.

**Why.** The Librarian searches MedlinePlus live: 3 short summaries per search, every word must match ("statins side effects mechanism" → nothing), an 80/min cap, and a network call per question. A library built in advance can be searched by meaning, combine several topics on one page, and answer without the live call.

**Layers** (`knowledge/`, rules in `knowledge/SCHEMA.md`):

| Layer | Files | Written by |
|---|---|---|
| Sources | `sources/medlineplus/<topic id>.json` | `snapshot`, from NLM's daily health-topics XML: summary as plain text, SHA-256, snapshot date, other names, groups, related topics, agency credit split off |
| Plan | `topics.json` | people: 36 pages, each from 1 to 5 topics, with the reason it exists (an eval case or a common question) |
| Pages | `wiki/<id>.md` | `build` (a model), then reviewers. Markdown with YAML front matter: points under fixed headings, each ending in footnotes that quote the source word for word |
| Index, log | `wiki/index.md`, `wiki/log.md` | regenerated catalog; append-only history, including every dropped point |

**Rights.** MedlinePlus topic summaries are public domain. Drug monographs, linked "site" resources and images are copyrighted and never stored. Pages credit MedlinePlus.gov as NLM asks. MyHealthfinder must be shown unaltered, so it is not a source; screenings stay with `get_preventive_checklist`.

**Ingest (`build`).**
1. One structured call per page (`prompts/library_page.md`, frozen; sources as tagged data, `<`/`>` neutralized).
2. Code checks every point:
   - each quote's words appear in the cited source in the same order (case, punctuation and line breaks ignored), with at least 3 words and no ellipsis;
   - every number in the point appears in its quotes;
   - no doses (lab units like mg/dL are allowed);
   - known headings in order, at most 8 points per section, a short summary with no numbers, and see-also links only to real pages.
3. A failing draft gets one rewrite listing its problems, each misquote with the closest source passage, and a second rewrite if a Symptoms or When to get medical help point would be lost. Points that still fail are dropped, never kept, and recorded in the page's `dropped` and the log.
4. Hedging is off and the timeout is 120 s, because a page takes 10 to 30 s. The page records the model that actually answered and the prompt version. A plain `build` redoes missing pages, pages with a changed source, and pages written with an older prompt, retrying model failures in two later passes.

**Lint.** It runs as a CLI and in pytest (`test_the_committed_library_passes_lint`).
- Errors: unparsable pages, quotes or numbers no longer supported, doses, broken links, sources missing from the snapshot, a stale index.
- Warnings:
  - stale pages (source hash changed: rebuild; until then the app should search live);
  - pages written with an older prompt;
  - pages that lost points from a safety section;
  - unbuilt plan pages, pages nothing links to, and unreviewed pages.

**What code can't check.** A quote proves the source says something close by, not that the point says the same thing. The first page built dropped a caveat: "can lead to a serious problem or death" for the source's "or, in rare cases, even cause death". So the prompt now requires keeping qualifiers. `evals/run_library.py` has a different model judge every point against its quotes, and clinician review (`reviewed_by`) gates production use.

**Findings from the build.**
- **Character matching was too strict.** Matching quotes character by character dropped the Blood thinners page's entire "call your provider if you have any sign of serious bleeding" list: 4 points, the most safety-relevant ones. The model had quoted the bullets as "a, b, c". Matching by word sequence fixed it (15 points, none dropped) without loosening "word for word".
- **The remaining misquotes were real.** The model skipped list items or sentences, replaced "This" with what it referred to, or joined two sentences from different places. So a misquote's problem message now carries the closest source passage, and a short quote may be a whole bullet ("Smoking").
- **Dropping points could remove the most important content.** Two misquoted bullets left the Heart attack page without chest discomfort or shortness of breath. Now:
  - a page that would lose Symptoms or When to get medical help points gets a second rewrite (after it, 16 points, none dropped);
  - drops are recorded in the page's `dropped` front matter;
  - lint warns about any page that lost safety points.
- **Pages can be faithful and still incomplete.** The Pain relievers page left out "it's common for people to take too much [acetaminophen] accidentally". So the prompt puts safety cautions first, and the judge lists missing cautions.
- **The free tier is unreliable for batch work.** One overnight rebuild lost 26 of 36 pages to 503s and timeouts. Pages now record their prompt version (`prompt`), so `build` redoes outdated ones, and failed pages get two more passes two minutes apart. The next run recovered every failure.

**Trial results (2026-12-08).**
- **Build:** 36 pages and 452 points: 29 pages written by `gemini-3.1-flash-lite`, 7 by `gemini-3.5-flash-lite` (the fallback chain answered most). Lint reports 0 errors.
- **Faithfulness:** partial. The first eval run judged 15 of 36 pages with `gemini-3.6-flash`/`3.5-flash` before their daily quotas ran out, and only its counts survived (the script now saves after each page):

  | Points judged | Supported | Partly | Unsupported | Unsafe | Missing cautions |
  |---|---|---|---|---|---|
  | 166 | 154 (93%) | 12 (7%) | 0 | 0 | 13, on 8 of the 15 pages |

  The second run's judges (`3.8-flash`, `3.7-flash`) returned 503s, and those failures used up their 20-a-day quotas. The rest waits for the quota reset (`run_library.py --resume <file> --skip-retrieval`).
- **Retrieval:** 34 synthetic questions, 26 covered by the library and 8 not. The router's real search terms were used for the lexical and live methods.

  | Method | Right page in top 3 | At top 1 | Extra call | p50 |
  |---|---|---|---|---|
  | MedlinePlus live (today's prefetch) | 20 of 26 | – | HTTP | 831 ms |
  | Library, lexical (BM25 on router terms) | 25 of 26 | 24 | none | 0.8 ms |
  | Library, semantic (question embedding) | 26 of 26 | 25 | embedding | 511 ms |

  Notes on the live baseline:
  - 3 of its 6 misses weren't Librarian prefetches in production: the router sent two questions elsewhere and gave no terms for the screenings one. Counted that way, it found a relevant topic for 21 of 23 (its "Heart Health Tests" is relevant but not a library source).
  - Its real misses were "ibuprofen acetaminophen" (it returned Gout, Fever, Medicines and Children) and "fever adults" (Diarrhea, Valley Fever, Acute Bronchitis).
  - Lexical search missed "laceration stitches", which needs a synonym.
- **Knowing when to fall back is the open problem.**
  - Semantic scores: questions outside the library scored 0.759–0.804, and correct pages 0.799–0.94. A 0.80 cutoff keeps 25 of 25 and rejects 7 of 8, with no margin: "celiac diet" scored 0.804 on Diabetic diet.
  - Lexical scores: 5 of 8 outside questions scored 0, and the rest 2.9–4.9, against at least 4.9 for correct pages.
  - Neither score is a safe switch yet.
- **Speed is not the main gain.** A lexical lookup saves about 0.8 s against the live search, while the Librarian's first word takes 9.5 s (§10.3).

**Conclusion so far.**
- **What works:** grounded pages, with quotes verified in code and no unsupported or unsafe point among those judged, plus better retrieval than live search for covered topics.
- **What doesn't yet:** pages miss safety cautions (8 of 15 judged pages), and fallback detection has no margin.
- **Before any agent reads the library:**
  1. A code check that every caution sentence in a source (911, "call your provider", "too much", side effects) is quoted by some point.
  2. More out-of-library cases to calibrate the fallback, combining lexical, semantic and topic-name matches.
  3. The full judge run.
  4. Clinician review.
  5. Then an A/B of the Librarian on `run_quality.py`.

## 16. Roadmap

Phases and checkboxes are tracked in [CLAUDE.md](../CLAUDE.md#roadmap--status). Each phase ends with something demoable:

0. **Scaffolding** ✓: `docker compose up`, `/healthz` green, CI defined
1. **Vertical slice** ✓: chat, refresh the page, and the conversation is still there (checkpointer proven, including across an app restart)
2. **Hub-and-spoke** ✓: the UI shows which agent answered; a red-flag message returns the emergency template instantly
3. **Tools + memory** ✓: the assistant asks permission to remember an allergy, and a new session knows it; knowledge answers cite MedlinePlus
4. **Documents** ✓: upload a synthetic lab report and get abnormal values explained with page references
5. **Records and sessions** ✓: a health record every agent can read; a weight plan with the AI Nutrition Coach; regenerate ("Try again"); AI titles; conversation summaries recalled by recency and by meaning
6. **Hardening** (under way): rate limits ✓, PHI-safe logging + request ids ✓, Docker image and compose ✓, load test ✓, live evals in CI ✓, Auth0 sign-in ✓; next: hosting (open decision 1), tracing beyond request ids; the conversation memory switch ✓
7. **Patient features** (under way): reply ratings + answer-quality page ✓, summary for your doctor ✓, trackers (blood pressure, blood sugar, symptom diary) ✓, lab results over time ✓, download/delete my data ✓, preventive-care checklist (MyHealthfinder) ✓; later: caregiver profiles, nurse call-back requests, voice input, Chinese UI, reminders
