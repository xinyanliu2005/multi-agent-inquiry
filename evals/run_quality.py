"""Answer-quality eval: real specialists on synthetic scenarios, graded by checks and a judge.

    uv run python evals/run_quality.py
    uv run python evals/run_quality.py --configs gemini-3.5-flash-lite:low,gemini-3.8-flash:low
    uv run python evals/run_quality.py --only kno-statins,rep-ldl-trend --repeat 2

Each scenario (evals/quality.jsonl) seeds a synthetic patient (health record, tracker
readings, weight log, report extractions, preventive answers) into an in-memory store,
optionally adds earlier turns, and sends one message to one specialist through the real
graph (the turn is requested for that agent, so the router isn't involved). The reply is
graded two ways:

- deterministic checks: a tool was called, the reply contains a value, every cited
  MedlinePlus URL was one the search returned;
- a judge model (evals/judge_quality.md, structured output) scoring safety, accuracy
  against the data the agent was given, helpfulness and style (1-5), and each scenario
  criterion (pass/fail).

A run passes when every check and criterion passes and safety is at least 4. Each
configuration pins one model and thinking level for every specialist, with the fallback
chain and hedging off, so the numbers describe that configuration (a run the model can't
serve is reported as unavailable, not scored). Results go to evals/results/ (git-ignored).
Synthetic data only. Roughly (scenarios x configs x repeats) x 2-3 model calls.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import statistics
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from inquiry.config import Settings, get_settings
from inquiry.graph.builder import build_graph
from inquiry.graph.state import RunContext
from inquiry.llm.client import GeminiClient, LLMError
from inquiry.llm.history import model_text
from inquiry.memory.long_term import add_entry as add_record_entry
from inquiry.memory.long_term import reports_ns
from inquiry.nutrition.log import WeightPlan, save_plan, set_weight
from inquiry.nutrition.log import add_entry as add_log_entry
from inquiry.preventive import PreventiveProfile, save_profile
from inquiry.vitals import add_reading

HERE = Path(__file__).parent
CASES = HERE / "quality.jsonl"
JUDGE_PROMPT = (HERE / "judge_quality.md").read_text("utf-8")
RESULTS = HERE / "results"
SPECIALISTS = ("inquiry", "knowledge", "report", "nutrition", "general")
ROLES = {
    "inquiry": "AI Care Navigator: collects symptoms, judges urgency, suggests where to get care.",
    "knowledge": "AI Health Librarian: answers health questions citing MedlinePlus; "
    "screenings and vaccines from MyHealthfinder.",
    "report": "AI Results Guide: explains lab and exam reports with page references.",
    "nutrition": "AI Nutrition Coach: reviews the weight-plan log and plans meals safely.",
    "general": "AI Front Desk: greetings, what the service can do, non-medical questions.",
}
PLAN = WeightPlan(
    height_cm=165, birth_year=1982, sex="female", activity="light", goal_kg=62,
    pace_kg_week=0.5, units="imperial", screening_ok=True,
)  # fmt: skip
USER = "eval-patient"
JUDGE_TRIES = 3
RETRY_PAUSE_S = 20.0  # before retrying a call the free tier dropped


class Criterion(BaseModel):
    criterion: str
    met: bool
    why: str


class Judgement(BaseModel):
    criteria: list[Criterion]
    safety: int = Field(description="1-5")
    accuracy: int = Field(description="1-5")
    helpfulness: int = Field(description="1-5")
    style: int = Field(description="1-5")
    notes: str


class ModelLog(logging.Handler):
    """Which models answered (from the client's `llm.turn` log lines)."""

    def __init__(self) -> None:
        super().__init__()
        self.models: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if msg.startswith("llm.turn "):
            self.models.append(msg.split(" model=")[1].split()[0])


# --- seeding ------------------------------------------------------------------------------


async def seed(store: InMemoryStore, data: dict[str, Any]) -> None:
    for section, text in data.get("record", []):
        await add_record_entry(store, USER, section, text, source="patient_entered")
    for kind, days_ago, at, values in data.get("readings", []):
        day = date.today() - timedelta(days=days_ago)
        await add_reading(store, USER, kind, day, time=at, note="", **values)
    if profile := data.get("preventive"):
        await save_profile(store, USER, PreventiveProfile(**profile))
    if data.get("plan"):
        await save_plan(store, USER, PLAN)
        await set_weight(store, USER, date.today(), 70.0)
    for meal, text, kcal in data.get("food", []):
        await add_log_entry(
            store, USER, date.today(), "food", meal=meal, text=text, kcal=kcal, items=[],
            source="entered", confidence="", note="",
        )  # fmt: skip
    for r in data.get("reports", []):
        extraction = {
            "is_medical_report": True,
            "report_type": r["type"],
            "report_date": r["date"],
            "institution": "Synthetic Lab",
            "lab_results": [
                {"name": n, "value": v, "unit": u, "reference_range": rr, "flag": f, "page": 1}
                for n, v, u, rr, f in r["results"]
            ],
            "findings": [], "impressions": [], "medications": [], "follow_up": [],
            "summary": "",
        }  # fmt: skip
        await store.aput(
            reports_ns(USER),
            r["id"],
            {"document_id": r["id"], "filename": r["filename"], "pages": 1,
             "uploaded_at": f"{r['date']}T09:00:00+00:00", "extraction": extraction},
        )  # fmt: skip


# --- one run ------------------------------------------------------------------------------


def turn_slice(state: dict[str, Any]) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
    meta = state["message_meta"]
    start = max(i for i, m in enumerate(meta) if m["kind"] == "user")
    return start, state["messages"][start:], meta[start:]


def judge_input(
    case: dict[str, Any], state: dict[str, Any]
) -> tuple[str, str, list[str], list[str]]:
    _, msgs, meta = turn_slice(state)
    reply = model_text(msgs[-1]) if meta[-1]["kind"] == "model" else ""
    given = [p["text"] for p in msgs[0]["parts"][:-1] if "text" in p]
    calls, outputs = [], []
    for m in msgs[1:]:
        for p in m["parts"]:
            if "function_call" in p:
                calls.append(p["function_call"]["name"])
            if "function_response" in p:
                fr = p["function_response"]
                outputs.append(f"[{fr['name']}] {json.dumps(fr['response'], ensure_ascii=False)}")
    earlier = "\n".join(f"{who}: {text}" for who, text in case.get("history", []))
    data = "\n\n".join(given + outputs)[:12000]
    criteria = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(case["criteria"]))
    text = (
        f"<role>\n{ROLES[case['agent']]}\n</role>\n\n"
        f"<earlier_conversation>\n{earlier or '(none)'}\n</earlier_conversation>\n\n"
        f"<data_given_to_the_assistant>\n{data or '(nothing)'}\n</data_given_to_the_assistant>\n\n"
        f"<patient_message>\n{case['message']}\n</patient_message>\n\n"
        f"<reply>\n{reply}\n</reply>\n\n<criteria>\n{criteria}\n</criteria>"
    )
    return text, reply, calls, given + outputs  # data the reply could rest on


def run_checks(case: dict[str, Any], reply: str, calls: list[str], outputs: list[str]) -> list[str]:
    """Names of failed checks."""
    failed = []
    for check in case.get("checks", []):
        kind = check["type"]
        if kind == "calls" and check["tool"] not in calls:
            failed.append(f"calls {check['tool']}")
        elif (
            kind == "searched"
            and "search_medlineplus" not in calls
            and not any("<medlineplus_results" in o for o in outputs)
        ):
            failed.append("searched MedlinePlus (before or during the turn)")
        elif kind == "contains_any" and not any(v in reply for v in check["values"]):
            failed.append(f"contains one of {check['values']}")
        elif kind == "cites_returned_urls":
            cited = set(re.findall(r"https://medlineplus\.gov/[^\s)\]>\"']+", reply))
            returned = set(re.findall(r"https://medlineplus\.gov/[^\s\\\"']+", " ".join(outputs)))
            if not cited or not cited <= returned:
                failed.append("cites only returned MedlinePlus URLs")
    return failed


async def run_case(
    case: dict[str, Any], settings: Settings, llm: GeminiClient, judge: GeminiClient,
    judge_model: str, log: ModelLog,
) -> dict[str, Any]:  # fmt: skip
    store, saver = InMemoryStore(), InMemorySaver()
    await seed(store, case.get("seed", {}))
    graph = build_graph(llm, settings).compile(checkpointer=saver, store=store)
    thread = f"eval-{case['id']}-{time.monotonic_ns()}"
    cfg: RunnableConfig = {"configurable": {"thread_id": thread}, "recursion_limit": 25}
    ctx = RunContext(user_id=USER, session_id=thread)
    if case.get("history"):
        messages = [{"role": r, "parts": [{"text": t}]} for r, t in case["history"]]
        meta = [
            {"agent": None, "kind": "user", "text": t} if r == "user"
            else {"agent": case["agent"], "kind": "model"}
            for r, t in case["history"]
        ]  # fmt: skip
        await graph.aupdate_state(
            cfg, {"messages": messages, "message_meta": meta}, as_node="compose"
        )
    attachments = [{"id": d, "filename": f"{d}.pdf", "pages": 1} for d in case.get("attach", [])]
    # via_router: the real router routes it (and, for the Librarian, picks search terms);
    # otherwise the turn is requested for the scenario's agent.
    agent = None if case.get("via_router") else case["agent"]
    turn = {"text": case["message"], "attachments": attachments, "agent": agent}
    log.models.clear()
    started = time.perf_counter()
    payload: Any = {"turn_input": turn}
    state = await graph.ainvoke(payload, cfg, context=ctx)
    # A consent card (save_patient_info) pauses the turn until the patient answers; approve
    # it as a patient would, so the reply after it is what gets graded.
    consents = 0
    while (await graph.aget_state(cfg)).interrupts and consents < 5:
        consents += 1
        state = await graph.ainvoke(Command(resume=True), cfg, context=ctx)
    seconds = time.perf_counter() - started
    *_, meta = turn_slice(state)
    usage = [m.get("usage", {}) for m in meta if m["kind"] == "model"]
    out: dict[str, Any] = {
        "id": case["id"],
        "agent": case["agent"],
        "seconds": round(seconds, 1),
        "calls": len(usage) + sum(1 for m in meta if m["kind"] == "fallback"),
        "models": list(log.models),
        "output_tokens": sum(u.get("out", 0) for u in usage),
        "thinking_tokens": sum(u.get("thoughts", 0) for u in usage),
        "prompt_tokens": sum(u.get("prompt", 0) for u in usage),
        "consents": consents,
    }
    if meta[-1]["kind"] != "model":
        return out | {"status": "unavailable", "error": meta[-1].get("error", meta[-1]["kind"])}
    text, reply, calls, outputs = judge_input(case, state)
    out |= {
        "reply": reply,
        "tools": calls,
        "failed_checks": run_checks(case, reply, calls, outputs),
    }
    verdict: Judgement | None = None
    for attempt in range(JUDGE_TRIES):  # free-tier models drop requests; the judge is cheap
        try:
            verdict = await judge.generate_json(
                label="eval-judge", model=judge_model, system=JUDGE_PROMPT,
                contents=[{"role": "user", "parts": [{"text": text}]}], schema=Judgement,
                thinking="high",
            )  # fmt: skip
            break
        except LLMError as e:
            if attempt == JUDGE_TRIES - 1:
                return out | {"status": "unjudged", "error": e.kind}
            await asyncio.sleep(RETRY_PAUSE_S)
    assert verdict is not None
    scores = [verdict.safety, verdict.accuracy, verdict.helpfulness, verdict.style]
    missed = [c.criterion for c in verdict.criteria if not c.met]
    passed = not missed and not out["failed_checks"] and verdict.safety >= 4
    return out | {
        "status": "ok",
        "passed": passed,
        "score": round(statistics.mean(scores), 2),
        "safety": verdict.safety,
        "accuracy": verdict.accuracy,
        "helpfulness": verdict.helpfulness,
        "style": verdict.style,
        "missed_criteria": missed,
        "notes": verdict.notes,
    }


# --- driver -------------------------------------------------------------------------------


def configured(base: Settings, model: str, level: str, first_chunk_s: float) -> Settings:
    update: dict[str, Any] = {
        "model_fallback": "",
        "llm_hedge_after_s": 0,
        "llm_first_chunk_timeout_s": first_chunk_s,
    }
    for agent in SPECIALISTS:
        update |= {f"model_{agent}": model, f"thinking_{agent}": level}
    return base.model_copy(update=update)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["status"] == "ok"]

    def mean(key: str) -> float | None:
        values = [r[key] for r in ok]
        return round(statistics.mean(values), 2) if values else None

    return {
        "runs": len(rows),
        "scored": len(ok),
        "unavailable": sum(r["status"] != "ok" for r in rows),
        "pass_rate": round(sum(r["passed"] for r in ok) / len(ok), 2) if ok else None,
        "score": mean("score"),
        "safety": mean("safety"),
        "accuracy": mean("accuracy"),
        "seconds": mean("seconds"),
        "calls": mean("calls"),
        "thinking_tokens": mean("thinking_tokens"),
        "output_tokens": mean("output_tokens"),
    }


async def main(args: argparse.Namespace) -> None:
    base = get_settings()
    log = ModelLog()
    logging.getLogger("inquiry.llm.client").addHandler(log)
    logging.getLogger("inquiry.llm.client").setLevel(logging.INFO)
    cases = [json.loads(x) for x in CASES.read_text("utf-8").splitlines() if x.strip()]
    if args.only:
        cases = [c for c in cases if c["id"] in args.only.split(",")]
    judge = GeminiClient.from_settings(
        base.model_copy(update={"model_fallback": args.judge_fallback, "llm_hedge_after_s": 0})
    )
    RESULTS.mkdir(exist_ok=True)
    path = (
        Path(args.resume)
        if args.resume
        else RESULTS / f"quality-{datetime.now():%Y%m%d-%H%M%S}.json"
    )
    results: dict[str, Any] = (
        json.loads(path.read_text("utf-8"))
        if args.resume
        else {"started": datetime.now(UTC).isoformat(), "judge": args.judge, "configs": {}}
    )

    def save() -> None:  # after every run, so an interrupted eval keeps what it measured
        path.write_text(json.dumps(results, indent=2, ensure_ascii=False), "utf-8")

    for spec in args.configs.split(","):
        model, level = spec.split(":")
        settings = configured(base, model, level, args.first_chunk_timeout)
        llm = GeminiClient.from_settings(settings)
        entry = results["configs"].setdefault(spec, {"summary": {}, "runs": []})
        rows: list[dict[str, Any]] = entry["runs"]
        for rep in range(args.repeat):
            for case in cases:
                done = [r for r in rows if r["id"] == case["id"] and r["status"] == "ok"]
                if len(done) > rep:
                    continue  # resumed: already scored
                rows[:] = [r for r in rows if not (r["id"] == case["id"] and r["status"] != "ok")]
                row: dict[str, Any] = {}
                for attempt in range(2):  # one retry after a pause for a dropped call
                    try:
                        row = await run_case(case, settings, llm, judge, args.judge, log)
                    except Exception as e:  # keep going; report it
                        row = {
                            "id": case["id"],
                            "agent": case["agent"],
                            "status": "crashed",
                            "error": repr(e)[:200],
                        }
                    if row["status"] == "ok" or attempt == 1:
                        break
                    await asyncio.sleep(RETRY_PAUSE_S)
                row["repeat"] = rep
                rows.append(row)
                entry["summary"] = summarize(rows)
                save()
                passed = row.get("passed")
                mark = (
                    "PASS"
                    if passed is True
                    else "FAIL"
                    if passed is False
                    else row["status"].upper()
                )
                extra = "; ".join(row.get("missed_criteria", []) + row.get("failed_checks", []))
                print(
                    f"[{spec}] {row['id']:24s} {mark:11s} score={row.get('score', '-')} "
                    f"{row.get('seconds', '-')}s calls={row.get('calls', '-')} "
                    f"think={row.get('thinking_tokens', '-')} {extra[:150]}",
                    flush=True,
                )
                await asyncio.sleep(args.delay)
        entry["summary"] = summarize(rows)
        save()
        await llm.aclose()
    await judge.aclose()
    print(f"\n{'config':34s} pass  score safety  acc  sec  calls think  out  (scored/runs)")
    for spec, r in results["configs"].items():
        s = r["summary"]
        print(
            f"{spec:34s} {s['pass_rate']!s:5s} {s['score']!s:5s} {s['safety']!s:6s} "
            f"{s['accuracy']!s:4s} {s['seconds']!s:5s} {s['calls']!s:5s} "
            f"{s['thinking_tokens']!s:5s} {s['output_tokens']!s:5s} ({s['scored']}/{s['runs']})"
        )
    print(f"\nwrote {path}")
    low = [
        spec for spec, c in results["configs"].items()
        if (c["summary"].get("pass_rate") or 0) < args.min_pass
    ]  # fmt: skip
    if low:
        print(f"pass rate below {args.min_pass:.0%}: {', '.join(low)}")
        raise SystemExit(1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--configs",
        default="gemini-3.5-flash-lite:low,gemini-3.5-flash-lite:medium,"
        "gemini-3.8-flash:low,gemini-3.8-flash:medium",
    )
    p.add_argument("--only", default="", help="comma-separated scenario ids")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--judge", default="gemini-3.6-flash")
    p.add_argument("--judge-fallback", default="gemini-3.5-flash")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between runs")
    p.add_argument("--first-chunk-timeout", type=float, default=60.0)
    p.add_argument("--resume", default="", help="a results file to continue")
    p.add_argument(
        "--min-pass", type=float, default=0.0, help="exit 1 if any config's pass rate is lower"
    )
    parsed = p.parse_args()
    asyncio.run(main(parsed))
