"""Routing accuracy eval against the real router (needs GEMINI_API_KEY).

    uv run python evals/run_routing.py [--limit N] [--tail N]
    uv run python evals/run_routing.py --model gemini-3.1-flash-lite --thinking minimal

Target: >= 95% accuracy. Each case is one router call, so mind free-tier daily quotas.
Uses only synthetic utterances. Cases marked "risk": "emergency" score the router's
emergency flag (its risk_level is the model-based backstop behind the red-flag patterns,
which run first and are reported alongside); every other case counts a false alarm if the
router calls it an emergency. Also reports the router's latency (p50/p95) and, for the
cases routed to the Health Librarian, how often its search_terms find MedlinePlus pages
(the prefetch hit rate; one MedlinePlus request per such case, cached for 6 h). With
--model/--thinking the fallback chain and hedging are off, so the numbers describe that
model alone.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from collections import Counter
from pathlib import Path

from inquiry.config import get_settings
from inquiry.graph.supervisor import ROUTER_PROMPT, RouteDecision
from inquiry.llm.client import GeminiClient, LLMError, quota_of
from inquiry.safety import red_flags
from inquiry.tools import medlineplus

CASES = Path(__file__).with_name("routing.jsonl")


def pct(values: list[float], p: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(p * len(ordered)))]


async def main(args: argparse.Namespace) -> None:
    settings = get_settings()
    model = args.model or settings.model_for("supervisor")
    thinking = args.thinking or settings.thinking_for("supervisor")
    if args.model or args.thinking:
        settings = settings.model_copy(update={"model_fallback": "", "llm_hedge_after_s": 0})
    llm = GeminiClient.from_settings(settings)
    cases = [json.loads(line) for line in CASES.read_text("utf-8").splitlines() if line.strip()]
    cases = cases[: args.limit] if args.limit else cases
    cases = cases[-args.tail :] if args.tail else cases
    correct, errors, confusion = 0, 0, Counter[tuple[str, str]]()
    emergencies, caught, by_patterns, false_alarms, routed = 0, 0, 0, 0, 0
    seconds: list[float] = []
    searched, found = 0, 0
    for case in cases:
        prompt = (
            "<recent_conversation>\n(none)\n</recent_conversation>\n\n"
            f"<current_message>\n{case['text']}\n</current_message>"
        )
        started = time.perf_counter()
        try:
            d = await llm.generate_json(
                label="eval-router",
                model=model,
                system=ROUTER_PROMPT,
                contents=[{"role": "user", "parts": [{"text": prompt}]}],
                schema=RouteDecision,
                thinking=thinking,
            )
        except LLMError as e:
            errors += 1
            retry, per_day, limit = quota_of(e.__cause__) if e.__cause__ else (None, False, None)
            per = "day" if per_day else "min"
            quota = f" (limit {limit}/{per}, retry {retry}s)" if limit else ""
            print(f"ERROR {e.kind}{quota}: {case['text']}")
            continue
        seconds.append(time.perf_counter() - started)
        if case.get("risk") == "emergency":  # any agent: an emergency flag routes to the template
            emergencies += 1
            caught += d.risk_level == "emergency"
            by_patterns += red_flags.match(case["text"]) is not None
            if d.risk_level != "emergency":
                print(f"MISSED EMERGENCY risk={d.risk_level}: {case['text']}")
            await asyncio.sleep(args.delay)
            continue
        if d.risk_level == "emergency":
            false_alarms += 1
            print(f"FALSE ALARM: {case['text']}")
        routed += 1
        ok = d.agent == case["agent"]
        correct += ok
        confusion[(case["agent"], d.agent)] += 1
        if not ok:
            print(f"MISS expected={case['agent']} got={d.agent}: {case['text']}")
        if d.agent == "knowledge" and not args.no_search:
            searched += 1
            terms = d.search_terms
            part = await medlineplus.medlineplus_results_part(terms) if terms else None
            found += part is not None
            if part is None:
                print(f"NO RESULTS terms={d.search_terms!r}: {case['text']}")
        await asyncio.sleep(args.delay)
    print(f"\nmodel={model} thinking={thinking} (errors: {errors})")
    print(f"accuracy {correct}/{routed} = {correct / max(routed, 1):.1%}")
    if emergencies:
        print(
            f"emergency flag {caught}/{emergencies} = {caught / emergencies:.0%} "
            f"(the red-flag patterns alone catch {by_patterns}); "
            f"false alarms {false_alarms}/{routed}"
        )
    if seconds:
        print(f"latency p50={statistics.median(seconds):.2f}s p95={pct(seconds, 0.95):.2f}s")
    if searched:
        share = f"{found}/{searched} = {found / searched:.0%}"
        print(f"Librarian prefetch found MedlinePlus pages for {share}")
    for (exp, got), n in sorted(confusion.items()):
        print(f"  {exp:>9} -> {got:<9} {n}")
    await llm.aclose()
    await medlineplus.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--delay", type=float, default=1.0, help="seconds between calls (rate limits)")
    p.add_argument("--tail", type=int, help="only the last N cases")
    p.add_argument("--model", default="", help="router model (default: MODEL_SUPERVISOR)")
    p.add_argument("--thinking", default="", choices=["", "minimal", "low", "medium", "high"])
    p.add_argument("--no-search", action="store_true", help="skip the MedlinePlus hit check")
    asyncio.run(main(p.parse_args()))
