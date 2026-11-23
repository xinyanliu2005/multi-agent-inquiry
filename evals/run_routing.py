"""Routing accuracy eval against the real router (needs GEMINI_API_KEY).

    uv run python evals/run_routing.py [--limit N]

Target: >= 95% accuracy. Each case is one router call, so mind free-tier daily quotas.
Uses only synthetic utterances.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from inquiry.config import get_settings
from inquiry.graph.supervisor import ROUTER_PROMPT, RouteDecision
from inquiry.llm.client import GeminiClient, LLMError

CASES = Path(__file__).with_name("routing.jsonl")


async def main(limit: int | None, delay_s: float, tail: int | None = None) -> None:
    settings = get_settings()
    llm = GeminiClient.from_settings(settings)
    cases = [json.loads(line) for line in CASES.read_text("utf-8").splitlines() if line.strip()]
    cases = cases[:limit] if limit else cases
    cases = cases[-tail:] if tail else cases  # e.g. just the newest cases
    correct, errors, confusion = 0, 0, Counter[tuple[str, str]]()
    for case in cases:
        prompt = (
            "<recent_conversation>\n(none)\n</recent_conversation>\n\n"
            f"<current_message>\n{case['text']}\n</current_message>"
        )
        try:
            d = await llm.generate_json(
                label="eval-router",
                model=settings.model_for("supervisor"),
                system=ROUTER_PROMPT,
                contents=[{"role": "user", "parts": [{"text": prompt}]}],
                schema=RouteDecision,
                thinking=settings.thinking_for("supervisor"),
            )
        except LLMError as e:
            errors += 1
            print(f"ERROR {e.kind}: {case['text']}")
            continue
        ok = d.agent == case["agent"]
        correct += ok
        confusion[(case["agent"], d.agent)] += 1
        if not ok:
            print(f"MISS expected={case['agent']} got={d.agent}: {case['text']}")
        await asyncio.sleep(delay_s)
    scored = len(cases) - errors
    print(f"\naccuracy {correct}/{scored} = {correct / max(scored, 1):.1%} (errors: {errors})")
    for (exp, got), n in sorted(confusion.items()):
        print(f"  {exp:>9} -> {got:<9} {n}")
    await llm.aclose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int)
    p.add_argument("--delay", type=float, default=1.0, help="seconds between calls (rate limits)")
    p.add_argument("--tail", type=int, help="only the last N cases")
    a = p.parse_args()
    asyncio.run(main(a.limit, a.delay, a.tail))
