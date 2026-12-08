"""Health library trial eval (needs GEMINI_API_KEY; synthetic questions only).

    uv run python evals/run_library.py                      # everything
    uv run python evals/run_library.py --skip-judge         # retrieval only
    uv run python evals/run_library.py --resume FILE        # reuse judged pages / router terms
    uv run python evals/run_library.py --resume FILE --rejudge a,b --skip-retrieval

1. Lint: the deterministic checks over knowledge/wiki (same as pytest).
2. Faithfulness: a judge model (a different model from the page writer) reads each page's
   points next to their quotes and full sources: supported / partly / unsupported, and
   unsafe. One call per page. This is what the code checks can't see.
3. Retrieval: for each question in evals/library.jsonl, does the right page come up?
   - router terms: the real router's search_terms for the question (one call each), as
     production would produce them;
   - MedlinePlus live (today's path): the prefetch search on those terms, with its
     shorter retries; a hit is a result whose URL is a source of an expected page;
   - library, lexical (BM25 over page sections, no API call) on the router terms;
   - library, semantic (gemini-embedding-001 over sections) on the question itself.
   Out-of-library questions ("expect": []) should score below the semantic cutoff, so the
   app would fall back to live MedlinePlus; the script suggests that cutoff.
Results go to evals/results/library-<timestamp>.json (git-ignored).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import statistics
import time
import xml.etree.ElementTree as ET
from collections import Counter, deque
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import httpx
from google.genai import errors as genai_errors
from pydantic import BaseModel

from inquiry.config import get_settings
from inquiry.graph.supervisor import ROUTER_PROMPT, RouteDecision
from inquiry.library.lint import lint, load_pages
from inquiry.library.page import Page, SearchSection, search_sections
from inquiry.library.sources import load_plan, load_sources
from inquiry.llm.client import GeminiClient, LLMError, quota_of
from inquiry.llm.embeddings import GeminiEmbeddings
from inquiry.tools import medlineplus

HERE = Path(__file__).parent
ROOT = HERE.parent / "knowledge"
CASES = HERE / "library.jsonl"
JUDGE_PROMPT = (HERE / "judge_library.md").read_text(encoding="utf-8")


class PointVerdict(BaseModel):
    n: int
    verdict: Literal["supported", "partly", "unsupported"]
    unsafe: bool
    issue: str


class PageVerdict(BaseModel):
    points: list[PointVerdict]
    missing_cautions: list[str]


def _data(value: object) -> str:
    return json.dumps(value, ensure_ascii=False).replace("<", "‹").replace(">", "›")


def judge_request(
    page: Page, sources: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    points: list[dict[str, Any]] = []
    titles = {s.id: s.title for s in page.sources}
    for section in page.sections:
        for p in section.points:
            points.append(
                {
                    "n": len(points) + 1,
                    "heading": section.heading,
                    "text": p.text,
                    "quotes": [
                        {"source": titles[c.source_id], "quote": c.quote} for c in p.citations
                    ],
                }
            )
    src = [{"title": sources[s.id].title, "text": sources[s.id].text} for s in page.sources]
    text = f"<sources>{_data(src)}</sources>\n\n<points>{_data(points)}</points>"
    return [{"role": "user", "parts": [{"text": text}]}], points


async def judge_pages(
    pages: dict[str, Page],
    sources: dict[str, Any],
    judge: GeminiClient,
    model: str,
    done: dict[str, Any],
    save: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Judge each page not already judged; `save` runs after every page, so a quota stop
    keeps what was done (resume with --resume)."""
    results = dict(done)
    for i, (pid, page) in enumerate(sorted(pages.items()), start=1):
        if pid in results and "error" not in results[pid]:
            continue
        contents, points = judge_request(page, sources)
        try:
            verdict = await judge.generate_json(
                label="library_judge",
                model=model,
                system=JUDGE_PROMPT,
                contents=contents,
                schema=PageVerdict,
                thinking="medium",
                max_output_tokens=8192,
            )
        except LLMError as e:
            results[pid] = {"error": e.kind}
            save(results)
            print(f"  judge [{i}/{len(pages)}] {pid}: error {e.kind}")
            continue
        by_n = {v.n: v for v in verdict.points}
        rows = []
        for p in points:
            v = by_n.get(p["n"])
            rows.append(
                {
                    **p,
                    "verdict": v.verdict if v else "missing",
                    "unsafe": bool(v and v.unsafe),
                    "issue": v.issue if v else "",
                }
            )
        results[pid] = {"points": rows, "missing_cautions": verdict.missing_cautions}
        save(results)
        c = Counter(r["verdict"] for r in rows)
        print(
            f"  judge [{i}/{len(pages)}] {pid}: {c['supported']} supported, {c['partly']} partly, "
            f"{c['unsupported']} unsupported, {sum(r['unsafe'] for r in rows)} unsafe, "
            f"{len(verdict.missing_cautions)} missing cautions"
        )
    return results


# --- Retrieval -----------------------------------------------------------------------

_STOP = set(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "should",
        "so",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "get",
        "getting",
    ]
)


def tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = [tokens(d) for d in docs]
        self.k1, self.b = k1, b
        self.avg = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    def scores(self, query: str) -> list[float]:
        q = tokens(query)
        out = []
        for tf, d in zip(self.tf, self.docs, strict=True):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += (
                        self.idf[t]
                        * f
                        * (self.k1 + 1)
                        / (f + self.k1 * (1 - self.b + self.b * len(d) / self.avg))
                    )
            out.append(s)
        return out


def ranked_pages(sections: list[SearchSection], scores: list[float]) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    for s, sc in zip(sections, scores, strict=True):
        best[s.page] = max(best.get(s.page, -1e9), sc)
    return sorted(best.items(), key=lambda kv: -kv[1])


def hit(ranked: list[str], expect: list[str], k: int) -> bool:
    return any(p in expect for p in ranked[:k])


async def router_terms(llm: GeminiClient, model: str, question: str) -> dict[str, Any]:
    from inquiry.graph.supervisor import router_input

    state: Any = {"pending_turn": {"text": question}, "messages": [], "message_meta": []}
    t0 = time.perf_counter()
    d = await llm.generate_json(
        label="supervisor",
        model=model,
        system=ROUTER_PROMPT,
        contents=router_input(state),
        schema=RouteDecision,
        thinking="low",
    )
    return {
        "agent": d.agent,
        "terms": " ".join(d.search_terms.split()),
        "ms": round((time.perf_counter() - t0) * 1000),
    }


async def medlineplus_live(terms: str) -> dict[str, Any]:
    """The production prefetch's search: full terms, then the first 2 words, then 1."""
    words = terms.split()
    tries = list(dict.fromkeys(" ".join(words[:n]) for n in (len(words), 2, 1) if n <= len(words)))
    t0 = time.perf_counter()
    results: list[dict[str, str]] = []
    used = ""
    for attempt in tries:
        try:
            results = await medlineplus.search(attempt)
        except (httpx.HTTPError, ET.ParseError, RuntimeError) as e:
            return {"error": type(e).__name__, "ms": round((time.perf_counter() - t0) * 1000)}
        if results:
            used = attempt
            break
    return {
        "used": used,
        "results": [{"title": r["title"], "url": r["url"]} for r in results],
        "ms": round((time.perf_counter() - t0) * 1000),
    }


class EmbedLimiter:
    """The free tier allows 100 embedding requests a minute, and every text in a batch
    counts as one (measured 2026-12-08: four batches of 50 -> 429). Stay under 90, and on
    a 429 wait out its RetryInfo once."""

    def __init__(self, per_minute: int = 90) -> None:
        self.per_minute = per_minute
        self.sent: deque[tuple[float, int]] = deque()

    async def embed(self, emb: GeminiEmbeddings, texts: list[str]) -> list[list[float]]:
        while True:
            now = time.monotonic()
            while self.sent and now - self.sent[0][0] > 60:
                self.sent.popleft()
            if sum(n for _, n in self.sent) + len(texts) <= self.per_minute:
                break
            await asyncio.sleep(60 - (now - self.sent[0][0]) + 0.5)
        self.sent.append((time.monotonic(), len(texts)))
        try:
            return await emb.aembed_documents(texts)
        except genai_errors.ClientError as e:
            if e.code != 429:
                raise
            wait, _, _ = quota_of(e)
            await asyncio.sleep((wait or 30) + 1)
            return await emb.aembed_documents(texts)


def cosine_rank(vecs: list[list[float]], q: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(v, q, strict=True)) for v in vecs]


def suggest_cutoff(inside: list[float], outside: list[float]) -> tuple[float, int, int]:
    """The threshold that best separates correct in-library top scores from out-of-library
    ones: (cutoff, in-library kept, out-of-library rejected)."""
    best = (0.0, -1, -1)
    for t in sorted(set(inside + outside)):
        kept = sum(s >= t for s in inside)
        rejected = sum(s < t for s in outside)
        if kept + rejected > best[1] + best[2]:
            best = (t, kept, rejected)
    return best


async def main() -> None:
    ap = argparse.ArgumentParser()
    # Judges differ from the page writers (Flash-Lite). Free-tier daily quotas are small
    # (about 20 calls each), so a full run may need two judge models or --resume.
    ap.add_argument("--judge", default="gemini-3.6-flash")
    ap.add_argument("--judge-fallback", default="gemini-3.5-flash,gemini-3.8-flash")
    ap.add_argument("--skip-judge", action="store_true")
    ap.add_argument("--skip-router", action="store_true", help="use the question as the terms")
    ap.add_argument("--resume", default="")
    ap.add_argument("--rejudge", default="", help="comma-separated pages to judge again")
    ap.add_argument("--skip-retrieval", action="store_true", help="reuse --resume's retrieval")
    args = ap.parse_args()

    settings = get_settings()
    sources = load_sources(ROOT / "sources" / "medlineplus")
    plan = load_plan(ROOT / "topics.json")
    pages, _ = load_pages(ROOT / "wiki")
    previous: dict[str, Any] = (
        json.loads(Path(args.resume).read_text()) if args.resume else {}  # noqa: ASYNC240
    )
    out: dict[str, Any] = {
        "started": datetime.now().isoformat(timespec="seconds"),
        "pages": len(pages),
    }
    (HERE / "results").mkdir(exist_ok=True)
    path = HERE / "results" / f"library-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"

    def save(judged: dict[str, Any] | None = None) -> None:
        if judged is not None:
            out["judge"] = judged
        path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=list))

    findings = lint(ROOT / "wiki", sources, plan)
    out["lint"] = {
        "errors": [str(f) for f in findings if f.level == "error"],
        "warnings": sum(1 for f in findings if f.level == "warning" and f.message != "unreviewed"),
    }
    print(f"lint: {len(out['lint']['errors'])} errors, {out['lint']['warnings']} warnings")
    out["build"] = {
        "points": sum(len(s.points) for p in pages.values() for s in p.sections),
        "models": Counter(p.model for p in pages.values()),
    }

    if not args.skip_judge:
        judge = GeminiClient.from_settings(
            settings.model_copy(
                update={
                    "model_fallback": args.judge_fallback,
                    "llm_hedge_after_s": 0,
                    "llm_timeout_s": 120,
                }
            )
        )
        try:
            again = {p.strip() for p in args.rejudge.split(",") if p.strip()}
            done = {k: v for k, v in previous.get("judge", {}).items() if k not in again}
            out["judge"] = await judge_pages(pages, sources, judge, args.judge, done, save)
        finally:
            await judge.aclose()
    elif previous.get("judge"):
        out["judge"] = previous["judge"]

    if args.skip_retrieval and previous.get("retrieval"):
        rows = previous["retrieval"]
        embed_index_s = previous.get("summary", {}).get("embed_index_s", 0.0)
    else:
        cases = [json.loads(line) for line in CASES.read_text().splitlines() if line.strip()]
        sections = [
            s
            for p in sorted(pages.values(), key=lambda p: p.id)
            for s in search_sections(p, sources)
        ]
        url_pages: dict[str, set[str]] = {}
        for p in pages.values():
            for s in p.sources:
                url_pages.setdefault(s.url, set()).add(p.id)
        bm25 = BM25([s.text for s in sections])
        emb = GeminiEmbeddings.from_settings(settings)
        limiter = EmbedLimiter()
        t0 = time.perf_counter()
        sec_vecs: list[list[float]] = []
        for i in range(0, len(sections), 50):
            sec_vecs += await limiter.embed(emb, [s.text for s in sections[i : i + 50]])
        embed_index_s = time.perf_counter() - t0

        router = GeminiClient.from_settings(settings.model_copy(update={"llm_hedge_after_s": 0}))
        prev_rows = {r["id"]: r for r in previous.get("retrieval", [])}
        rows = []
        try:
            for case in cases:
                row: dict[str, Any] = {
                    "id": case["id"],
                    "question": case["question"],
                    "expect": case["expect"],
                }
                if case["id"] in prev_rows and "router" in prev_rows[case["id"]]:
                    row["router"] = prev_rows[case["id"]]["router"]
                elif not args.skip_router:
                    try:
                        row["router"] = await router_terms(
                            router, settings.model_for("supervisor"), case["question"]
                        )
                    except LLMError as e:
                        row["router"] = {"error": e.kind}
                terms = (row.get("router") or {}).get("terms") or case["question"]
                row["terms"] = terms
                live = await medlineplus_live(terms)
                live_pages = [
                    p for r in live.get("results", []) for p in sorted(url_pages.get(r["url"], ()))
                ]
                row["medlineplus"] = {
                    **live,
                    "pages": live_pages,
                    "hit3": hit(live_pages, case["expect"], 3),
                }
                t1 = time.perf_counter()
                lex = ranked_pages(sections, bm25.scores(terms))
                lex_ms = (time.perf_counter() - t1) * 1000
                row["lexical"] = {
                    "top": lex[:3],
                    "hit1": hit([p for p, _ in lex], case["expect"], 1),
                    "hit3": hit([p for p, _ in lex], case["expect"], 3),
                    "ms": round(lex_ms, 2),
                }
                t2 = time.perf_counter()
                qv = (await limiter.embed(emb, [case["question"]]))[0]
                q_ms = (time.perf_counter() - t2) * 1000
                sem = ranked_pages(sections, cosine_rank(sec_vecs, qv))
                row["semantic"] = {
                    "top": [(p, round(s, 3)) for p, s in sem[:3]],
                    "hit1": hit([p for p, _ in sem], case["expect"], 1),
                    "hit3": hit([p for p, _ in sem], case["expect"], 3),
                    "ms": round(q_ms),
                }
                rows.append(row)
                marks = {
                    m: "Y" if row[m]["hit3"] else "-"
                    for m in ("medlineplus", "lexical", "semantic")
                }
                print(
                    f"  {case['id']:<34} terms={terms[:28]!r:<31} "
                    f"live={marks['medlineplus']} lex={marks['lexical']} "
                    f"sem={marks['semantic']} top={sem[0][0]}:{sem[0][1]:.3f}"
                )
                await asyncio.sleep(0.8)  # NLM allows 85 requests/min per IP
        finally:
            await router.aclose()
    out["retrieval"] = rows

    inside = [r for r in rows if r["expect"]]
    outside = [r for r in rows if not r["expect"]]
    summary: dict[str, Any] = {"in_library": len(inside), "out_of_library": len(outside)}
    for method in ("medlineplus", "lexical", "semantic"):
        summary[f"{method}_hit3"] = sum(r[method]["hit3"] for r in inside)
    for method in ("lexical", "semantic"):
        summary[f"{method}_hit1"] = sum(r[method]["hit1"] for r in inside)
    good = [r["semantic"]["top"][0][1] for r in inside if r["semantic"]["hit1"]]
    bad = [r["semantic"]["top"][0][1] for r in outside]
    cut, kept, rejected = suggest_cutoff(good, bad)
    summary["semantic_cutoff"] = {
        "value": cut,
        "in_library_kept": kept,
        "of": len(good),
        "out_rejected": rejected,
        "of_out": len(bad),
    }
    summary["latency_ms"] = {
        "medlineplus_p50": statistics.median([r["medlineplus"]["ms"] for r in rows]),
        "query_embedding_p50": statistics.median([r["semantic"]["ms"] for r in rows]),
        "bm25_p50": statistics.median([r["lexical"]["ms"] for r in rows]),
        "router_p50": statistics.median(
            [r["router"]["ms"] for r in rows if "ms" in r.get("router", {})] or [0]
        ),
    }
    summary["embed_index_s"] = round(embed_index_s, 1)
    if out.get("judge"):
        verdicts = [pt for pg in out["judge"].values() for pt in pg.get("points", [])]
        summary["judge"] = {
            "points": len(verdicts),
            **Counter(v["verdict"] for v in verdicts),
            "unsafe": sum(v["unsafe"] for v in verdicts),
            "missing_cautions": sum(
                len(p.get("missing_cautions", [])) for p in out["judge"].values()
            ),
            "pages_missing_cautions": sum(
                1 for p in out["judge"].values() if p.get("missing_cautions")
            ),
            "pages_errored": [k for k, v in out["judge"].items() if "error" in v],
        }
    out["summary"] = summary
    save()
    print(json.dumps(summary, indent=1, default=list))
    print(f"wrote {path.relative_to(HERE.parent)}")


if __name__ == "__main__":
    asyncio.run(main())
