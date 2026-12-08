"""Health library command line (offline; never part of a patient's turn).

    uv run python -m inquiry.library snapshot [--xml FILE]   # MedlinePlus -> knowledge/sources
    uv run python -m inquiry.library build [PAGE ...] [--all]  # missing, stale, older prompt
    uv run python -m inquiry.library lint                     # checks (also run by pytest)
    uv run python -m inquiry.library index                    # rewrite knowledge/wiki/index.md

`snapshot` downloads NLM's newest health-topics file unless --xml names a local copy.
`build` calls the model (MODEL_LIBRARY / THINKING_LIBRARY, or --model / --thinking) once
or twice per page; free-tier data rules don't apply because the sources are public.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from datetime import date, datetime
from pathlib import Path

import httpx

from inquiry.config import ThinkingLevel, get_settings
from inquiry.library.build import (
    PROMPT_VERSION,
    append_log,
    build_page,
    render_index,
    write_page,
)
from inquiry.library.lint import lint, load_pages, stale_sources
from inquiry.library.sources import (
    USER_AGENT,
    PlanPage,
    download_latest,
    load_plan,
    load_sources,
    parse_snapshot,
    write_sources,
)
from inquiry.llm.client import GeminiClient, LLMError

ROOT = Path(__file__).resolve().parents[3] / "knowledge"
PLAN = ROOT / "topics.json"
SOURCES = ROOT / "sources" / "medlineplus"
WIKI = ROOT / "wiki"
LOG = WIKI / "log.md"


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def cmd_snapshot(xml_file: str | None) -> int:
    plan = load_plan(PLAN)
    wanted = {s.id for p in plan for s in p.sources}
    if xml_file:
        data = Path(xml_file).read_bytes()
    else:
        with httpx.Client(timeout=60, headers={"User-Agent": USER_AGENT}) as client:
            data = download_latest(client)
    snapshot, topics = parse_snapshot(data, wanted)
    missing = sorted(wanted - set(topics))
    for p in plan:
        for s in p.sources:
            if s.id in topics and topics[s.id].title != s.title:
                print(
                    f"note: topic {s.id} is now titled {topics[s.id].title!r} (plan: {s.title!r})"
                )
    changes = write_sources(SOURCES, topics)
    counts = {k: sum(1 for v in changes.values() if v == k) for k in ("new", "changed", "same")}
    summary = f"{counts['new']} new, {counts['changed']} changed, {counts['same']} same"
    print(f"snapshot {snapshot}: {summary}")
    for tid, change in changes.items():
        if change == "changed":
            print(f"  changed: {tid} {topics[tid].title}")
    if missing:
        print(f"error: not in this snapshot (removed or renumbered): {', '.join(missing)}")
    WIKI.mkdir(parents=True, exist_ok=True)
    append_log(
        LOG,
        f"- {_now()} snapshot {snapshot}: {summary}"
        + (f"; missing {', '.join(missing)}" if missing else ""),
    )
    return 1 if missing else 0


class _LastModel:
    """Usage recorder that remembers which model was asked last (the one that answered,
    with hedging off), so a page records its real author after a fallback."""

    def __init__(self) -> None:
        self.models: list[str] = []

    def request(self, model: str) -> None:
        self.models.append(model)

    def limited(self, model: str, **_: object) -> None:
        pass


async def cmd_build(
    names: list[str],
    every: bool,
    model: str | None,
    thinking: str | None,
    passes: int = 3,
    pause_s: float = 120,
) -> int:
    base = get_settings()
    if not base.llm_configured:
        print("error: GEMINI_API_KEY is not set")
        return 2
    # Hedging would start a second model on every long page; one model at a time here.
    settings = base.model_copy(update={"llm_hedge_after_s": 0, "llm_timeout_s": 120})
    plan = load_plan(PLAN)
    sources = load_sources(SOURCES)
    existing, _ = load_pages(WIKI)
    catalog = {p.id: p.title for p in plan}
    unknown = [n for n in names if n not in catalog]
    if unknown:
        print(f"error: not in the plan: {', '.join(unknown)}")
        return 2

    def due(pid: str) -> bool:
        page = existing.get(pid)
        return (
            every
            or page is None
            or page.prompt != PROMPT_VERSION
            or bool(stale_sources(page, sources))
        )

    todo = [p for p in plan if (p.id in names) or (not names and due(p.id))]
    missing = [s.id for p in todo for s in p.sources if s.id not in sources]
    if missing:
        print(f"error: run `snapshot` first; missing sources {', '.join(missing)}")
        return 2
    use_model = model or settings.model_for("library")
    use_thinking: ThinkingLevel = thinking or settings.thinking_for("library")  # type: ignore[assignment]
    llm = GeminiClient.from_settings(settings)
    recorder = _LastModel()
    llm.attach_usage(recorder)
    today = date.today().isoformat()
    WIKI.mkdir(parents=True, exist_ok=True)

    async def one(plan_page: PlanPage, label: str) -> bool:
        recorder.models.clear()
        try:
            outcome = await build_page(
                llm,
                model=use_model,
                thinking=use_thinking,
                plan=plan_page,
                sources=sources,
                catalog=catalog,
                today=today,
                max_output_tokens=settings.llm_max_output_tokens,
                answered_by=recorder.models,
            )
        except LLMError as e:
            print(f"{label} {plan_page.id}: model error ({e.kind})")
            append_log(LOG, f"- {_now()} build {plan_page.id}: failed, model error ({e.kind})")
            return False
        if outcome.page is None:
            print(f"{label} {plan_page.id}: not written: {outcome.error}")
            append_log(LOG, f"- {_now()} build {plan_page.id}: failed, {outcome.error}")
            return False
        write_page(WIKI, outcome.page, catalog, sources)
        print(
            f"{label} {plan_page.id}: {outcome.points} points, {len(outcome.dropped)} dropped, "
            f"{outcome.attempts} call(s), {outcome.page.model}"
        )
        append_log(
            LOG,
            f"- {_now()} build {plan_page.id}: {outcome.points} points, "
            f"{len(outcome.dropped)} dropped, {outcome.attempts} call(s), "
            f"{outcome.page.model} ({use_thinking})",
        )
        for d in outcome.dropped:  # what a reviewer should know is missing
            print(f"    dropped: {d}")
            append_log(LOG, f"    - dropped {d[:160]}")
        return True

    # Free-tier models go down for minutes at a time (measured 2026-12-08: 26 of 36 pages
    # failed in one run), so pages that fail get later passes after a pause.
    failed = todo
    try:
        for n in range(1, passes + 1):
            if n > 1:
                print(f"pass {n}: retrying {len(failed)} page(s) in {pause_s:.0f} s")
                await asyncio.sleep(pause_s)
            queue, failed = failed, []
            for i, plan_page in enumerate(queue, start=1):
                if not await one(plan_page, f"[{i}/{len(queue)}]"):
                    failed.append(plan_page)
            if not failed:
                break
    finally:
        await llm.aclose()
    cmd_index()
    if failed:
        print(f"not built: {', '.join(p.id for p in failed)}")
    return 1 if failed else 0


def cmd_index() -> int:
    pages, _ = load_pages(WIKI)
    (WIKI / "index.md").write_text(
        render_index(sorted(pages.values(), key=lambda p: p.id)), encoding="utf-8"
    )
    return 0


def cmd_lint() -> int:
    findings = lint(WIKI, load_sources(SOURCES), load_plan(PLAN))
    errors = [f for f in findings if f.level == "error"]
    unreviewed = [f for f in findings if f.message == "unreviewed"]
    for f in findings:
        if f.message != "unreviewed":
            print(f)
    print(
        f"{len(errors)} error(s), {len(findings) - len(errors) - len(unreviewed)} warning(s), "
        f"{len(unreviewed)} page(s) unreviewed"
    )
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m inquiry.library")
    sub = parser.add_subparsers(dest="command", required=True)
    snap = sub.add_parser("snapshot", help="refresh knowledge/sources from MedlinePlus")
    snap.add_argument("--xml", help="a downloaded mplus_topics_*.xml instead of fetching")
    build = sub.add_parser("build", help="write pages that are missing, stale, or named")
    build.add_argument("pages", nargs="*")
    build.add_argument("--all", action="store_true", help="rebuild every page")
    build.add_argument("--model")
    build.add_argument("--thinking", choices=["low", "medium", "high"])
    build.add_argument("--passes", type=int, default=3, help="retry failed pages this often")
    build.add_argument("--pause", type=float, default=120, help="seconds between passes")
    sub.add_parser("lint", help="check pages against their sources")
    sub.add_parser("index", help="rewrite index.md")
    args = parser.parse_args(argv)
    if args.command == "snapshot":
        return cmd_snapshot(args.xml)
    if args.command == "build":
        return asyncio.run(
            cmd_build(args.pages, args.all, args.model, args.thinking, args.passes, args.pause)
        )
    if args.command == "index":
        return cmd_index()
    return cmd_lint()


if __name__ == "__main__":
    sys.exit(main())
