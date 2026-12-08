"""Lint: the library's health check, deterministic and offline (it runs in the test suite).

Errors (fail CI): a page that doesn't parse, a quote no longer found in its source, a
number not in its quotes, a dose, a link to a missing page, a source missing from the
snapshot, an index that doesn't match the pages.
Warnings: a page whose source changed since it was built (stale: rebuild it; until then
the app should search MedlinePlus live instead), plan pages not built yet, pages no other
page links to, unreviewed pages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from inquiry.library.build import PROMPT_VERSION, render_index
from inquiry.library.page import (
    SAFETY_HEADINGS,
    Page,
    PageFormatError,
    draft_problems,
    parse,
    point_problems,
)
from inquiry.library.sources import PlanPage, SourceTopic

SPECIAL = {"index", "log"}


@dataclass
class Finding:
    level: Literal["error", "warning"]
    page: str
    message: str

    def __str__(self) -> str:
        return f"{self.level}: {self.page}: {self.message}"


def load_pages(wiki: Path) -> tuple[dict[str, Page], list[Finding]]:
    pages: dict[str, Page] = {}
    findings: list[Finding] = []
    for path in sorted(wiki.glob("*.md")):
        if path.stem in SPECIAL:
            continue
        try:
            page = parse(path.read_text(encoding="utf-8"))
        except (PageFormatError, ValueError) as e:
            findings.append(Finding("error", path.stem, f"doesn't parse: {e}"))
            continue
        if page.id != path.stem:
            findings.append(Finding("error", path.stem, f"front matter id is {page.id!r}"))
        pages[page.id] = page
    return pages, findings


def stale_sources(page: Page, sources: dict[str, SourceTopic]) -> list[str]:
    return [s.title for s in page.sources if s.id in sources and sources[s.id].sha256 != s.sha256]


def lint(wiki: Path, sources: dict[str, SourceTopic], plan: list[PlanPage]) -> list[Finding]:
    pages, findings = load_pages(wiki)
    planned = {p.id for p in plan}
    inbound: dict[str, int] = dict.fromkeys(pages, 0)
    for page in pages.values():
        pid = page.id
        if pid not in planned:
            findings.append(Finding("warning", pid, "not in knowledge/topics.json"))
        missing = [s.title for s in page.sources if s.id not in sources]
        if missing:
            findings.append(
                Finding("error", pid, f"source no longer in the snapshot: {', '.join(missing)}")
            )
        stale = stale_sources(page, sources)
        if stale:
            findings.append(
                Finding("warning", pid, f"stale: source changed since built: {', '.join(stale)}")
            )
        if page.prompt != PROMPT_VERSION:
            findings.append(Finding("warning", pid, "written with an older prompt (rebuild)"))
        mine = {s.id: sources[s.id] for s in page.sources if s.id in sources}
        for section in page.sections:
            for n, point in enumerate(section.points, start=1):
                for problem in point_problems(point, mine):
                    if stale and problem.startswith("quote not found"):
                        continue  # covered by the stale warning; a rebuild fixes both
                    findings.append(
                        Finding("error", pid, f"{section.heading} point {n}: {problem}")
                    )
        for problem in draft_problems(pid, page, mine, set(pages)):
            findings.append(Finding("error", pid, problem))
        for target in page.see_also:
            if target in inbound:
                inbound[target] += 1
        unsafe_gaps = [d for d in page.dropped if d.startswith(SAFETY_HEADINGS)]
        if unsafe_gaps:
            findings.append(
                Finding(
                    "warning",
                    pid,
                    f"{len(unsafe_gaps)} point(s) dropped from a safety section "
                    f"({', '.join(sorted({d.split(':')[0] for d in unsafe_gaps}))}): "
                    "rebuild, or fix by hand, before use",
                )
            )
        if not page.reviewed_by:
            findings.append(Finding("warning", pid, "unreviewed"))
    for pid in sorted(planned - set(pages)):
        findings.append(Finding("warning", pid, "planned but not built"))
    for pid, n in sorted(inbound.items()):
        if n == 0:
            findings.append(Finding("warning", pid, "no other page links here"))
    index = wiki / "index.md"
    expected = render_index(sorted(pages.values(), key=lambda p: p.id))
    if pages and (not index.exists() or index.read_text(encoding="utf-8") != expected):
        findings.append(
            Finding("error", "index", "out of date (run `python -m inquiry.library index`)")
        )
    return findings
