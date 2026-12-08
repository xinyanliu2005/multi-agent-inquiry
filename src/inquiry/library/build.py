"""Ingest: write or rewrite a library page from its MedlinePlus sources.

One structured model call drafts the page; code then checks every point (quotes found
word for word in the cited source, numbers present in those quotes, no doses). A draft with
problems gets one rewrite with the problems listed (two when a safety section would lose
points); whatever still fails is dropped point by point, never kept, and recorded on the
page so lint flags a safety section with gaps. Pages are written offline and reviewed
before use: nothing here runs during a patient's conversation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from inquiry import prompts
from inquiry.config import ThinkingLevel
from inquiry.library.page import (
    HEADINGS,
    MAX_POINTS,
    MAX_SEE_ALSO,
    SAFETY_HEADINGS,
    Page,
    PageDraft,
    PageSource,
    Section,
    draft_problems,
    point_problems,
    render,
)
from inquiry.library.sources import PlanPage, SourceTopic
from inquiry.llm.client import LLMClient

PROMPT = prompts.load("library_page", with_safety=False)
PROMPT_VERSION = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


def _data(value: object) -> str:
    """JSON for a tagged part, with angle brackets neutralized (the data can't close our
    tags); `page.normalize` maps them back when quotes are checked."""
    return json.dumps(value, ensure_ascii=False).replace("<", "‹").replace(">", "›")


def request(
    plan: PlanPage,
    sources: dict[str, SourceTopic],
    catalog: dict[str, str],
    previous: PageDraft | None = None,
    problems: list[str] | None = None,
) -> list[dict[str, object]]:
    others = [{"id": i, "title": t} for i, t in catalog.items() if i != plan.id]
    parts = [
        f'<page id="{plan.id}" title="{plan.title}"></page>',
        f"<catalog>{_data(others)}</catalog>",
        "<sources>"
        + _data(
            [
                {
                    "id": s.id,
                    "title": sources[s.id].title,
                    "also_called": sources[s.id].also_called,
                    "text": sources[s.id].text,
                }
                for s in plan.sources
            ]
        )
        + "</sources>",
    ]
    if previous is not None and problems:
        parts.append(f"<previous_draft>{_data(previous.model_dump())}</previous_draft>")
        parts.append(
            "<problems>\n" + "\n".join(f"- {p}" for p in problems) + "\n</problems>\n"
            "Rewrite the page and fix every problem: copy each quote exactly from its "
            "source's text, or leave the point out."
        )
    return [{"role": "user", "parts": [{"text": "\n\n".join(parts)}]}]


def all_problems(
    plan: PlanPage, draft: PageDraft, sources: dict[str, SourceTopic], catalog: dict[str, str]
) -> list[str]:
    found = draft_problems(plan.id, draft, sources, set(catalog))
    for section in draft.sections:
        for n, point in enumerate(section.points, start=1):
            found += [f"{section.heading} point {n}: {p}" for p in point_problems(point, sources)]
    return found


@dataclass
class Outcome:
    page: Page | None
    attempts: int
    points: int = 0  # kept
    dropped: list[str] = field(default_factory=list)  # problems of the points left out
    error: str = ""


def salvage(
    plan: PlanPage, draft: PageDraft, sources: dict[str, SourceTopic], catalog: dict[str, str]
) -> tuple[PageDraft, list[str]]:
    """Keep only what passes: drop failing points and empty sections, merge repeated
    headings, put sections in template order, keep see-also links to real pages."""
    dropped: list[str] = []
    merged: dict[str, Section] = {}
    for section in draft.sections:
        keep = []
        for point in section.points:
            problems = point_problems(point, sources)
            if problems:
                dropped += [f"{section.heading}: {p}" for p in problems]
            else:
                keep.append(point)
        if section.heading in merged:
            merged[section.heading].points += keep
        elif keep:
            merged[section.heading] = Section(heading=section.heading, points=keep)
    sections = sorted(merged.values(), key=lambda s: HEADINGS.index(s.heading))
    for s in sections:
        if len(s.points) > MAX_POINTS:
            dropped += [f"{s.heading}: more than {MAX_POINTS} points"] * (
                len(s.points) - MAX_POINTS
            )
            s.points = s.points[:MAX_POINTS]
    see_also = [t for t in dict.fromkeys(draft.see_also) if t in catalog and t != plan.id]
    return (
        PageDraft(summary=draft.summary, sections=sections, see_also=see_also[:MAX_SEE_ALSO]),
        dropped,
    )


async def build_page(
    llm: LLMClient,
    *,
    model: str,
    thinking: ThinkingLevel,
    plan: PlanPage,
    sources: dict[str, SourceTopic],
    catalog: dict[str, str],
    today: str,
    max_output_tokens: int,
    answered_by: list[str] | None = None,
) -> Outcome:
    """`answered_by`, when given, holds the model that actually answered (fallback chain)."""
    mine = {s.id: sources[s.id] for s in plan.sources}
    contents = request(plan, mine, catalog)
    draft: PageDraft | None = None
    attempts = 0
    for attempt in (1, 2, 3):
        attempts = attempt
        draft = await llm.generate_json(
            label="library_page",
            model=model,
            system=PROMPT,
            contents=contents,
            schema=PageDraft,
            thinking=thinking,
            max_output_tokens=max_output_tokens,
        )
        problems = all_problems(plan, draft, mine, catalog)
        if not problems:
            break
        # A third try only when a safety section would otherwise lose points.
        if attempt == 2 and not any(p.startswith(SAFETY_HEADINGS) for p in problems):
            break
        if attempt == 3:
            break
        contents = request(plan, mine, catalog, previous=draft, problems=problems)
    assert draft is not None
    final, dropped = salvage(plan, draft, mine, catalog)
    blocking = [
        p for p in draft_problems(plan.id, final, mine, set(catalog)) if p.startswith("summary")
    ]
    if blocking or not final.sections:
        return Outcome(
            page=None,
            attempts=attempts,
            dropped=dropped,
            error="; ".join(blocking) or "no point survived the checks",
        )
    first = mine[plan.sources[0].id]
    page = Page(
        id=plan.id,
        title=plan.title,
        summary=" ".join(final.summary.split()),
        category=first.groups[0] if first.groups else "Other",
        sources=[
            PageSource(
                id=s.id, title=mine[s.id].title, url=mine[s.id].url, sha256=mine[s.id].sha256
            )
            for s in plan.sources
        ],
        snapshot=max(mine[s.id].snapshot for s in plan.sources),
        built=today,
        model=(answered_by[-1] if answered_by else model),
        prompt=PROMPT_VERSION,
        dropped=[d[:200] for d in dropped],
        sections=final.sections,
        see_also=final.see_also,
    )
    return Outcome(
        page=page,
        attempts=attempts,
        points=sum(len(s.points) for s in final.sections),
        dropped=dropped,
    )


def write_page(
    wiki: Path, page: Page, titles: dict[str, str], sources: dict[str, SourceTopic]
) -> Path:
    credits = {s.id: sources[s.id].credit for s in page.sources if s.id in sources}
    path = wiki / f"{page.id}.md"
    path.write_text(render(page, titles, credits), encoding="utf-8")
    return path


def render_index(pages: list[Page]) -> str:
    """The catalog: every page with a link and its one-line summary, grouped by the first
    source's MedlinePlus group. Regenerated after each build; lint checks it is current."""
    lines = [
        "# Health library index",
        "",
        "Pages written from MedlinePlus health topic summaries (U.S. National Library of "
        "Medicine). Every point quotes its source. Pages marked *unreviewed* have not been "
        "checked by a clinician yet. Rules: `knowledge/SCHEMA.md`.",
        "",
    ]
    groups: dict[str, list[Page]] = {}
    for p in pages:
        groups.setdefault(p.category, []).append(p)
    for category in sorted(groups):
        lines += [f"## {category}", ""]
        for p in sorted(groups[category], key=lambda p: p.title.lower()):
            flag = "" if p.reviewed_by else " *(unreviewed)*"
            lines.append(f"- [[{p.id}|{p.title}]]: {p.summary}{flag}")
        lines.append("")
    return "\n".join(lines)


def append_log(log_path: Path, line: str) -> None:
    """log.md is append-only: one line per snapshot or build, newest last."""
    if not log_path.exists():
        log_path.write_text(
            "# Health library log\n\nAppend-only: one line per snapshot or page build.\n\n",
            encoding="utf-8",
        )
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line.rstrip() + "\n")
