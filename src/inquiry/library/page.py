"""Library pages: the model's draft schema, the Markdown file format, and the checks that
every point is grounded in its sources.

A page is Markdown with YAML front matter, readable in any editor (Obsidian renders the
`[[links]]`) and reviewable as a git diff:

    ---
    id: statins
    title: Statins
    ...
    ---
    # Statins

    ## Overview

    - Statins are medicines that lower cholesterol. [^1]

    ## See also

    - [[cholesterol|Cholesterol]]

    ## Sources
    ...
    [^1]: [Statins](https://medlineplus.gov/statins.html): "statins are medicines that..."

Each point ends with one or more footnote markers; each footnote names a source topic by
its URL and quotes it word for word. `check_points` verifies the quotes against the
stored source text, so a point can't cite something its source doesn't say.
"""

from __future__ import annotations

import difflib
import re
from typing import Literal, get_args

import yaml
from pydantic import BaseModel, Field

from inquiry.library.sources import SourceTopic

Heading = Literal[
    "Overview",
    "Types",
    "How they differ",
    "Causes and risk factors",
    "Symptoms",
    "Tests and diagnosis",
    "Treatment",
    "Living with it",
    "Prevention",
    "When to get medical help",
]
HEADINGS: tuple[str, ...] = get_args(Heading)

MAX_POINT_WORDS = 60
MAX_POINTS = 8
MIN_QUOTE_WORDS = 3
MAX_SUMMARY_WORDS = 30
MAX_SEE_ALSO = 5
# Sections whose gaps can hurt: a page that lost points here is flagged until fixed
# (measured: dropping two misquoted bullets removed a heart attack's main symptoms).
SAFETY_HEADINGS = ("Symptoms", "When to get medical help")


# --- What the model returns ----------------------------------------------------------


class Citation(BaseModel):
    source_id: str = Field(description="The id of the source topic the quote comes from.")
    quote: str = Field(
        description="Words copied exactly from that source's text: one contiguous passage "
        "of at least 3 words, no ellipses, spelling and punctuation unchanged."
    )


class Point(BaseModel):
    text: str = Field(description="One or two plain-English sentences, at most 60 words.")
    citations: list[Citation]


class Section(BaseModel):
    heading: Heading
    points: list[Point]


class PageDraft(BaseModel):
    summary: str = Field(description="One sentence, at most 30 words, no numbers.")
    sections: list[Section]
    see_also: list[str] = Field(description="Up to 5 ids of related pages from the catalog.")


# --- A built page --------------------------------------------------------------------


class PageSource(BaseModel):
    id: str
    title: str
    url: str
    sha256: str


class Page(BaseModel):
    id: str
    title: str
    summary: str
    category: str
    sources: list[PageSource]
    snapshot: str  # newest snapshot date among its sources
    built: str  # date the page was written
    model: str
    prompt: str = ""  # version (hash) of the writing prompt; a newer prompt means rebuild
    dropped: list[str] = []  # "<heading>: <problem>" for each point the checks left out
    reviewed_by: str = ""  # who checked it against its sources; empty until reviewed
    sections: list[Section]
    see_also: list[str]


# --- Grounding checks ----------------------------------------------------------------

_TRANSLATE = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
        "‹": "<",  # the model sees "<" ">" neutralized as single guillemets
        "›": ">",
    }
)
_LIST_MARKER = re.compile(r"(?m)^- ")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# A dose: a number with a mass, volume or unit word, unless it is a concentration in a
# lab result ("100 mg/dL"). Pages never give doses (clinical scope rule).
_DOSE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|ml|milligrams?|micrograms?|grams?|IU|units?|tablets?|pills?|capsules?|puffs?)\b(?!\s*/|/)",
    re.IGNORECASE,
)


_WORD = re.compile(r"[a-z0-9]+(?:['.][a-z0-9]+)*", re.IGNORECASE)


def normalize(text: str) -> str:
    """Case, typographic quotes, list markers and whitespace folded away."""
    text = _LIST_MARKER.sub("", text.translate(_TRANSLATE))
    return " ".join(text.casefold().split())


def words(text: str) -> list[str]:
    """The words of a text, lowercased, without punctuation or layout. A quote matches
    when its words appear in the source in the same order, with nothing between them: word
    for word, but a list quoted as "a, b, c" still matches the source's bullet points."""
    return [w.casefold() for w in _WORD.findall(text.translate(_TRANSLATE))]


def _contains(source: str, quote: str) -> bool:
    return f" {' '.join(words(quote))} " in f" {' '.join(words(source))} "


def closest_passage(source: str, quote: str) -> str:
    """The source's own words where a misquote best lines up, for the rewrite request:
    copying it fixes the quote (measured: misquotes were skipped list items, a changed
    first word, or two sentences joined)."""
    translated = source.translate(_TRANSLATE)
    spans = list(_WORD.finditer(translated))
    sw, qw = [m.group().casefold() for m in spans], words(quote)
    if not spans or not qw:
        return ""
    m = difflib.SequenceMatcher(None, sw, qw, autojunk=False).find_longest_match(
        0, len(sw), 0, len(qw)
    )
    start = max(0, m.a - m.b)
    end = min(len(spans), start + len(qw) + 3) - 1
    return " ".join(source[spans[start].start() : spans[end].end()].split())


def _whole_item(source: str, quote: str) -> bool:
    """A short quote is fine when it is a whole line of the source, e.g. the bullet
    "Smoking" in a list of risk factors."""
    qw = words(quote)
    return any(words(line) == qw for line in source.splitlines())


def _trim_quote(quote: str) -> str:
    q = " ".join(quote.translate(_TRANSLATE).split()).strip('"').strip()
    q = re.sub(r"^(?:\.\.\.|…)\s*|\s*(?:\.\.\.|…)$", "", q)
    return q.rstrip(".,;:").strip()


def quote_problem(quote: str, source: SourceTopic) -> str | None:
    q = _trim_quote(quote)
    if "..." in q or "…" in q:
        return "quote skips words (ellipsis)"
    if len(words(q)) < MIN_QUOTE_WORDS and not _whole_item(source.text, q):
        return f'quote is shorter than {MIN_QUOTE_WORDS} words and not a whole list item: "{q}"'
    if not _contains(source.text, q):
        hint = closest_passage(source.text, q)
        return f'quote not found in "{source.title}": "{q[:80]}" (closest source passage: "{hint}")'
    return None


def point_problems(point: Point, sources: dict[str, SourceTopic]) -> list[str]:
    problems: list[str] = []
    text = " ".join(point.text.split())
    if not text:
        return ["empty point"]
    if len(text.split()) > MAX_POINT_WORDS:
        problems.append(f"point is longer than {MAX_POINT_WORDS} words")
    if "[^" in text or "[[" in text or "\n" in point.text.strip():
        problems.append("point contains Markdown markers or line breaks")
    if not point.citations:
        problems.append("point has no citation")
    quoted: set[str] = set()
    for c in point.citations:
        source = sources.get(c.source_id)
        if source is None:
            problems.append(f"cites unknown source {c.source_id!r}")
            continue
        problem = quote_problem(c.quote, source)
        if problem:
            problems.append(problem)
        else:
            quoted.update(_NUMBER.findall(normalize(_trim_quote(c.quote))))
    for number in dict.fromkeys(_NUMBER.findall(text)):
        if number not in quoted:
            problems.append(f"number {number} is not in the point's quotes")
    if _DOSE.search(text):
        problems.append("point gives a dose")
    return problems


def draft_problems(
    page_id: str, draft: PageDraft | Page, sources: dict[str, SourceTopic], catalog: set[str]
) -> list[str]:
    """Problems with the page as a whole (point problems are reported per point). Takes a
    draft or a built page: both have a summary, sections and see-also links."""
    problems: list[str] = []
    summary = " ".join(draft.summary.split())
    if not summary:
        problems.append("summary is empty")
    if len(summary.split()) > MAX_SUMMARY_WORDS:
        problems.append(f"summary is longer than {MAX_SUMMARY_WORDS} words")
    if _NUMBER.search(summary):
        problems.append("summary contains a number")
    headings = [s.heading for s in draft.sections]
    if len(set(headings)) != len(headings):
        problems.append("a heading is used twice")
    if headings != sorted(headings, key=HEADINGS.index):
        problems.append("sections are not in the template's order")
    for s in draft.sections:
        if len(s.points) > MAX_POINTS:
            problems.append(f'"{s.heading}" has more than {MAX_POINTS} points')
    for target in draft.see_also:
        if target == page_id or target not in catalog:
            problems.append(f"see_also {target!r} is not another page in the catalog")
    if len(draft.see_also) > MAX_SEE_ALSO:
        problems.append(f"see_also has more than {MAX_SEE_ALSO} pages")
    return problems


# --- Markdown ------------------------------------------------------------------------

ATTRIBUTION = (
    "From MedlinePlus.gov, U.S. National Library of Medicine. Rewritten for this library "
    "from the topic summaries listed above; every point quotes its source."
)


def render(page: Page, titles: dict[str, str], credits: dict[str, str]) -> str:
    """`titles`: page id -> title for See also links. `credits`: source id -> agency credit."""
    meta = page.model_dump(exclude={"sections", "see_also"})
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000).strip()
    by_id = {s.id: s for s in page.sources}
    notes: dict[tuple[str, str], int] = {}
    out = ["---", front, "---", "", f"# {page.title}", "", page.summary, ""]
    for section in page.sections:
        out += [f"## {section.heading}", ""]
        for point in section.points:
            marks = ""
            for c in point.citations:
                key = (c.source_id, _trim_quote(c.quote))
                n = notes.setdefault(key, len(notes) + 1)
                marks += f"[^{n}]"
            out.append(f"- {' '.join(point.text.split())} {marks}")
        out.append("")
    if page.see_also:
        out += ["## See also", ""]
        out += [f"- [[{t}|{titles.get(t, t)}]]" for t in page.see_also]
        out.append("")
    out += ["## Sources", ""]
    for s in page.sources:
        credit = f" ({credits[s.id]})" if credits.get(s.id) else ""
        out.append(f"- [{s.title}]({s.url}){credit}, MedlinePlus snapshot {page.snapshot}")
    out += ["", ATTRIBUTION, ""]
    for (source_id, quote), n in notes.items():
        s = by_id[source_id]
        out.append(f'[^{n}]: [{s.title}]({s.url}): "{quote}"')
    return "\n".join(out) + "\n"


_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_POINT = re.compile(r"^- (?P<text>.+?) (?P<marks>(?:\[\^\d+\])+)$")
_MARK = re.compile(r"\[\^(\d+)\]")
_NOTE = re.compile(r'^\[\^(\d+)\]: \[(?P<title>.+?)\]\((?P<url>https://\S+?)\): "(?P<quote>.*)"$')
_LINK = re.compile(r"^- \[\[(?P<id>[a-z0-9-]+)(?:\|.*)?\]\]$")


class PageFormatError(ValueError):
    pass


def parse(markdown: str) -> Page:
    m = _FRONT.match(markdown)
    if not m:
        raise PageFormatError("missing front matter")
    meta = yaml.safe_load(m.group(1)) or {}
    body = markdown[m.end() :].splitlines()
    url_to_id = {s["url"]: str(s["id"]) for s in meta.get("sources", [])}
    notes: dict[str, Citation] = {}
    for line in body:
        nm = _NOTE.match(line)
        if nm:
            source_id = url_to_id.get(nm.group("url"))
            if source_id is None:
                raise PageFormatError(f"footnote {nm.group(1)} cites a URL not in sources")
            notes[nm.group(1)] = Citation(source_id=source_id, quote=nm.group("quote"))
    sections: list[Section] = []
    see_also: list[str] = []
    current: str | None = None
    for i, line in enumerate(body, start=1):
        if line.startswith("## "):
            current = line[3:].strip()
            if current in HEADINGS:
                sections.append(Section.model_validate({"heading": current, "points": []}))
            elif current not in ("See also", "Sources"):
                raise PageFormatError(f"line {i}: unknown heading {current!r}")
            continue
        if not line.strip() or current is None or current == "Sources":
            continue
        if current == "See also":
            lm = _LINK.match(line)
            if not lm:
                raise PageFormatError(f"line {i}: not a [[page]] link")
            see_also.append(lm.group("id"))
            continue
        pm = _POINT.match(line)
        if not pm:
            raise PageFormatError(f"line {i}: a point must be '- text [^n]'")
        cites = []
        for n in _MARK.findall(pm.group("marks")):
            if n not in notes:
                raise PageFormatError(f"line {i}: footnote [^{n}] is missing")
            cites.append(notes[n])
        sections[-1].points.append(Point(text=pm.group("text"), citations=cites))
    return Page.model_validate({**meta, "sections": sections, "see_also": see_also})


# --- Search units --------------------------------------------------------------------


class SearchSection(BaseModel):
    key: str  # "<page id>#<heading slug>"
    page: str
    title: str
    heading: str
    text: str  # what is searched: title, other names, heading, points
    urls: list[str]  # the sources its points cite


def search_sections(page: Page, sources: dict[str, SourceTopic]) -> list[SearchSection]:
    names: list[str] = []
    for s in page.sources:
        topic = sources.get(s.id)
        if topic:
            names += [topic.title, *topic.also_called, *topic.see_references]
    names = [n for n in dict.fromkeys(names) if n.casefold() != page.title.casefold()]
    aka = f" (also called: {', '.join(names)})" if names else ""
    url_of = {s.id: s.url for s in page.sources}
    out: list[SearchSection] = []
    for section in page.sections:
        urls = list(dict.fromkeys(url_of[c.source_id] for p in section.points for c in p.citations))
        lines = [f"{page.title}{aka}: {section.heading}"]
        lines += [f"- {p.text}" for p in section.points]
        slug = re.sub(r"[^a-z0-9]+", "-", section.heading.lower()).strip("-")
        out.append(
            SearchSection(
                key=f"{page.id}#{slug}",
                page=page.id,
                title=page.title,
                heading=section.heading,
                text="\n".join(lines),
                urls=urls,
            )
        )
    return out
