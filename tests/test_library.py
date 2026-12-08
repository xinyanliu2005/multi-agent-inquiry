"""Health library (trial): snapshot parsing, grounding checks, build with a scripted model,
the Markdown round trip, and lint over the committed pages. No network."""

from __future__ import annotations

import html
import io
import json
import zipfile
from pathlib import Path
from typing import Any

import pytest

from inquiry.library import build as lib_build
from inquiry.library.build import PROMPT_VERSION, build_page, render_index, salvage, write_page
from inquiry.library.lint import lint
from inquiry.library.page import (
    Citation,
    Page,
    PageDraft,
    PageFormatError,
    Point,
    Section,
    parse,
    point_problems,
    quote_problem,
    render,
    search_sections,
)
from inquiry.library.sources import (
    PlanPage,
    PlanSource,
    SourceTopic,
    latest_zip_url,
    load_plan,
    load_sources,
    parse_snapshot,
    unzip_xml,
    write_sources,
)
from inquiry.llm.client import LLMError

ROOT = Path(__file__).resolve().parents[1] / "knowledge"

STATINS_HTML = (
    "<p>Statins are the most common medicines used to treat high cholesterol. "
    "Muscle damage with statins is rare.</p><ul><li>Take your statin as prescribed.</li>"
    "<li>Grapefruit affects how your liver breaks down some statins.</li></ul>"
    "<p>An LDL level of 100 mg/dL or less is the goal for many people.</p>"
    '<p class="">NIH: National Heart, Lung, and Blood Institute</p>'
)
CHOLESTEROL_HTML = (
    "<p>Cholesterol is a waxy, fat-like substance that's found in all the cells in your "
    "body.</p><p>Centers for Disease Control and Prevention</p>"
)


def _topic_xml(tid: str, title: str, slug: str, language: str, summary: str, extra: str) -> str:
    return (
        f'<health-topic title="{title}" url="https://medlineplus.gov/{slug}.html" id="{tid}" '
        f'language="{language}" date-created="01/01/2015">\n'
        f"<full-summary>{html.escape(summary, quote=False)}</full-summary>\n"
        f"{extra}</health-topic>\n"
    )


XML = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<health-topics total="3" date-generated="12/05/2026 02:30:06">\n'
    + _topic_xml(
        "4909",
        "Statins",
        "statins",
        "English",
        STATINS_HTML,
        "<also-called>HMG-CoA reductase inhibitors</also-called>\n"
        '<group url="https://medlineplus.gov/drugtherapy.html" id="36">Drug Therapy</group>\n'
        '<related-topic url="https://medlineplus.gov/cholesterol.html" id="26">Cholesterol'
        "</related-topic>\n<see-reference>Cholesterol drugs</see-reference>\n"
        '<site title="copyrighted monograph" url="https://medlineplus.gov/druginfo/a1.html"/>\n',
    )
    + _topic_xml(
        "26",
        "Cholesterol",
        "cholesterol",
        "English",
        CHOLESTEROL_HTML,
        '<group url="https://medlineplus.gov/heart.html" id="9">Heart and Circulation</group>\n',
    )
    + _topic_xml("4910", "Estatinas", "spanish/statins", "Spanish", "<p>Son medicinas.</p>", "")
    + "</health-topics>\n"
).encode()


def topics() -> dict[str, SourceTopic]:
    return parse_snapshot(XML, {"4909", "26", "4910"})[1]


PLAN = [
    PlanPage(id="statins", title="Statins", why="test", sources=[PlanSource("4909", "Statins")]),
    PlanPage(
        id="cholesterol", title="Cholesterol", why="test", sources=[PlanSource("26", "Cholesterol")]
    ),
]
CATALOG = {"statins": "Statins", "cholesterol": "Cholesterol"}


def point(text: str, *quotes: str, source: str = "4909") -> Point:
    return Point(text=text, citations=[Citation(source_id=source, quote=q) for q in quotes])


# --- Sources -------------------------------------------------------------------------


def test_snapshot_keeps_english_summaries_as_text_and_splits_off_the_credit() -> None:
    snapshot, found = parse_snapshot(XML, {"4909", "26", "4910"})
    assert snapshot == "2026-12-05"
    assert set(found) == {"4909", "26"}  # the Spanish topic is skipped
    statins = found["4909"]
    assert statins.text.splitlines() == [
        "Statins are the most common medicines used to treat high cholesterol. "
        "Muscle damage with statins is rare.",
        "- Take your statin as prescribed.",
        "- Grapefruit affects how your liver breaks down some statins.",
        "An LDL level of 100 mg/dL or less is the goal for many people.",
    ]
    assert statins.credit == "NIH: National Heart, Lung, and Blood Institute"
    assert found["26"].credit == "Centers for Disease Control and Prevention"
    assert statins.also_called == ["HMG-CoA reductase inhibitors"]
    assert statins.related[0].id == "26" and statins.groups == ["Drug Therapy"]
    assert "druginfo" not in statins.model_dump_json()  # copyrighted "site" links aren't kept


def test_write_sources_reports_new_changed_and_same(tmp_path: Path) -> None:
    found = topics()
    assert write_sources(tmp_path, found) == {"26": "new", "4909": "new"}
    assert write_sources(tmp_path, found) == {"26": "same", "4909": "same"}
    edited = found["26"].model_copy(
        update={"text": "Changed.", "sha256": "x", "snapshot": "2026-12-09"}
    )
    assert write_sources(tmp_path, {**found, "26": edited}) == {"26": "changed", "4909": "same"}
    assert load_sources(tmp_path)["26"].text == "Changed."


def test_download_helpers_pick_the_newest_archive_and_one_xml() -> None:
    html = (
        '<a href="https://medlineplus.gov/xml/mplus_topics_compressed_2026-12-01.zip">a</a>'
        '<a href="https://medlineplus.gov/xml/mplus_topics_compressed_2026-12-05.zip">b</a>'
        '<a href="https://medlineplus.gov/xml/mplus_topics_2026-12-06.xml">c</a>'
    )
    assert latest_zip_url(html) == (
        "2026-12-05",
        "https://medlineplus.gov/xml/mplus_topics_compressed_2026-12-05.zip",
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("mplus_topics_2026-12-05.xml", XML)
    assert unzip_xml(buf.getvalue()) == XML
    with pytest.raises(ValueError):
        latest_zip_url("<html>nothing</html>")


def test_plan_rejects_duplicate_or_badly_named_pages(tmp_path: Path) -> None:
    path = tmp_path / "topics.json"
    page = {"id": "a", "title": "A", "sources": [{"id": "1", "title": "A"}]}
    path.write_text(json.dumps({"pages": [page, page]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_plan(path)
    path.write_text(json.dumps({"pages": [{**page, "id": "Bad Id"}]}))
    with pytest.raises(ValueError, match="lowercase"):
        load_plan(path)


# --- Grounding checks ----------------------------------------------------------------


def test_quotes_must_be_word_for_word_from_the_cited_source() -> None:
    s = topics()["4909"]
    assert quote_problem("statins are the most COMMON medicines used", s) is None  # case
    assert quote_problem("“Take your statin as prescribed.”", s) is None  # quote marks
    assert quote_problem("used to treat high cholesterol. Muscle damage", s) is None
    # a bullet list quoted with commas is still the same words in the same order
    assert quote_problem("prescribed, Grapefruit affects how your liver", s) is None
    assert "not found" in (quote_problem("prescribed, affects how your liver", s) or "")
    assert "not found" in (quote_problem("statins are the safest medicines", s) or "")
    assert "ellipsis" in (quote_problem("Statins are ... high cholesterol", s) or "")
    assert "shorter" in (quote_problem("Statins are", s) or "")
    # ...unless the short quote is a whole bullet of the source
    s2 = s.model_copy(update={"text": "Risk factors include:\n- Smoking\n- High blood pressure"})
    assert quote_problem("Smoking", s2) is None
    # a misquote's problem carries the source's own words, so the rewrite can copy them
    problem = quote_problem(
        "This drug is the most common medicine used to treat high cholesterol", s
    )
    assert problem is not None
    assert (
        'closest source passage: "Statins are the most common medicines used to treat high'
        in problem
    )
    # the agency credit was split off, so it can't be quoted as a fact
    assert "not found" in (quote_problem("National Heart, Lung, and Blood Institute", s) or "")


def test_points_need_citations_their_numbers_in_quotes_and_no_doses() -> None:
    src = topics()
    ok = point("An LDL of 100 mg/dL or less is a common goal.", "An LDL level of 100 mg/dL or less")
    assert point_problems(ok, src) == []  # a lab unit is not a dose
    assert "no citation" in point_problems(Point(text="Statins help.", citations=[]), src)[0]
    wrong_number = point("An LDL of 70 is a common goal.", "An LDL level of 100 mg/dL or less")
    assert point_problems(wrong_number, src) == ["number 70 is not in the point's quotes"]
    dose = point(
        "Take 20 mg of your statin.", "Take your statin as prescribed", "An LDL level of 100 mg/dL"
    )
    problems = point_problems(dose, src)
    assert "point gives a dose" in problems and "number 20 is not in the point's quotes" in problems
    assert "unknown source" in point_problems(point("x y z.", "a b c", source="999"), src)[0]


def test_salvage_drops_failing_points_and_fixes_order_and_links() -> None:
    src = topics()
    draft = PageDraft(
        summary="What statins do and how to take them safely.",
        sections=[
            Section(
                heading="Living with it",
                points=[point("Take it as prescribed.", "Take your statin as prescribed")],
            ),
            Section(
                heading="Overview",
                points=[
                    point(
                        "Statins treat high cholesterol.",
                        "medicines used to treat high cholesterol",
                    ),
                    point("Statins cure heart disease.", "statins cure heart disease"),
                ],
            ),
            Section(
                heading="Living with it",
                points=[point("Grapefruit can matter.", "Grapefruit affects how your liver")],
            ),
        ],
        see_also=["cholesterol", "statins", "nonexistent"],
    )
    final, dropped = salvage(PLAN[0], draft, src, CATALOG)
    assert [s.heading for s in final.sections] == ["Overview", "Living with it"]
    assert [len(s.points) for s in final.sections] == [1, 2]
    assert len(dropped) == 1 and "quote not found" in dropped[0]
    assert final.see_also == ["cholesterol"]


# --- Build with a scripted model -----------------------------------------------------


class ScriptedLLM:
    configured = True
    files_api = True

    def __init__(self, *drafts: object) -> None:
        self.drafts = list(drafts)
        self.calls: list[dict[str, Any]] = []

    async def generate_json(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        value = self.drafts.pop(0)
        if isinstance(value, Exception):
            raise value
        return kwargs["schema"].model_validate(value)


GOOD = {
    "summary": "What statins are, how to take them, and what can interact with them.",
    "sections": [
        {
            "heading": "Overview",
            "points": [
                {
                    "text": "Statins are common medicines for high cholesterol.",
                    "citations": [
                        {
                            "source_id": "4909",
                            "quote": "Statins are the most common medicines used to treat "
                            "high cholesterol",
                        }
                    ],
                }
            ],
        },
        {
            "heading": "Living with it",
            "points": [
                {
                    "text": "Muscle damage from statins is rare.",
                    "citations": [
                        {"source_id": "4909", "quote": "Muscle damage with statins is rare"}
                    ],
                }
            ],
        },
    ],
    "see_also": ["cholesterol"],
}
BAD = {
    **GOOD,
    "sections": [
        {
            "heading": "Overview",
            "points": [
                {
                    "text": "Statins are always safe.",
                    "citations": [{"source_id": "4909", "quote": "statins are always safe"}],
                }
            ],
        }
    ],
}


async def _build(llm: ScriptedLLM) -> lib_build.Outcome:
    return await build_page(
        llm,  # type: ignore[arg-type]
        model="m",
        thinking="medium",
        plan=PLAN[0],
        sources=topics(),
        catalog=CATALOG,
        today="2026-12-07",
        max_output_tokens=16384,
        answered_by=["m", "fallback-model"],
    )


async def test_build_sends_sources_as_tagged_data_with_a_frozen_prompt() -> None:
    llm = ScriptedLLM(GOOD)
    outcome = await _build(llm)
    assert outcome.page is not None and outcome.attempts == 1 and outcome.points == 2
    call = llm.calls[0]
    assert call["system"] == lib_build.PROMPT and call["max_output_tokens"] == 16384
    text = call["contents"][0]["parts"][0]["text"]
    assert "<sources>" in text and "Statins are the most common" in text
    assert "waxy" not in text  # only this page's sources
    page = outcome.page
    assert page.model == "fallback-model" and page.category == "Drug Therapy"
    assert page.sources[0].sha256 == topics()["4909"].sha256 and page.reviewed_by == ""
    assert page.prompt == PROMPT_VERSION  # a later prompt change marks the page for rebuild


async def test_a_failing_draft_gets_one_rewrite_listing_its_problems() -> None:
    llm = ScriptedLLM(BAD, GOOD)
    outcome = await _build(llm)
    assert outcome.attempts == 2 and outcome.page is not None and not outcome.dropped
    retry = llm.calls[1]["contents"][0]["parts"][0]["text"]
    assert "<problems>" in retry and "quote not found" in retry and "<previous_draft>" in retry


async def test_a_safety_section_gets_a_third_try_and_its_drops_are_recorded(
    tmp_path: Path,
) -> None:
    bad_symptom = {
        "heading": "When to get medical help",
        "points": [
            {
                "text": "Call your provider about muscle pain.",
                "citations": [
                    {"source_id": "4909", "quote": "call your provider about muscle pain"}
                ],
            }
        ],
    }
    draft = {**GOOD, "sections": [*GOOD["sections"], bad_symptom]}
    llm = ScriptedLLM(draft, draft, draft)
    outcome = await _build(llm)
    assert outcome.attempts == 3 and outcome.page is not None
    assert outcome.page.dropped and outcome.page.dropped[0].startswith("When to get medical help:")
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    write_page(wiki, outcome.page, CATALOG, topics())
    findings = lint(wiki, topics(), PLAN[:1])
    assert any(
        "dropped from a safety section (When to get medical help)" in f.message for f in findings
    )


async def test_points_that_still_fail_are_dropped_and_an_empty_page_is_not_written() -> None:
    outcome = await _build(ScriptedLLM(BAD, BAD))
    assert outcome.page is None and outcome.error == "no point survived the checks"
    with pytest.raises(LLMError):
        await _build(ScriptedLLM(LLMError("unavailable", "503")))


# --- Markdown and lint ---------------------------------------------------------------


def _page() -> Page:
    src = topics()["4909"]
    draft = PageDraft.model_validate(GOOD)
    return Page(
        id="statins",
        title="Statins",
        summary=draft.summary,
        category="Drug Therapy",
        sources=[{"id": "4909", "title": "Statins", "url": src.url, "sha256": src.sha256}],  # type: ignore[list-item]
        snapshot="2026-12-05",
        built="2026-12-07",
        model="m",
        prompt=PROMPT_VERSION,
        sections=draft.sections,
        see_also=["cholesterol"],
    )


def test_markdown_round_trips_and_credits_medlineplus() -> None:
    md = render(_page(), CATALOG, {"4909": "NIH: National Heart, Lung, and Blood Institute"})
    assert "- Statins are common medicines for high cholesterol. [^1]" in md
    assert (
        "[^2]: [Statins](https://medlineplus.gov/statins.html): "
        '"Muscle damage with statins is rare"' in md
    )
    assert "[[cholesterol|Cholesterol]]" in md and "From MedlinePlus.gov" in md
    assert "(NIH: National Heart, Lung, and Blood Institute)" in md
    assert parse(md) == _page()


def test_parse_rejects_pages_that_break_the_format() -> None:
    md = render(_page(), CATALOG, {})
    with pytest.raises(PageFormatError, match="unknown heading"):
        parse(md.replace("## Overview", "## Fun facts"))
    with pytest.raises(PageFormatError, match="a point must be"):
        parse(
            md.replace(
                "- Statins are common medicines for high cholesterol. [^1]", "Statins are great."
            )
        )
    with pytest.raises(PageFormatError, match="missing"):
        parse(md.replace("[^1]: ", "[^9]: "))


def test_search_sections_carry_other_names_and_source_urls() -> None:
    sections = search_sections(_page(), topics())
    assert [s.key for s in sections] == ["statins#overview", "statins#living-with-it"]
    assert (
        "HMG-CoA reductase inhibitors" in sections[0].text
        and "Cholesterol drugs" in sections[0].text
    )
    assert sections[0].urls == ["https://medlineplus.gov/statins.html"]


def _wiki(tmp_path: Path) -> tuple[Path, dict[str, SourceTopic]]:
    src = topics()
    wiki = tmp_path / "wiki"
    wiki.mkdir(parents=True)
    write_page(wiki, _page(), CATALOG, src)
    chol = Page(
        id="cholesterol",
        title="Cholesterol",
        summary="What cholesterol is.",
        category="Heart and Circulation",
        sources=[
            {"id": "26", "title": "Cholesterol", "url": src["26"].url, "sha256": src["26"].sha256}
        ],  # type: ignore[list-item]
        snapshot="2026-12-05",
        built="2026-12-07",
        model="m",
        prompt=PROMPT_VERSION,
        reviewed_by="Dr. Test, 2026-12-08",
        sections=[
            Section(
                heading="Overview",
                points=[
                    point(
                        "Cholesterol is waxy and fat-like.",
                        "a waxy, fat-like substance",
                        source="26",
                    )
                ],
            )
        ],
        see_also=["statins"],
    )
    write_page(wiki, chol, CATALOG, src)
    (wiki / "index.md").write_text(render_index([chol, _page()]))
    return wiki, src


def test_lint_passes_a_clean_wiki_and_flags_unreviewed_pages(tmp_path: Path) -> None:
    wiki, src = _wiki(tmp_path)
    findings = lint(wiki, src, PLAN)
    assert [f for f in findings if f.level == "error"] == []
    assert [(f.page, f.message) for f in findings] == [("statins", "unreviewed")]


def test_lint_catches_edited_quotes_stale_sources_and_a_stale_index(tmp_path: Path) -> None:
    wiki, src = _wiki(tmp_path)
    path = wiki / "statins.md"
    path.write_text(
        path.read_text().replace(
            "Muscle damage with statins is rare", "Muscle damage with statins is common"
        )
    )
    errors = [str(f) for f in lint(wiki, src, PLAN) if f.level == "error"]
    assert any("quote not found" in e for e in errors)

    wiki, src = _wiki(tmp_path / "b")
    changed = {**src, "26": src["26"].model_copy(update={"text": "New text.", "sha256": "new"})}
    findings = lint(wiki, changed, PLAN)
    assert any(f.level == "warning" and f.message.startswith("stale") for f in findings)
    assert not [f for f in findings if f.level == "error"]  # stale quotes fold into the warning

    (wiki / "index.md").write_text("# old\n")
    assert any(f.page == "index" for f in lint(wiki, src, PLAN))
    old = wiki / "cholesterol.md"
    old.write_text(old.read_text().replace(f"prompt: {PROMPT_VERSION}", "prompt: 0ld"))
    assert any(f.message.startswith("written with an older prompt") for f in lint(wiki, src, PLAN))
    assert any(
        f.message == "planned but not built"
        for f in lint(wiki, src, [*PLAN, PlanPage("flu", "Flu", "", [])])
    )


def test_the_committed_library_passes_lint() -> None:
    """The pages in knowledge/wiki must still match the committed sources: a snapshot
    refresh that changes a quoted passage fails here until the page is rebuilt."""
    if not (ROOT / "wiki").exists():
        pytest.skip("library not built")
    findings = lint(
        ROOT / "wiki",
        load_sources(ROOT / "sources" / "medlineplus"),
        load_plan(ROOT / "topics.json"),
    )
    assert [str(f) for f in findings if f.level == "error"] == []
