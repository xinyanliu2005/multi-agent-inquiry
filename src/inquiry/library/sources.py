"""MedlinePlus health-topic snapshots: the library's raw sources, never edited by hand.

NLM publishes every health topic in one XML file, Tuesday to Saturday
(https://medlineplus.gov/xml.html). We keep only the English topics the page plan
(`knowledge/topics.json`) uses, one JSON file each under `knowledge/sources/medlineplus/`.

Rights: topic summaries are public domain; the "site" links, drug monographs and images
are copyrighted (https://medlineplus.gov/faq/copyrightfaq.html), so only the summary text
and its metadata are stored. NLM asks reusers to say the information is from
MedlinePlus.gov; pages carry that credit.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import xml.etree.ElementTree as ET  # expat >= 2.4.1 is safe from entity-expansion attacks
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

from inquiry.tools.medlineplus import clean_html

XML_PAGE = "https://medlineplus.gov/xml.html"
URL_PREFIX = "https://medlineplus.gov/"
USER_AGENT = "multi-agent-inquiry/0.1 (health library snapshot)"
MAX_XML_BYTES = 200 * 1024 * 1024
_ZIP_LINK = re.compile(
    r"https://medlineplus\.gov/xml/mplus_topics_compressed_(\d{4}-\d{2}-\d{2})\.zip"
)
# A summary's last paragraph often credits the agency it came from: "NIH: National Heart,
# Lung, and Blood Institute", or just "Centers for Disease Control and Prevention". Kept
# apart from the text so the model can't quote it as a fact.
_CREDIT = re.compile(r"^[A-Z][A-Za-z.&' -]{1,40}:\s+[^.!?]{3,160}$")
_SMALL_WORDS = {"of", "and", "for", "on", "the", "in", "to", "&"}


class RelatedTopic(BaseModel):
    id: str
    title: str


class SourceTopic(BaseModel):
    id: str
    title: str
    url: str
    snapshot: str  # date of NLM's file, YYYY-MM-DD
    date_created: str
    also_called: list[str]
    see_references: list[str]
    groups: list[str]
    related: list[RelatedTopic]
    credit: str
    text: str  # the full summary as plain text: paragraphs, and "- " list items
    sha256: str  # of `text`; a page records it to notice when its source changed


@dataclass
class PlanSource:
    id: str
    title: str


@dataclass
class PlanPage:
    id: str
    title: str
    why: str
    sources: list[PlanSource]


def load_plan(path: Path) -> list[PlanPage]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    pages = [
        PlanPage(
            id=p["id"],
            title=p["title"],
            why=p.get("why", ""),
            sources=[PlanSource(id=str(s["id"]), title=s["title"]) for s in p["sources"]],
        )
        for p in raw["pages"]
    ]
    ids = [p.id for p in pages]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise ValueError(f"duplicate page ids in {path.name}: {', '.join(dupes)}")
    bad = [i for i in ids if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", i)]
    if bad:
        raise ValueError(f"page ids must be lowercase-with-dashes: {', '.join(bad)}")
    return pages


def _snapshot_date(generated: str) -> str:
    # date-generated="12/05/2026 02:30:06"
    return datetime.strptime(generated.split()[0], "%m/%d/%Y").date().isoformat()


def _split_credit(summary_html: str) -> tuple[str, str]:
    """(text, credit): the summary as plain text, and its agency credit line if any."""
    text = clean_html(summary_html)
    lines = text.splitlines()
    if len(lines) > 1 and _is_credit(lines[-1]):
        return "\n".join(lines[:-1]), lines[-1]
    return text, ""


def _is_credit(line: str) -> bool:
    words = line.split()
    if not words or len(words) > 20 or line.startswith("- "):
        return False
    if _CREDIT.match(line):
        return True
    # An agency name alone: short, title case, no sentence punctuation at the end.
    return (
        len(words) <= 12
        and line[-1] not in ".!?:;,"
        and words[0][0].isupper()
        and all(w[0].isupper() or w in _SMALL_WORDS for w in words)
    )


def _topic(el: ET.Element, snapshot: str) -> SourceTopic:
    summary = el.find("full-summary")
    text, credit = _split_credit(summary.text or "" if summary is not None else "")
    return SourceTopic(
        id=el.get("id", ""),
        title=" ".join(el.get("title", "").split()),  # one title has a no-break space
        url=el.get("url", ""),
        snapshot=snapshot,
        date_created=el.get("date-created", ""),
        also_called=[(c.text or "").strip() for c in el.findall("also-called")],
        see_references=[(c.text or "").strip() for c in el.findall("see-reference")],
        groups=[(c.text or "").strip() for c in el.findall("group")],
        related=[
            RelatedTopic(id=c.get("id", ""), title=(c.text or "").strip())
            for c in el.findall("related-topic")
        ],
        credit=credit,
        text=text,
        sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def parse_snapshot(xml_bytes: bytes, wanted: set[str]) -> tuple[str, dict[str, SourceTopic]]:
    """(snapshot date, the wanted English topics by id) from NLM's health-topics XML."""
    snapshot = ""
    found: dict[str, SourceTopic] = {}
    for event, el in ET.iterparse(io.BytesIO(xml_bytes), events=("start", "end")):
        if event == "start":
            if el.tag == "health-topics":
                snapshot = _snapshot_date(el.get("date-generated", ""))
            continue
        if el.tag != "health-topic":
            continue
        if el.get("language") == "English" and el.get("id") in wanted:
            url = el.get("url", "")
            if not url.startswith(URL_PREFIX):
                raise ValueError(f"topic {el.get('id')} has an unexpected URL")
            found[el.get("id", "")] = _topic(el, snapshot)
        el.clear()
    if not snapshot:
        raise ValueError("not a MedlinePlus health-topics file (no date-generated)")
    return snapshot, found


def latest_zip_url(xml_page_html: str) -> tuple[str, str]:
    """(date, url) of the newest compressed health-topics file linked from xml.html."""
    links = {m.group(1): m.group(0) for m in _ZIP_LINK.finditer(xml_page_html)}
    if not links:
        raise ValueError("no health-topics download found on the MedlinePlus XML page")
    newest = max(links)
    return newest, links[newest]


def unzip_xml(data: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        members = [m for m in z.infolist() if m.filename.endswith(".xml")]
        if len(members) != 1 or members[0].file_size > MAX_XML_BYTES:
            raise ValueError("unexpected MedlinePlus archive contents")
        return z.read(members[0])


def download_latest(client: httpx.Client) -> bytes:
    page = client.get(XML_PAGE)
    page.raise_for_status()
    _, url = latest_zip_url(page.text)
    resp = client.get(url)
    resp.raise_for_status()
    return unzip_xml(resp.content)


Change = Literal["new", "changed", "same"]


def source_path(directory: Path, topic_id: str) -> Path:
    return directory / f"{topic_id}.json"


def write_sources(directory: Path, topics: dict[str, SourceTopic]) -> dict[str, Change]:
    """Write each topic's file; report which are new, changed (summary text differs) or
    the same. An unchanged summary keeps its file, so a refresh only rewrites what moved."""
    directory.mkdir(parents=True, exist_ok=True)
    changes: dict[str, Change] = {}
    for tid, topic in sorted(topics.items(), key=lambda kv: int(kv[0])):
        path = source_path(directory, tid)
        old = SourceTopic.model_validate_json(path.read_text("utf-8")) if path.exists() else None
        if old is None:
            changes[tid] = "new"
        elif old.model_dump(exclude={"snapshot"}) == topic.model_dump(exclude={"snapshot"}):
            changes[tid] = "same"
            continue
        else:
            changes[tid] = "changed" if old.sha256 != topic.sha256 else "same"
        path.write_text(
            json.dumps(topic.model_dump(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return changes


def load_sources(directory: Path) -> dict[str, SourceTopic]:
    return {
        p.stem: SourceTopic.model_validate_json(p.read_text("utf-8"))
        for p in sorted(directory.glob("*.json"))
    }
