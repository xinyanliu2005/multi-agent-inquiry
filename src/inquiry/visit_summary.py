"""Summary for your doctor: one printable page built from a conversation, the patient's
health record, and the conversation's uploaded reports.

The model only organizes what the patient said and what the record and reports contain
(prompts/visit_summary.md); the page states that it was prepared by an AI from the
patient's own account and is not a medical record or diagnosis. Patient text goes in a
tagged user part (invariant 8); the HTML escapes every value.
"""

from __future__ import annotations

import html
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from langgraph.store.base import BaseStore
from pydantic import BaseModel

from inquiry import prompts
from inquiry.config import Settings
from inquiry.llm.client import LLMClient
from inquiry.memory.episodes import transcript
from inquiry.memory.long_term import list_entries, render_record, reports_ns
from inquiry.vitals import recent_summary

PROMPT = prompts.load("visit_summary", with_safety=False)


class SymptomLine(BaseModel):
    symptom: str
    since: str
    severity: str
    details: str


class VisitSummary(BaseModel):
    reason_for_visit: str
    symptoms: list[SymptomLine]
    history: str
    relevant_record: list[str]
    test_results: list[str]
    advice_given: str
    questions_for_doctor: list[str]


def _tag(name: str, text: str) -> str:
    safe = text.replace("<", "‹").replace(">", "›")
    return f"<{name}>\n{safe}\n</{name}>"


async def reports_text(store: BaseStore, user_id: str, document_ids: Sequence[str]) -> str:
    lines: list[str] = []
    for doc_id in document_ids:
        item = await store.aget(reports_ns(user_id), doc_id)
        report = (item.value.get("extraction") or {}) if item else {}
        if not report:
            continue
        lines.append(
            f"{report.get('report_type') or 'Report'} ({report.get('report_date') or 'no date'}):"
        )
        for r in report.get("lab_results", []):
            flag = f" [{r.get('flag')}]" if r.get("flag") not in (None, "", "normal") else ""
            ref = f" (range {r['reference_range']})" if r.get("reference_range") else ""
            lines.append(
                f"- {r.get('name')}: {r.get('value')} {r.get('unit', '')}{ref}{flag}".rstrip()
            )
        lines += [f"- Follow-up: {f}" for f in report.get("follow_up", [])]
    return "\n".join(lines)


async def make_summary(
    llm: LLMClient,
    settings: Settings,
    store: BaseStore,
    user_id: str,
    ui: Sequence[dict[str, Any]],
    document_ids: Sequence[str],
) -> VisitSummary:
    record = render_record(await list_entries(store, user_id)) if store else ""
    reports = await reports_text(store, user_id, document_ids) if store else ""
    readings = await recent_summary(store, user_id, days=30) if store else None
    text = "\n\n".join(
        [
            f"<conversation>\n{transcript(ui)}\n</conversation>",
            _tag("health_record", record or "(empty)"),
            _tag("reports", reports or "(none)"),
            _tag("home_readings", readings or "(none)"),
        ]
    )
    return await llm.generate_json(
        label="visit_summary",
        model=settings.model_for("visit"),
        system=PROMPT,
        contents=[{"role": "user", "parts": [{"text": text}]}],
        schema=VisitSummary,
        thinking=settings.thinking_for("visit"),
    )


def render_html(s: VisitSummary, *, generated: datetime) -> str:
    """A self-contained page that prints on one sheet (browser: Print → Save as PDF)."""
    e = html.escape

    def items(values: Sequence[str]) -> str:
        if not values:
            return '<p class="none">None mentioned.</p>'
        return "<ul>" + "".join(f"<li>{e(v)}</li>" for v in values) + "</ul>"

    rows = "".join(
        f"<tr><td>{e(x.symptom)}</td><td>{e(x.since) or '—'}</td><td>{e(x.severity) or '—'}</td>"
        f"<td>{e(x.details) or '—'}</td></tr>"
        for x in s.symptoms
    )
    symptoms = (
        "<table><thead><tr><th>Symptom</th><th>Since</th><th>Severity</th><th>Details</th>"
        f"</tr></thead><tbody>{rows}</tbody></table>"
        if rows
        else '<p class="none">None listed.</p>'
    )
    when = f"{generated:%B} {generated.day}, {generated:%Y}"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Summary for your doctor</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ font: 14px/1.5 "IBM Plex Sans", -apple-system, "Segoe UI", sans-serif; color: #13221C;
         max-width: 760px; margin: 32px auto; padding: 0 20px; background: #fff; }}
  header {{ border-bottom: 3px solid #0B5D45; padding-bottom: 10px; margin-bottom: 16px; }}
  h1 {{ font: 600 24px/1.2 "Source Serif 4", Georgia, serif; margin: 0 0 4px; }}
  h2 {{ font-size: 12px; letter-spacing: .12em; text-transform: uppercase; color: #0B5D45;
       margin: 18px 0 6px; }}
  .meta {{ color: #5A6B63; font-size: 12px; }}
  .fill {{ display: grid; grid-template-columns: 1fr 1fr; gap: 6px 24px; margin: 10px 0 4px; }}
  .fill span {{ border-bottom: 1px solid #D3E3DA; padding-bottom: 2px;
                color: #5A6B63; font-size: 12px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #E4EEE8;
            vertical-align: top; }}
  th {{ font-size: 11px; color: #5A6B63; text-transform: uppercase; letter-spacing: .06em; }}
  ul {{ margin: 0; padding-left: 20px; }} p {{ margin: 0; }} .none {{ color: #5A6B63; }}
  footer {{ margin-top: 22px; padding-top: 10px; border-top: 1px solid #D3E3DA;
            color: #5A6B63; font-size: 11px; }}
  @media print {{ body {{ margin: 0 auto; }} @page {{ margin: 14mm; }} }}
</style></head><body>
<header><h1>Summary for your doctor</h1>
<div class="meta">Prepared {e(when)} from the patient's conversation with an AI care team</div>
<div class="fill"><span>Name:</span><span>Date of birth:</span></div></header>
<h2>Reason for visit</h2><p>{e(s.reason_for_visit)}</p>
<h2>Symptoms</h2>{symptoms}
<h2>History</h2><p>{e(s.history)}</p>
<h2>From the patient's health record</h2>{items(s.relevant_record)}
<h2>Test results</h2>{items(s.test_results)}
<h2>What the AI care team suggested</h2><p>{e(s.advice_given)}</p>
<h2>Questions for the doctor</h2>{items(s.questions_for_doctor)}
<footer>Prepared by an AI assistant from the patient's own account, health record, and uploaded
reports. It is not a medical record or a diagnosis; please verify details with the patient.</footer>
</body></html>"""
