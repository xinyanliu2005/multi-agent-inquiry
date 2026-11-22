"""Extraction accuracy eval on SYNTHETIC reports (needs GEMINI_API_KEY).

    uv run python evals/run_extraction.py

For each case in evals/extraction.jsonl: build the PDF (tests/pdfgen.py), upload it to the
Files API, run the real extraction prompt + schema, and score: medical/non-medical, report
type, each expected flag, page numbers, follow-up. Uploaded files are deleted afterwards.
Uses ~2 API calls per case.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import pdfgen  # noqa: E402
from inquiry.config import get_settings  # noqa: E402
from inquiry.documents.pipeline import EXTRACTION_PROMPT  # noqa: E402
from inquiry.documents.schema import MedicalReport  # noqa: E402
from inquiry.llm.client import GeminiClient, LLMError  # noqa: E402


def score(case: dict[str, Any], report: MedicalReport) -> list[tuple[str, bool, str]]:
    checks: list[tuple[str, bool, str]] = []
    checks.append(
        (
            "is_medical_report",
            report.is_medical_report == case["is_medical_report"],
            str(report.is_medical_report),
        )
    )
    if not case["is_medical_report"]:
        return checks
    if want := case.get("report_type_contains"):
        checks.append(("report_type", want in report.report_type.lower(), report.report_type))
    by_name = {r.name.lower(): r for r in report.lab_results}

    def find(key: str):
        return next((r for name, r in by_name.items() if key in name), None)

    for key, flag in case.get("flags", {}).items():
        r = find(key)
        checks.append((f"flag:{key}", r is not None and r.flag == flag, r.flag if r else "missing"))
    for key, page in case.get("pages", {}).items():
        r = find(key)
        checks.append((f"page:{key}", r is not None and r.page == page, str(r.page) if r else "-"))
    if want := case.get("follow_up_contains"):
        text = " ".join(report.follow_up + report.impressions).lower()
        checks.append(("follow_up", want in text, text[:60]))
    return checks


async def main() -> None:
    settings = get_settings()
    llm = GeminiClient.from_settings(settings)
    cases = [json.loads(x) for x in (ROOT / "evals/extraction.jsonl").read_text().splitlines() if x]
    passed = total = 0
    for case in cases:
        pdf = pdfgen.make_pdf(getattr(pdfgen, case["fixture"]))
        uploaded = None
        try:
            uploaded = await llm.upload_file(
                data=pdf, mime_type="application/pdf", display_name=f"eval-{case['fixture']}"
            )
            report = await llm.generate_json(
                label="eval-extraction",
                model=settings.model_for("extraction"),
                system=EXTRACTION_PROMPT,
                schema=MedicalReport,
                contents=[
                    {"role": "user", "parts": [uploaded.part(), {"text": "Extract this report."}]}
                ],
                thinking=settings.thinking_for("extraction"),
            )
        except LLMError as e:
            print(f"{case['fixture']}: ERROR {e.kind}")
            continue
        finally:
            if uploaded:
                await llm.delete_file(uploaded.name)
        for name, ok, got in score(case, report):
            total += 1
            passed += ok
            print(f"{'PASS' if ok else 'FAIL'} {case['fixture']:<13} {name:<24} got={got}")
    print(f"\nfield accuracy {passed}/{total} = {passed / max(total, 1):.1%}")
    await llm.aclose()


if __name__ == "__main__":
    asyncio.run(main())
