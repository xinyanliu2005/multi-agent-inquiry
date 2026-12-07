"""Structured extraction target for medical reports (Gemini structured output).

No Optional fields (empty string / empty list mean "not in the report"), so the JSON
Schema stays within the subset every Gemini model accepts. No patient identifiers
(name, ID numbers, date of birth, address) are extracted: data minimization.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Flag = Literal["high", "low", "normal", "abnormal", "unknown"]


class LabResult(BaseModel):
    name: str = Field(description="Test name as printed, e.g. 'White blood cell count (WBC)'.")
    value: str = Field(description="Result as printed, without the unit, e.g. '11.2'.")
    unit: str = Field(description="Unit as printed, e.g. '10^9/L'. Empty if none.")
    reference_range: str = Field(description="Reference range as printed. Empty if none.")
    flag: Flag = Field(
        description="Use the report's own H/L/abnormal marker if printed; otherwise compare "
        "the value with the printed reference range; 'unknown' if neither is possible."
    )
    page: int = Field(description="1-based page number where this result appears.")


class Finding(BaseModel):
    text: str = Field(description="A finding or observation, close to the report's wording.")
    page: int = Field(description="1-based page number.")


class MedicalReport(BaseModel):
    is_medical_report: bool = Field(
        description="False if this document is not a medical lab, imaging or exam report."
    )
    report_type: str = Field(
        description="e.g. 'Complete blood count', 'Lipid panel', 'Chest X-ray'."
    )
    report_date: str = Field(description="Collection or report date as printed. Empty if none.")
    institution: str = Field(description="Lab or hospital name as printed. Empty if none.")
    lab_results: list[LabResult]
    findings: list[Finding] = Field(description="Imaging or exam findings. Empty for pure labs.")
    impressions: list[str] = Field(description="The report's own conclusion or impression lines.")
    medications: list[str] = Field(description="Medications mentioned in the report.")
    follow_up: list[str] = Field(description="Follow-up recommendations printed in the report.")
    summary: str = Field(
        description="Two to four plain-language sentences for the patient: what was tested and "
        "which results are outside the range. Neutral, no diagnosis, no treatment advice."
    )

    @property
    def flagged(self) -> list[LabResult]:
        return [r for r in self.lab_results if r.flag in ("high", "low", "abnormal")]
