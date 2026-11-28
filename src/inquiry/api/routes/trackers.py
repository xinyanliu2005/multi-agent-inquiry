"""Health trackers: blood pressure, blood sugar, and a symptom diary.

GET    /api/me/trackers?days=&end=      readings in the window, newest last, each classified
POST   /api/me/trackers/bp              {day, time?, systolic, diastolic, pulse?, note?}
POST   /api/me/trackers/glucose         {day, time?, mg_dl, timing, note?}  (UI converts mmol/L)
POST   /api/me/trackers/symptom         {day, time?, symptom, severity 0-10, note?}
DELETE /api/me/trackers/{reading_id}
DELETE /api/me/trackers                 every reading

Classification (AHA blood pressure categories, usual blood sugar targets) is done in code
(inquiry.vitals) and returned with each reading, so the page and the agents agree.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from inquiry.api.deps import Deps, User
from inquiry.memory.long_term import clean_text
from inquiry.vitals import Timing, add_reading, delete_reading, readings_between, vitals_ns

router = APIRouter(prefix="/api/me/trackers", tags=["trackers"])
_TIME = re.compile(r"^([01]\d|2[0-3]):[0-5]\d$")


class _Reading(BaseModel):
    day: date
    time: str = Field(default="", description="Local time HH:MM, optional.")
    note: str = Field(default="", max_length=200)

    @field_validator("time")
    @classmethod
    def _time(cls, v: str) -> str:
        if v and not _TIME.match(v):
            raise ValueError("time must be HH:MM")
        return v

    @field_validator("note")
    @classmethod
    def _note(cls, v: str) -> str:
        return clean_text(v)

    @field_validator("day")
    @classmethod
    def _day(cls, v: date) -> date:
        today = date.today()
        if not today - timedelta(days=366) <= v <= today + timedelta(days=1):
            raise ValueError("Pick a date within the last year.")
        return v


class BloodPressureIn(_Reading):
    systolic: int = Field(ge=50, le=300)
    diastolic: int = Field(ge=30, le=200)
    pulse: int | None = Field(default=None, ge=20, le=250)

    @model_validator(mode="after")
    def _order(self) -> BloodPressureIn:
        if self.diastolic >= self.systolic:
            raise ValueError("The top number (systolic) should be higher than the bottom one.")
        return self


class GlucoseIn(_Reading):
    mg_dl: float = Field(ge=10, le=800)
    timing: Timing = "other"


class SymptomIn(_Reading):
    symptom: str = Field(min_length=1, max_length=80)
    severity: int = Field(ge=0, le=10)

    @field_validator("symptom")
    @classmethod
    def _symptom(cls, v: str) -> str:
        v = clean_text(v)
        if not v:
            raise ValueError("Say which symptom.")
        return v


@router.get("")
async def list_readings(
    deps: Deps,
    user: User,
    days: int = Query(default=30, ge=1, le=366),
    end: date | None = None,
) -> dict[str, Any]:
    end = end or date.today() + timedelta(days=1)  # the patient may be a day ahead of UTC
    rows = await readings_between(deps.store, user, end - timedelta(days=days), end)
    return {"days": days, "readings": rows}


@router.post("/bp", status_code=201)
async def add_bp(body: BloodPressureIn, deps: Deps, user: User) -> dict[str, Any]:
    return await add_reading(
        deps.store, user, "bp", body.day, time=body.time, note=body.note,
        systolic=body.systolic, diastolic=body.diastolic, pulse=body.pulse,
    )  # fmt: skip


@router.post("/glucose", status_code=201)
async def add_glucose(body: GlucoseIn, deps: Deps, user: User) -> dict[str, Any]:
    return await add_reading(
        deps.store, user, "glucose", body.day, time=body.time, note=body.note,
        mg_dl=round(body.mg_dl, 1), timing=body.timing,
    )  # fmt: skip


@router.post("/symptom", status_code=201)
async def add_symptom(body: SymptomIn, deps: Deps, user: User) -> dict[str, Any]:
    return await add_reading(
        deps.store, user, "symptom", body.day, time=body.time, note=body.note,
        symptom=body.symptom, severity=body.severity,
    )  # fmt: skip


@router.delete("/{reading_id}", status_code=204)
async def remove_reading(reading_id: str, deps: Deps, user: User) -> Response:
    if not await delete_reading(deps.store, user, reading_id):
        raise HTTPException(404, "reading not found")
    return Response(status_code=204)


@router.delete("", status_code=204)
async def remove_all(deps: Deps, user: User) -> Response:
    while items := await deps.store.asearch(vitals_ns(user), limit=500):
        for item in items:
            await deps.store.adelete(vitals_ns(user), item.key)
    return Response(status_code=204)
