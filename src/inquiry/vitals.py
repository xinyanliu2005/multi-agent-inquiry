"""Health trackers: blood pressure, blood sugar, and a symptom diary.

    ("patients", user_id, "vitals")  one item per reading, key "<kind>-<day>-<hex>"
        bp:      {kind, day, time, systolic, diastolic, pulse, note}
        glucose: {kind, day, time, mg_dl, timing, note}
        symptom: {kind, day, time, symptom, severity, note}

Classification is deterministic and informational, never a diagnosis:
- Blood pressure: the American Heart Association categories (normal, elevated, stage 1,
  stage 2), plus "severe" at >= 180 systolic or >= 120 diastolic, where the AHA says to
  re-measure after 5 minutes and get care right away if it stays there, and to call 911
  with chest pain, shortness of breath, numbness or weakness, vision or speech changes.
- Blood sugar (mg/dL, as stored): very low < 54, low < 70, high above the usual targets
  (fasting > 130, otherwise > 180), very high >= 300. Targets differ per person, so the
  labels say "usual target range" and point to the patient's own care plan.
`day` is an 8-digit number like the weight log (range filters sort the same everywhere).
"""

from __future__ import annotations

import statistics
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal

from langgraph.store.base import BaseStore

from inquiry.nutrition.log import day_date, day_int

Kind = Literal["bp", "glucose", "symptom"]
Timing = Literal["fasting", "before_meal", "after_meal", "bedtime", "other"]
MG_DL_PER_MMOL = 18.016
TIMING_LABELS = {
    "fasting": "fasting",
    "before_meal": "before a meal",
    "after_meal": "1–2 h after a meal",
    "bedtime": "at bedtime",
    "other": "other time",
}


def vitals_ns(user_id: str) -> tuple[str, ...]:
    return ("patients", user_id, "vitals")


@dataclass(frozen=True)
class Level:
    label: str
    tone: Literal["ok", "watch", "high", "urgent"]
    advice: str = ""


SEVERE_BP = (
    "Very high. Rest 5 minutes and measure again. If it's still this high, contact your "
    "doctor right away. If you also have chest pain, shortness of breath, back pain, "
    "numbness or weakness, vision changes, or trouble speaking, call 911."
)


def classify_bp(systolic: int, diastolic: int) -> Level:
    if systolic >= 180 or diastolic >= 120:
        return Level("Severe range", "urgent", SEVERE_BP)
    if systolic >= 140 or diastolic >= 90:
        return Level("Stage 2 range", "high", "Talk with your doctor about these readings soon.")
    if systolic >= 130 or diastolic >= 80:
        return Level("Stage 1 range", "watch", "Worth discussing at your next visit.")
    if systolic >= 120:
        return Level("Elevated", "watch")
    if systolic < 90 or diastolic < 60:
        return Level("Low", "watch", "If you feel dizzy or faint, tell your doctor.")
    return Level("Normal range", "ok")


def classify_glucose(mg_dl: float, timing: str) -> Level:
    if mg_dl < 54:
        return Level(
            "Very low",
            "urgent",
            "Follow your low blood sugar plan now. If you can't treat it, or you feel "
            "confused or faint, call 911.",
        )
    if mg_dl < 70:
        return Level("Low", "high", "Follow your low blood sugar plan and re-check.")
    if mg_dl >= 300:
        return Level("Very high", "high", "Contact your doctor today, sooner if you feel unwell.")
    upper = 130 if timing in ("fasting", "before_meal") else 180
    if mg_dl > upper:
        return Level(
            "Above the usual target range", "watch", "Targets differ; check your care plan."
        )
    return Level("In the usual target range", "ok")


def classify(reading: dict[str, Any]) -> Level | None:
    if reading["kind"] == "bp":
        return classify_bp(int(reading["systolic"]), int(reading["diastolic"]))
    if reading["kind"] == "glucose":
        return classify_glucose(float(reading["mg_dl"]), str(reading.get("timing", "other")))
    return None


async def add_reading(
    store: BaseStore, user_id: str, kind: Kind, day: date, **value: Any
) -> dict[str, Any]:
    n = day_int(day)
    key = f"{kind}-{n}-{uuid.uuid4().hex[:10]}"
    record = {"kind": kind, "day": n, **value, "created_at": datetime.now(UTC).isoformat()}
    await store.aput(vitals_ns(user_id), key, record, index=False)
    return public({"id": key, **record})


async def delete_reading(store: BaseStore, user_id: str, reading_id: str) -> bool:
    if await store.aget(vitals_ns(user_id), reading_id) is None:
        return False
    await store.adelete(vitals_ns(user_id), reading_id)
    return True


async def readings_between(
    store: BaseStore, user_id: str, start: date, end: date, kinds: Sequence[str] = ()
) -> list[dict[str, Any]]:
    items = await store.asearch(
        vitals_ns(user_id),
        filter={"day": {"$gte": day_int(start), "$lte": day_int(end)}},
        limit=2000,
    )
    rows = [public({"id": i.key, **i.value}) for i in items]
    rows = [r for r in rows if not kinds or r["kind"] in kinds]
    # Within a day by the time the patient gave; readings without one go last, in the
    # order they were logged.
    return sorted(
        rows, key=lambda r: (r["day"], r.get("time") or "~", r.get("created_at", ""), r["id"])
    )


def public(r: dict[str, Any]) -> dict[str, Any]:
    level = classify(r)
    out = {**r, "date": day_date(r["day"]).isoformat()}
    if level:
        out["level"] = {"label": level.label, "tone": level.tone, "advice": level.advice}
    return out


def _data(text: str) -> str:
    return text.replace("<", "‹").replace(">", "›")  # patient-typed: can't open our tags


def _bp(r: dict[str, Any]) -> str:
    return f"{r['systolic']}/{r['diastolic']}"


def render_readings(rows: Sequence[dict[str, Any]], *, days: int, today: date) -> str:
    """Compact text for the agents: counts, averages, latest, and how many readings fell
    in each concerning range. Classification is computed here, not by the model."""
    if not rows:
        return f"No tracker readings in the last {days} days."
    lines = [f"Tracker readings, last {days} days (through {today.isoformat()}):"]
    bp = [r for r in rows if r["kind"] == "bp"]
    if bp:
        sys_avg = statistics.mean(int(r["systolic"]) for r in bp)
        dia_avg = statistics.mean(int(r["diastolic"]) for r in bp)
        high = sum(1 for r in bp if r["level"]["tone"] in ("high", "urgent"))
        latest = bp[-1]
        lines.append(
            f"- Blood pressure: {len(bp)} readings, average {sys_avg:.0f}/{dia_avg:.0f} mmHg; "
            f"{high} in the stage 2 or severe range; latest {_bp(latest)} on {latest['date']} "
            f"({latest['level']['label']})."
        )
    glucose = [r for r in rows if r["kind"] == "glucose"]
    if glucose:
        low = sum(1 for r in glucose if r["level"]["label"] in ("Low", "Very low"))
        high = sum(
            1 for r in glucose if r["level"]["tone"] in ("watch", "high") and r["mg_dl"] >= 70
        )
        latest = glucose[-1]
        timing = TIMING_LABELS.get(latest.get("timing", "other"), "")
        lines.append(
            f"- Blood sugar: {len(glucose)} readings; {low} low, {high} above the usual target; "
            f"latest {latest['mg_dl']:.0f} mg/dL {timing} on {latest['date']} "
            f"({latest['level']['label']})."
        )
    symptoms = [r for r in rows if r["kind"] == "symptom"]
    if symptoms:
        by_name: dict[str, list[int]] = {}
        for r in symptoms:
            by_name.setdefault(str(r["symptom"]).lower(), []).append(int(r["severity"]))
        parts = [
            f"{_data(name)} ×{len(v)} (avg {statistics.mean(v):.0f}/10, max {max(v)})"
            for name, v in sorted(by_name.items(), key=lambda kv: -len(kv[1]))[:6]
        ]
        lines.append("- Symptom diary: " + "; ".join(parts) + ".")
    return "\n".join(lines)


async def recent_summary(store: BaseStore, user_id: str, days: int = 14) -> str | None:
    today = date.today()
    rows = await readings_between(
        store, user_id, today - timedelta(days=days), today + timedelta(days=1)
    )
    return render_readings(rows, days=days, today=today) if rows else None
