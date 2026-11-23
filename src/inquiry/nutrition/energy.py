"""Energy math for the weight plan. Deterministic on purpose: the model estimates what is
in a meal or what an activity was, but never does the arithmetic.

- Baseline burn: Mifflin-St Jeor BMR x a daily-activity factor. The factor describes daily
  life only; workouts are logged separately, so they aren't counted twice.
- Exercise: net calories above rest, (MET - 1) x 3.5 x kg / 200 per minute, at the
  patient's weight that day.
- Target intake: baseline minus the deficit for the chosen pace (7,700 kcal per kg), never
  more than 1,000 kcal/day below baseline and never below 1,200 (women) / 1,500 kcal.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

Sex = Literal["female", "male", "unspecified"]
Activity = Literal["sedentary", "light", "moderate", "very"]

ACTIVITY_FACTORS: dict[str, float] = {
    "sedentary": 1.2,
    "light": 1.375,
    "moderate": 1.55,
    "very": 1.725,
}
ACTIVITY_LABELS: dict[str, str] = {
    "sedentary": "Mostly sitting (desk job, little walking)",
    "light": "On my feet some of the day",
    "moderate": "On my feet most of the day",
    "very": "Physically demanding work",
}
KCAL_PER_KG = 7700.0
MAX_DEFICIT = 1000  # kcal/day
MAX_PACE_KG_WEEK = 1.0
MIN_BMI = 18.5
MIN_AGE = 18
CALORIE_FLOOR: dict[str, int] = {"female": 1200, "male": 1500, "unspecified": 1500}
KG_PER_LB = 0.45359237


def age_on(birth_year: int, on: date) -> int:
    return on.year - birth_year  # birth year only: may be one year high before a birthday


def bmr(sex: Sex, weight_kg: float, height_cm: float, age: int) -> float:
    base = 10 * weight_kg + 6.25 * height_cm - 5 * age
    return base + {"male": 5.0, "female": -161.0, "unspecified": -78.0}[sex]


def bmi(weight_kg: float, height_cm: float) -> float:
    return weight_kg / (height_cm / 100) ** 2


def min_goal_kg(height_cm: float) -> float:
    """The lowest goal weight we accept: a BMI of 18.5."""
    return MIN_BMI * (height_cm / 100) ** 2


def exercise_kcal(met: float, minutes: float, weight_kg: float) -> int:
    """Net calories above resting for an activity (resting is already in the baseline)."""
    return round(max(0.0, met - 1.0) * 3.5 * weight_kg / 200 * max(0.0, minutes))


@dataclass(frozen=True)
class Energy:
    weight_kg: float
    bmr: int
    maintenance: int  # baseline burn: BMR x activity
    target: int  # suggested intake
    deficit: int  # maintenance - target
    floor: int
    floor_applied: bool
    bmi: float
    losing: bool  # goal below current weight


def energy(
    *,
    sex: Sex,
    height_cm: float,
    birth_year: int,
    activity: Activity,
    goal_kg: float,
    pace_kg_week: float,
    weight_kg: float,
    on: date,
) -> Energy:
    b = bmr(sex, weight_kg, height_cm, age_on(birth_year, on))
    maintenance = round(b * ACTIVITY_FACTORS[activity])
    losing = goal_kg < weight_kg and pace_kg_week > 0
    wanted = round(min(pace_kg_week, MAX_PACE_KG_WEEK) * KCAL_PER_KG / 7) if losing else 0
    deficit = min(wanted, MAX_DEFICIT)
    floor = CALORIE_FLOOR[sex]
    target = maintenance - deficit
    floor_applied = losing and target < floor
    if floor_applied:
        target = min(maintenance, floor)
    return Energy(
        weight_kg=weight_kg,
        bmr=round(b),
        maintenance=maintenance,
        target=target,
        deficit=maintenance - target,
        floor=floor,
        floor_applied=floor_applied,
        bmi=round(bmi(weight_kg, height_cm), 1),
        losing=losing,
    )


def plan_problems(
    *,
    birth_year: int,
    height_cm: float,
    goal_kg: float,
    pace_kg_week: float,
    screening_ok: bool,
    today: date,
) -> list[str]:
    """Why a plan can't be set up, in the patient's terms (empty = fine)."""
    problems: list[str] = []
    if not screening_ok:
        problems.append(
            "A weight-loss plan isn't suitable during pregnancy or breastfeeding, with a "
            "current or past eating disorder, or under 18. Please talk to your doctor about "
            "what's right for you."
        )
    if age_on(birth_year, today) < MIN_AGE:
        problems.append(
            "This plan is for adults. For anyone under 18, a doctor should guide weight goals."
        )
    lowest = min_goal_kg(height_cm)
    if goal_kg < lowest - 0.05:
        problems.append(
            "That goal is below a healthy weight for your height (BMI 18.5). Please choose a "
            f"goal of at least {lowest:.1f} kg ({lowest / KG_PER_LB:.1f} lb)."
        )
    if not 0 <= pace_kg_week <= MAX_PACE_KG_WEEK:
        problems.append("Choose a pace of at most 1 kg (about 2 lb) per week.")
    return problems
