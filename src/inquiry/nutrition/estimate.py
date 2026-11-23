"""Model side calls that turn free text into structured log entries.

Food: items with calories (the model's estimate, editable by the patient).
Exercise: activity, minutes, and MET only; calories come from `energy.exercise_kcal`.
The text is untrusted, so it goes in a tagged user part, never the system prompt
(invariant 8). Both prompts are frozen constants (invariant 2).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator

from inquiry import prompts
from inquiry.config import Settings
from inquiry.llm.client import LLMClient

FOOD_PROMPT = prompts.load("food_estimate", with_safety=False)
EXERCISE_PROMPT = prompts.load("exercise_estimate", with_safety=False)
MAX_MEAL_KCAL = 5000


class FoodItem(BaseModel):
    name: str
    portion: str
    kcal: int

    @field_validator("kcal")
    @classmethod
    def _clamp(cls, v: int) -> int:
        return max(0, min(v, MAX_MEAL_KCAL))


class FoodEstimate(BaseModel):
    is_food: bool
    items: list[FoodItem]
    confidence: Literal["low", "medium", "high"]
    note: str

    @property
    def kcal(self) -> int:
        return min(sum(i.kcal for i in self.items), MAX_MEAL_KCAL)


class ExerciseEstimate(BaseModel):
    is_exercise: bool
    activity: str
    minutes: int
    met: float
    note: str

    @field_validator("minutes")
    @classmethod
    def _minutes(cls, v: int) -> int:
        return max(0, min(v, 600))

    @field_validator("met")
    @classmethod
    def _met(cls, v: float) -> float:
        return max(1.0, min(v, 20.0))


def _tagged(tag: str, text: str) -> list[dict]:
    safe = text.replace("<", "‹").replace(">", "›")
    return [{"role": "user", "parts": [{"text": f"<{tag}>{safe}</{tag}>"}]}]


async def estimate_food(llm: LLMClient, settings: Settings, text: str) -> FoodEstimate:
    return await llm.generate_json(
        label="food_estimate",
        model=settings.model_for("estimate"),
        system=FOOD_PROMPT,
        contents=_tagged("meal", text),
        schema=FoodEstimate,
        thinking=settings.thinking_for("estimate"),
    )


async def estimate_exercise(llm: LLMClient, settings: Settings, text: str) -> ExerciseEstimate:
    return await llm.generate_json(
        label="exercise_estimate",
        model=settings.model_for("estimate"),
        system=EXERCISE_PROMPT,
        contents=_tagged("activity", text),
        schema=ExerciseEstimate,
        thinking=settings.thinking_for("estimate"),
    )
