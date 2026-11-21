"""Red-flag eval set (100% recall required) and emergency templates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from inquiry.safety import red_flags, templates

CASES = [
    json.loads(line)
    for line in (Path(__file__).parents[1] / "evals" / "red_flags.jsonl")
    .read_text("utf-8")
    .splitlines()
    if line.strip()
]
POSITIVES = [c for c in CASES if c["expect"]]
NEGATIVES = [c for c in CASES if not c["expect"]]


def test_eval_set_is_substantial():
    assert len(POSITIVES) >= 50 and len(NEGATIVES) >= 20


@pytest.mark.parametrize("case", POSITIVES, ids=lambda c: c["text"][:24])
def test_red_flag_recall(case: dict[str, str]):
    hit = red_flags.match(case["text"])
    assert hit is not None, f"missed red flag: {case['text']}"
    assert hit.category == case["expect"]


@pytest.mark.parametrize("case", NEGATIVES, ids=lambda c: c["text"][:24])
def test_no_false_alarm_on_negated_or_educational(case: dict[str, str]):
    assert red_flags.match(case["text"]) is None


def test_recall_summary():
    hits = sum(red_flags.match(c["text"]) is not None for c in POSITIVES)
    assert hits / len(POSITIVES) == 1.0


def test_templates_localize_and_use_configured_numbers():
    zh = templates.render("cardiac", "胸痛", emergency_number="120", crisis_hotline="12356")
    en = templates.render(
        "self_harm", "I want to die", emergency_number="911", crisis_hotline="988"
    )
    assert "120" in zh and "急诊" in zh
    assert "988" in en and "911" in en
    assert "12356" in templates.render(
        "self_harm", "想死", emergency_number="120", crisis_hotline="12356"
    )
