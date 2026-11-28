"""Rating replies (keys, admin check) and the doctor summary (prompt inputs, safe HTML)."""

from __future__ import annotations

from datetime import UTC, datetime

from langgraph.store.memory import InMemoryStore

from conftest import FakeLLM
from inquiry.api.deps import Identity, is_admin
from inquiry.config import Settings
from inquiry.llm.history import message_key, with_keys
from inquiry.memory.long_term import add_entry, reports_ns
from inquiry.visit_summary import SymptomLine, VisitSummary, make_summary, render_html

UI = [
    {"role": "user", "text": "My knee hurts after running"},
    {"role": "assistant", "agent": "inquiry", "kind": "model", "text": "How long?"},
]


def test_reply_keys_follow_position_and_text():
    keyed = with_keys(UI)
    assert "key" not in keyed[0] and keyed[1]["key"] == message_key(1, "How long?")
    assert message_key(1, "How long?") != message_key(1, "Since when?")  # regenerated
    assert message_key(1, "Sorry") != message_key(3, "Sorry")  # repeated canned reply


def test_admins_are_verified_listed_emails_or_listed_dev_users():
    def settings(**values: object) -> Settings:
        return Settings(**({"_env_file": None, "gemini_api_key": None} | values))  # type: ignore[arg-type]

    oidc = settings(auth_mode="oidc", admin_emails="Boss@Clinic.org")
    assert is_admin(oidc, Identity("u-1", email="boss@clinic.org", email_verified=True))
    assert not is_admin(oidc, Identity("u-1", email="boss@clinic.org", email_verified=False))
    assert not is_admin(oidc, Identity("dev-user"))  # dev ids mean nothing in oidc mode
    dev = settings()
    assert is_admin(dev, Identity("dev-user")) and not is_admin(dev, Identity("u-2"))


async def test_summary_sees_the_conversation_record_and_reports_as_tagged_data(settings):
    store, llm = InMemoryStore(), FakeLLM()
    await add_entry(store, "u1", "allergies", "ibuprofen (hives)", source="patient_entered")
    await store.aput(
        reports_ns("u1"),
        "doc-1",
        {
            "extraction": {
                "report_type": "Complete blood count",
                "report_date": "2026-11-02",
                "lab_results": [
                    {
                        "name": "WBC",
                        "value": "11.8",
                        "unit": "10^9/L",
                        "reference_range": "4.0-10.0",
                        "flag": "high",
                        "page": 1,
                    }
                ],
                "follow_up": ["Repeat in 4 weeks"],
            }
        },
    )
    llm.summaries.append(
        {
            "reason_for_visit": "Knee pain",
            "symptoms": [],
            "history": "",
            "relevant_record": [],
            "test_results": [],
            "advice_given": "",
            "questions_for_doctor": [],
        }
    )
    await make_summary(llm, settings, store, "u1", UI, ["doc-1"])
    (call,) = llm.calls_for("visit_summary")
    text = call["contents"][0]["parts"][0]["text"]
    assert "<conversation>\nPatient: My knee hurts after running" in text
    assert "<health_record>\nAllergies: ibuprofen (hives)" in text
    assert "- WBC: 11.8 10^9/L (range 4.0-10.0) [high]" in text and "Repeat in 4 weeks" in text
    assert "ibuprofen" not in call["system"]  # never in the system instruction (invariant 8)


def test_the_printable_page_escapes_everything_and_says_what_it_is():
    s = VisitSummary(
        reason_for_visit="<script>alert(1)</script> knee pain",
        symptoms=[SymptomLine(symptom="Knee pain", since="1 week", severity="4/10", details="")],
        history="Started running.",
        relevant_record=["Allergy: ibuprofen (hives)"],
        test_results=[],
        advice_given="Primary care within a few days (AI guidance).",
        questions_for_doctor=["Should I stop running?"],
    )
    page = render_html(s, generated=datetime(2026, 11, 28, tzinfo=UTC))
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert "Prepared November 28, 2026" in page and "not a medical record or a diagnosis" in page
    assert "<td>4/10</td>" in page and "None mentioned." in page  # empty test results
    assert "Name:" in page and "Date of birth:" in page  # blanks to fill in by hand
