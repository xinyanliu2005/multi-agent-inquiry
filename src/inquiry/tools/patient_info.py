"""`save_patient_info`: remember a stable health fact, only with the patient's consent.

Flow: the model calls it → `{agent}_confirm` runs `precheck` (no side effects) and, unless
the fact is already on file, `interrupt()`s with `confirm_payload` → the API resumes with
the patient's yes/no → `{agent}_tools` runs this handler with the recorded decision.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from inquiry.memory.long_term import (
    FIELD_LABELS,
    ProfileField,
    get_profile_fact,
    save_profile_fact,
)
from inquiry.tools.base import Decision, Tool, ToolContext, ToolResult


class SavePatientInfoArgs(BaseModel):
    # No user id here on purpose: the namespace comes from RunContext (invariant 7), and
    # extra="forbid" rejects any attempt by the model to pass one.
    model_config = ConfigDict(extra="forbid")
    field: ProfileField = Field(description="Which profile field this fact belongs to.")
    value: str = Field(
        min_length=1,
        max_length=200,
        description="The fact, short and in the patient's terms, e.g. 'penicillin (rash)'.",
    )
    evidence: str = Field(
        min_length=1,
        max_length=300,
        description="The patient's own words in this conversation that state the fact.",
    )


def _same(a: str, b: str) -> bool:
    return " ".join(a.lower().split()) == " ".join(b.lower().split())


async def _precheck(args: Any, ctx: ToolContext) -> Decision | None:
    store = ctx.runtime.store
    if store is None:
        return None
    existing = await get_profile_fact(store, ctx.runtime.context.user_id, args.field)
    if existing and _same(str(existing.get("value", "")), args.value):
        return "unchanged"  # already on file: don't bother the patient again
    return None


def _payload(args: Any) -> dict[str, Any]:
    return {
        "type": "confirm_save",
        "field": args.field,
        "label": FIELD_LABELS.get(args.field, args.field),
        "value": args.value,
    }


async def _save(args: Any, ctx: ToolContext) -> ToolResult:
    label = FIELD_LABELS.get(args.field, args.field)
    if ctx.decision is None:
        return ToolResult(error="No patient confirmation was recorded; nothing was saved.")
    if ctx.decision == "declined":
        return ToolResult(
            output="The patient declined. Nothing was saved. Do not ask to save it again "
            "in this conversation."
        )
    if ctx.decision == "unchanged":
        return ToolResult(output=f"Already on file: {label} = {args.value}. Nothing changed.")
    store = ctx.runtime.store
    if store is None:
        return ToolResult(error="Memory is not available right now; nothing was saved.")
    await save_profile_fact(
        store,
        ctx.runtime.context.user_id,
        args.field,
        args.value,
        evidence=args.evidence,
        session_id=ctx.runtime.context.session_id,
    )
    return ToolResult(output=f"Saved with the patient's consent: {label} = {args.value}.")


SAVE_PATIENT_INFO = Tool(
    name="save_patient_info",
    description=(
        "Ask to remember a stable health fact the patient clearly stated about THEMSELVES "
        "(allergies, chronic conditions, regular medications, past surgeries, pregnancy "
        "status, family history, age range, sex), so future visits can use it. The patient "
        "is asked to confirm before anything is saved. One fact per call. Never save "
        "symptoms of the current illness, guesses, or facts about other people."
    ),
    args_model=SavePatientInfoArgs,
    handler=_save,
    needs_confirmation=True,
    precheck=_precheck,
    confirm_payload=_payload,
)
