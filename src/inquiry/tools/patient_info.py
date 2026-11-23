"""`save_patient_info`: add a stable health fact to the patient's health record, only
with their consent. List sections (allergies, medications, ...) gain an entry; one-value
sections (age range, sex, pregnancy status) are replaced.

Flow: the model calls it → `{agent}_confirm` runs `precheck` (no side effects) and, unless
the fact is already on file, `interrupt()`s with `confirm_payload` → the API resumes with
the patient's yes/no → `{agent}_tools` runs this handler with the recorded decision.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from inquiry.memory.long_term import (
    FIELD_LABELS,
    SINGLE_VALUE,
    ProfileField,
    RecordFull,
    add_entry,
    list_entries,
    same_text,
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


async def _precheck(args: Any, ctx: ToolContext) -> Decision | None:
    store = ctx.runtime.store
    if store is None:
        return None
    entries = await list_entries(store, ctx.runtime.context.user_id)
    if any(e.section == args.field and same_text(e.text, args.value) for e in entries):
        return "unchanged"  # already in the record: don't bother the patient again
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
    try:
        await add_entry(
            store,
            ctx.runtime.context.user_id,
            args.field,
            args.value,
            source="patient_confirmed",
            evidence=args.evidence,
            session_id=ctx.runtime.context.session_id,
        )
    except RecordFull:
        return ToolResult(
            error="The patient's health record is full; nothing was saved. They can remove "
            "old entries on the Health record page."
        )
    verb = "Set" if args.field in SINGLE_VALUE else "Added"
    return ToolResult(
        output=f"Saved to the health record with the patient's consent. {verb} "
        f"{label}: {args.value}."
    )


SAVE_PATIENT_INFO = Tool(
    name="save_patient_info",
    description=(
        "Ask to add a stable health fact the patient clearly stated about THEMSELVES "
        "(an allergy, a chronic condition, a regular medication, a past surgery, pregnancy "
        "status, family history, age range, sex) to their health record, so future visits "
        "can use it. The patient is asked to confirm before anything is saved. One fact per "
        "call; a second allergy or medication is a second call, not a replacement. Never "
        "save symptoms of the current illness, guesses, or facts about other people."
    ),
    args_model=SavePatientInfoArgs,
    handler=_save,
    needs_confirmation=True,
    precheck=_precheck,
    confirm_payload=_payload,
)
