"""Document processing: Files API upload (re-upload on expiry; inline on Vertex AI) and extraction.

PDFs never enter the shared conversation history (Files API uploads expire after 48 h and
history is append-only). They are only attached to stateless sub-calls: extraction here,
and `ask_report` in tools/reports.py.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph.store.base import BaseStore

from inquiry import prompts
from inquiry.config import Settings
from inquiry.db.documents import Document, DocumentRepo
from inquiry.documents.schema import MedicalReport
from inquiry.llm.client import LLMClient, LLMError, UploadedFile
from inquiry.memory.long_term import reports_ns

log = logging.getLogger(__name__)

EXTRACTION_PROMPT = prompts.load("extraction", with_safety=False)
REUPLOAD_MARGIN = timedelta(minutes=10)

FAILURE_MESSAGES = {
    "config": "The AI service isn't configured yet.",
    "quota": "The AI service is at its usage limit. Please try again later.",
    "unavailable": "The AI service is temporarily unavailable. Please try again.",
    "blocked": "This document couldn't be processed.",
}


def _fresh(doc: Document, now: datetime) -> bool:
    if not doc.file_uri or not doc.file_name:
        return False
    return doc.file_expires_at is None or doc.file_expires_at - REUPLOAD_MARGIN > now


async def ensure_uploaded(doc: Document, repo: DocumentRepo, llm: LLMClient) -> UploadedFile:
    """Return a usable file reference, uploading (again) if missing or near expiry. On
    Vertex AI (no Files API) it is the stored bytes, sent inline. `doc` must have been
    loaded with_content=True."""
    now = datetime.now(UTC)
    if llm.files_api and _fresh(doc, now):
        assert doc.file_uri and doc.file_name
        return UploadedFile(doc.file_uri, doc.file_name, doc.mime_type, doc.file_expires_at)
    if doc.content is None:
        raise ValueError("document content not loaded")
    # Display name is the document id, not the filename (which may contain a patient name).
    uploaded = await llm.upload_file(
        data=doc.content, mime_type=doc.mime_type, display_name=f"report-{doc.id}"
    )
    if not uploaded.name:  # inline (Vertex AI): nothing to remember
        return uploaded
    await repo.set_file(
        doc.id, uri=uploaded.uri, name=uploaded.name, expires_at=uploaded.expires_at
    )
    return uploaded


def report_record(doc: Document, report: MedicalReport) -> dict[str, Any]:
    return {
        "document_id": str(doc.id),
        "filename": doc.filename,
        "pages": doc.pages,
        "uploaded_at": doc.created_at.isoformat(),
        "extraction": report.model_dump(),
    }


async def process_document(
    doc_id: Any,
    user_id: str,
    *,
    repo: DocumentRepo,
    store: BaseStore,
    llm: LLMClient,
    settings: Settings,
) -> str:
    """Upload + extract one document. Returns the final status ("ready" | "failed")."""
    doc = await repo.get(user_id, doc_id, with_content=True)
    if doc is None:
        return "failed"
    try:
        uploaded = await ensure_uploaded(doc, repo, llm)
        report = await llm.generate_json(
            label="extraction",
            model=settings.model_for("extraction"),
            system=EXTRACTION_PROMPT,
            contents=[
                {
                    "role": "user",
                    "parts": [uploaded.part(), {"text": "Extract this report."}],
                }
            ],
            schema=MedicalReport,
            thinking=settings.thinking_for("extraction"),
        )
    except LLMError as e:
        log.warning("extraction failed doc=%s kind=%s", doc.id, e.kind)
        message = FAILURE_MESSAGES.get(e.kind, "This document couldn't be read. Please try again.")
        await repo.set_status(doc.id, "failed", message)
        return "failed"
    except Exception:
        log.exception("extraction crashed doc=%s", doc.id)
        await repo.set_status(doc.id, "failed", "Something went wrong while reading this report.")
        return "failed"

    if not report.is_medical_report:
        await repo.set_status(
            doc.id, "failed", "This file doesn't look like a medical lab or exam report."
        )
        return "failed"
    await store.aput(reports_ns(user_id), str(doc.id), report_record(doc, report))
    await repo.set_status(doc.id, "ready")
    log.info(
        "extraction ready doc=%s results=%d flagged=%d",
        doc.id,
        len(report.lab_results),
        len(report.flagged),
    )
    return "ready"


async def delete_document_everywhere(
    doc: Document, *, user_id: str, store: BaseStore | None, llm: LLMClient
) -> None:
    """Best-effort cleanup of a document's Files API upload and stored extraction.
    (The row itself is deleted by the caller.)"""
    if doc.file_name:
        try:
            await llm.delete_file(doc.file_name)
        except LLMError as e:
            log.warning("files.delete failed doc=%s kind=%s (expires on its own)", doc.id, e.kind)
    if store is not None:
        await store.adelete(reports_ns(user_id), str(doc.id))
