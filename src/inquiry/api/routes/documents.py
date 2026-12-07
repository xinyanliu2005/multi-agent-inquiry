"""Report uploads.

POST   /api/documents        multipart PDF (+ optional session_id) → 202 {id, status}
GET    /api/documents        the user's documents
GET    /api/documents/{id}   status, error, and the extraction once ready
GET    /api/documents/{id}/file  the original PDF (download)
DELETE /api/documents/{id}   remove the PDF, its Files API upload and its extraction

Extraction runs in a background task (tracked with chat turns, so shutdown waits for it).
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile

from inquiry.api.deps import AppDeps, Deps, User, rate_limited
from inquiry.db.documents import Document
from inquiry.documents.pipeline import delete_document_everywhere, process_document
from inquiry.documents.validate import UploadError, validate_pdf
from inquiry.memory.long_term import reports_ns

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api/documents", tags=["documents"])


def public(doc: Document, extraction: dict[str, Any] | None = None) -> dict[str, Any]:
    out = doc.model_dump(
        mode="json",
        include={"id", "session_id", "filename", "pages", "status", "error", "created_at"},
    )
    if extraction is not None:
        out["extraction"] = extraction
    return out


def start_processing(deps: AppDeps, doc_id: uuid.UUID, user: str) -> None:
    task = asyncio.create_task(
        process_document(
            doc_id,
            user,
            repo=deps.documents,
            store=deps.store,
            llm=deps.llm,
            settings=deps.settings,
        )
    )
    deps.runs.add(task)
    task.add_done_callback(deps.runs.discard)


@router.post("", status_code=202, dependencies=[rate_limited("uploads")])
async def upload(
    deps: Deps,
    user: User,
    file: Annotated[UploadFile, File()],
    session_id: Annotated[uuid.UUID | None, Form()] = None,
) -> dict[str, Any]:
    if session_id is not None and await deps.sessions.get(user, session_id) is None:
        raise HTTPException(404, "session not found")
    limit = deps.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)  # never read more than the cap
    try:
        pdf = validate_pdf(
            data,
            file.filename,
            max_mb=deps.settings.max_upload_mb,
            max_pages=deps.settings.max_pdf_pages,
        )
    except UploadError as e:
        raise HTTPException(e.status, e.message) from e
    doc = await deps.documents.create(
        user_id=user,
        session_id=session_id,
        filename=pdf.filename,
        sha256=pdf.sha256,
        pages=pdf.pages,
        content=data,
    )
    start_processing(deps, doc.id, user)
    log.info("document uploaded id=%s pages=%d bytes=%d", doc.id, pdf.pages, len(data))
    return public(doc)


@router.get("")
async def list_documents(deps: Deps, user: User) -> list[dict[str, Any]]:
    return [public(d) for d in await deps.documents.list_for_user(user)]


@router.get("/{doc_id}")
async def get_document(doc_id: uuid.UUID, deps: Deps, user: User) -> dict[str, Any]:
    doc = await deps.documents.get(user, doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    extraction = None
    if doc.status == "ready":
        item = await deps.store.aget(reports_ns(user), str(doc.id))
        extraction = item.value.get("extraction") if item else None
    return public(doc, extraction)


@router.get("/{doc_id}/file")
async def download(doc_id: uuid.UUID, deps: Deps, user: User) -> Response:
    doc = await deps.documents.get(user, doc_id, with_content=True)
    if doc is None or doc.content is None:
        raise HTTPException(404, "document not found")
    name = quote(doc.filename or "report.pdf")
    return Response(
        doc.content,
        media_type="application/pdf",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"},
    )


@router.delete("/{doc_id}", status_code=204)
async def delete_document(doc_id: uuid.UUID, deps: Deps, user: User) -> Response:
    doc = await deps.documents.get(user, doc_id)
    if doc is None:
        raise HTTPException(404, "document not found")
    await delete_document_everywhere(doc, user_id=user, store=deps.store, llm=deps.llm)
    await deps.documents.delete(user, doc_id)
    return Response(status_code=204)
