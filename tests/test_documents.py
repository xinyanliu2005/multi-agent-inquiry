"""Phase 4: upload validation, extraction pipeline, report tools, attachments in the graph."""

from __future__ import annotations

import base64
import io
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from pypdf import PdfWriter

from conftest import FakeDocs, FakeLLM, call_turn, cfg, ctx, text_turn
from inquiry.documents.pipeline import ensure_uploaded, process_document
from inquiry.documents.validate import UploadError, safe_filename, validate_pdf
from inquiry.llm.client import GeminiClient, LLMError
from inquiry.memory.long_term import reports_ns
from pdfgen import CBC_REPORT, INVOICE, make_pdf

CBC_EXTRACTION = {
    "is_medical_report": True,
    "report_type": "Complete blood count",
    "report_date": "2026-11-02",
    "institution": "Riverside Community Lab",
    "lab_results": [
        {
            "name": "White blood cell count (WBC)",
            "value": "11.8",
            "unit": "10^9/L",
            "reference_range": "4.0 - 10.0",
            "flag": "high",
            "page": 1,
        },
        {
            "name": "Hemoglobin",
            "value": "11.2",
            "unit": "g/dL",
            "reference_range": "12.0 - 15.5",
            "flag": "low",
            "page": 1,
        },
        {
            "name": "Platelets",
            "value": "250",
            "unit": "10^9/L",
            "reference_range": "150 - 400",
            "flag": "normal",
            "page": 1,
        },
    ],
    "findings": [],
    "impressions": ["Mild leukocytosis and mild anemia."],
    "medications": [],
    "follow_up": ["Repeat CBC in 4 weeks."],
    "summary": "A blood count was done. White cells are slightly high and hemoglobin is "
    "slightly low.",
}
NOT_MEDICAL = {
    **CBC_EXTRACTION,
    "is_medical_report": False,
    "lab_results": [],
    "impressions": [],
    "follow_up": [],
    "summary": "",
}


# --- validation ------------------------------------------------------------------------


def test_valid_pdf_and_filename_sanitizing():
    pdf = validate_pdf(make_pdf(CBC_REPORT), "../../x/<Jane> labs.pdf", max_mb=10, max_pages=30)
    assert pdf.pages == 2 and len(pdf.sha256) == 64
    assert pdf.filename == "Jane_ labs.pdf"
    assert safe_filename(None) == "report.pdf"
    assert safe_filename("scan") == "scan.pdf"


def _encrypted_pdf() -> bytes:
    w = PdfWriter()
    w.add_blank_page(612, 792)
    w.encrypt("secret")
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("data", "status"),
    [
        (b"", 400),
        (b"GIF89a not a pdf", 415),
        (b"%PDF-1.4 garbage that is not a pdf", 422),
        (_encrypted_pdf(), 422),
        (make_pdf([["x"]] * 31), 413),
        (b"%PDF-" + b"0" * (2 * 1024 * 1024), 413),
    ],
    ids=["empty", "not-pdf", "corrupt", "encrypted", "too-many-pages", "too-big"],
)
def test_invalid_uploads_are_rejected(data: bytes, status: int):
    with pytest.raises(UploadError) as ei:
        validate_pdf(data, "f.pdf", max_mb=1, max_pages=30)
    assert ei.value.status == status


# --- pipeline --------------------------------------------------------------------------


async def _doc(docs: FakeDocs, user: str = "u1", pages: list[list[str]] | None = None):
    data = make_pdf(pages or CBC_REPORT)
    return await docs.create(
        user_id=user, session_id=None, filename="cbc.pdf", sha256="x", pages=2, content=data
    )


async def test_extraction_stores_report_and_marks_ready(fake_llm: FakeLLM, docs, store, settings):
    doc = await _doc(docs)
    fake_llm.extractions.append(CBC_EXTRACTION)
    status = await process_document(
        doc.id, "u1", repo=docs, store=store, llm=fake_llm, settings=settings
    )
    assert status == "ready" and docs.rows[doc.id].status == "ready"
    item = await store.aget(reports_ns("u1"), str(doc.id))
    assert item is not None and item.value["extraction"]["lab_results"][0]["flag"] == "high"
    assert item.value["filename"] == "cbc.pdf"
    # Uploaded under the document id, never the (possibly identifying) filename.
    assert fake_llm.uploads == [
        {
            "bytes": len(docs.rows[doc.id].content or b""),
            "mime_type": "application/pdf",
            "display_name": f"report-{doc.id}",
        }
    ]
    call = fake_llm.calls_for("extraction")[0]
    assert call["contents"][0]["parts"][0] == {
        "file_data": {"file_uri": "https://fake.example/files/f1", "mime_type": "application/pdf"}
    }
    assert docs.rows[doc.id].file_name == "files/f1"


async def test_non_medical_document_fails_cleanly(fake_llm: FakeLLM, docs, store, settings):
    doc = await _doc(docs, pages=INVOICE)
    fake_llm.extractions.append(NOT_MEDICAL)
    assert (
        await process_document(
            doc.id, "u1", repo=docs, store=store, llm=fake_llm, settings=settings
        )
        == "failed"
    )
    assert "doesn't look like a medical" in (docs.rows[doc.id].error or "")
    assert await store.aget(reports_ns("u1"), str(doc.id)) is None


async def test_llm_errors_become_friendly_failures(fake_llm: FakeLLM, docs, store, settings):
    doc = await _doc(docs)
    fake_llm.extractions.append(LLMError("config", "no key"))
    await process_document(doc.id, "u1", repo=docs, store=store, llm=fake_llm, settings=settings)
    assert docs.rows[doc.id].status == "failed"
    assert "isn't configured" in (docs.rows[doc.id].error or "")


async def test_ensure_uploaded_reuses_fresh_and_refreshes_expired(fake_llm: FakeLLM, docs):
    doc = await _doc(docs)
    await docs.set_file(
        doc.id,
        uri="https://fake.example/files/old",
        name="files/old",
        expires_at=datetime.now(UTC) + timedelta(hours=20),
    )
    fresh = await ensure_uploaded(docs.rows[doc.id], docs, fake_llm)
    assert fresh.name == "files/old" and fake_llm.uploads == []
    await docs.set_file(
        doc.id,
        uri="https://fake.example/files/old",
        name="files/old",
        expires_at=datetime.now(UTC) + timedelta(minutes=2),
    )  # near expiry
    renewed = await ensure_uploaded(docs.rows[doc.id], docs, fake_llm)
    assert renewed.name == "files/f1" and docs.rows[doc.id].file_name == "files/f1"


async def test_on_vertex_the_pdf_goes_inline_and_old_files_api_refs_are_ignored(
    fake_llm: FakeLLM, docs
):
    """Vertex AI has no Files API. A reference left from the Gemini API (before switching
    backends) would 404 there, so the stored bytes are sent inline instead, and nothing
    is written back to the documents row."""
    doc = await _doc(docs)
    await docs.set_file(
        doc.id,
        uri="https://fake.example/files/old",
        name="files/old",
        expires_at=datetime.now(UTC) + timedelta(hours=20),
    )
    fake_llm.files_api = False
    sent = await ensure_uploaded(docs.rows[doc.id], docs, fake_llm)
    assert sent.data == docs.rows[doc.id].content and sent.name == ""
    assert sent.part() == {"inline_data": {"data": sent.data, "mime_type": "application/pdf"}}
    assert docs.rows[doc.id].file_name == "files/old"  # untouched


# --- report tools in the graph ----------------------------------------------------------


async def _ready_report(docs: FakeDocs, store, user: str = "u1"):
    doc = await _doc(docs, user=user)
    await docs.set_status(doc.id, "ready")
    await store.aput(
        reports_ns(user),
        str(doc.id),
        {
            "document_id": str(doc.id),
            "filename": "cbc.pdf",
            "pages": 2,
            "extraction": CBC_EXTRACTION,
        },
    )
    return doc


def attach(doc_id: Any, text: str = "Please explain my report.") -> dict[str, Any]:
    return {
        "turn_input": {
            "text": text,
            "attachments": [{"id": str(doc_id), "filename": "cbc.pdf", "pages": 2}],
        }
    }


async def test_attachment_turn_goes_to_results_guide_and_reads_report(
    graph, fake_llm: FakeLLM, docs, store
):
    doc = await _ready_report(docs, store)
    fake_llm.reply(
        "report",
        call_turn("get_report", {"document_id": str(doc.id)}),
        text_turn("Two results are outside the range: WBC 11.8 (p. 1) and hemoglobin 11.2 (p. 1)."),
    )
    state = await graph.ainvoke(attach(doc.id), cfg(), context=ctx())
    assert state["route"] == {"agent": "report", "risk_level": "unknown", "reason": "attachment"}
    assert fake_llm.calls_for("supervisor") == []  # deterministic: no router call
    parts = [p["text"] for p in state["messages"][0]["parts"]]
    assert parts[0].startswith("<patient_context>")
    assert parts[1].startswith("<attached_documents>") and str(doc.id) in parts[1]
    assert parts[2].startswith("<attached_reports>") and "Hemoglobin" in parts[2]  # prefetched
    assert state["message_meta"][0]["attachments"] == [{"id": str(doc.id), "filename": "cbc.pdf"}]
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert out["extraction"]["lab_results"][1]["name"] == "Hemoglobin"


async def test_get_report_cannot_read_another_users_report(graph, fake_llm: FakeLLM, docs, store):
    other = await _ready_report(docs, store, user="someone-else")
    fake_llm.route("report").reply(
        "report", call_turn("get_report", {"document_id": str(other.id)}), text_turn("Sorry.")
    )
    state = await graph.ainvoke(
        {"turn_input": {"text": "explain report", "attachments": []}}, cfg(), context=ctx()
    )
    err = state["messages"][2]["parts"][0]["function_response"]["response"]["error"]
    assert "No processed report" in err


async def test_get_report_lists_reports_when_no_id(graph, fake_llm: FakeLLM, docs, store):
    doc = await _ready_report(docs, store)
    fake_llm.route("report").reply("report", call_turn("get_report", {}), text_turn("..."))
    state = await graph.ainvoke(
        {"turn_input": {"text": "my last report?", "attachments": []}}, cfg(), context=ctx()
    )
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert out["reports"][0]["document_id"] == str(doc.id)
    assert out["reports"][0]["report_type"] == "Complete blood count"


async def test_ask_report_queries_the_pdf_in_a_side_call(graph, fake_llm: FakeLLM, docs, store):
    doc = await _ready_report(docs, store)
    fake_llm.texts.append("The comment says to repeat the CBC in 4 weeks (p. 2).")
    fake_llm.reply(
        "report",
        call_turn(
            "ask_report", {"document_id": str(doc.id), "question": "What does the comment say?"}
        ),
        text_turn("Your lab suggests repeating the test in 4 weeks (p. 2)."),
    )
    state = await graph.ainvoke(attach(doc.id), cfg(), context=ctx())
    out = state["messages"][2]["parts"][0]["function_response"]["response"]["output"]
    assert out["answer"].endswith("(p. 2).")
    (side,) = fake_llm.calls_for("ask_report")
    parts = side["contents"][0]["parts"]
    assert "file_data" in parts[0] and parts[1] == {"text": "What does the comment say?"}
    # The PDF never entered the shared history.
    assert not any("file_data" in p for m in state["messages"] for p in m["parts"])


async def test_ask_report_rejects_foreign_or_unready_documents(
    graph, fake_llm: FakeLLM, docs, store
):
    foreign = await _ready_report(docs, store, user="someone-else")
    pending = await _doc(docs)  # still "processing"
    turn = call_turn("ask_report", {"document_id": str(foreign.id), "question": "what?"})
    turn.content["parts"].append(
        {
            "function_call": {
                "id": "c2",
                "name": "ask_report",
                "args": {"document_id": str(pending.id), "question": "what?"},
            }
        }
    )
    turn.content["parts"].append(
        {
            "function_call": {
                "id": "c3",
                "name": "ask_report",
                "args": {"document_id": "not-a-uuid", "question": "what?"},
            }
        }
    )
    fake_llm.route("report").reply("report", turn, text_turn("..."))
    state = await graph.ainvoke(
        {"turn_input": {"text": "explain", "attachments": []}}, cfg(), context=ctx()
    )
    errs = [p["function_response"]["response"]["error"] for p in state["messages"][2]["parts"]]
    assert "No document with that id" in errs[0]
    assert "isn't ready" in errs[1]
    assert "valid document id" in errs[2]
    assert fake_llm.calls_for("ask_report") == []


# --- GeminiClient: files + generate_text over a mocked transport -------------------------


def _client(handler) -> GeminiClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return GeminiClient(api_key="k", http_client=http, retry_attempts=1)


async def test_upload_file_uses_resumable_protocol():
    seen: list[tuple[str, dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), dict(request.headers)))
        command = request.headers.get("x-goog-upload-command", "")
        if "finalize" in command:
            return httpx.Response(
                200,
                headers={"x-goog-upload-status": "final"},
                json={
                    "file": {
                        "name": "files/abc",
                        "uri": "https://generativelanguage.googleapis.com/v1beta/files/abc",
                        "mimeType": "application/pdf",
                        "state": "ACTIVE",
                        "expirationTime": "2026-11-23T10:00:00Z",
                    }
                },
            )
        return httpx.Response(
            200, headers={"x-goog-upload-url": "https://upload.example/s1"}, json={}
        )

    f = await _client(handler).upload_file(
        data=b"%PDF-1.4 x", mime_type="application/pdf", display_name="report-1"
    )
    assert f.name == "files/abc" and f.uri.endswith("/files/abc")
    assert f.expires_at is not None and f.expires_at.year == 2026
    assert f.part() == {"file_data": {"file_uri": f.uri, "mime_type": "application/pdf"}}
    assert "upload" in seen[0][0] and seen[-1][0].startswith("https://upload.example/s1")


async def test_vertex_backend_targets_the_project_and_sends_pdfs_inline():
    from google.oauth2.credentials import Credentials

    from inquiry.config import Settings

    seen: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), json.loads(request.content)))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {"role": "model", "parts": [{"text": "Normal (p. 1)."}]},
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    s = Settings(_env_file=None, gemini_backend="vertex", vertex_project="demo-project")  # type: ignore[call-arg]
    assert s.llm_configured and s.genai_client_args() == {
        "vertexai": True,
        "project": "demo-project",
        "location": "global",
    }
    assert not GeminiClient.from_settings(s).files_api
    # A key alone doesn't count once the backend is Vertex (no silent fallback to it).
    keyed = Settings(_env_file=None, gemini_backend="vertex", gemini_api_key="k")  # type: ignore[call-arg]
    assert not keyed.llm_configured and not GeminiClient.from_settings(keyed).configured

    client = GeminiClient(
        api_key=None,
        vertex_project="demo-project",
        vertex_credentials=Credentials(token="t"),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        retry_attempts=1,
    )
    assert client.configured and not client.files_api
    pdf = b"%PDF-1.4 synthetic"
    up = await client.upload_file(data=pdf, mime_type="application/pdf", display_name="report-x")
    assert seen == []  # no upload request: there is no Files API on Vertex
    text = await client.generate_text(
        label="t",
        model="gemini-3.5-flash-lite",
        system="s",
        contents=[{"role": "user", "parts": [up.part(), {"text": "q"}]}],
        thinking="low",
    )
    assert text == "Normal (p. 1)."
    url, body = seen[0]
    assert (
        url.startswith("https://aiplatform.googleapis.com/")
        and "/projects/demo-project/locations/global/publishers/google/models/" in url
    )
    inline = body["contents"][0]["parts"][0]["inlineData"]
    assert base64.b64decode(inline["data"]) == pdf
    await client.delete_file(up.name)  # nothing to delete
    assert len(seen) == 1


async def test_vertex_without_usable_credentials_is_a_config_error():
    from google.oauth2.credentials import Credentials

    client = GeminiClient(
        api_key=None,
        vertex_project="demo-project",
        vertex_credentials=Credentials(token=None),  # can't refresh: like a missing ADC
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500))),
        retry_attempts=1,
    )
    with pytest.raises(LLMError) as ei:
        await client.generate_text(
            label="t",
            model="m",
            system="s",
            contents=[{"role": "user", "parts": [{"text": "q"}]}],
            thinking="low",
        )
    assert ei.value.kind == "config"


async def test_generate_text_and_blocked_detection():
    def ok(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        # The SDK camel-cases the part key but sends inner keys as given (snake_case);
        # Google's JSON parser accepts both spellings. Same output for typed Parts.
        file_data = body["contents"][0]["parts"][0]["fileData"]
        assert (file_data.get("fileUri") or file_data.get("file_uri")) == "https://f/1"
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Repeat in 4 weeks (p. 2)."}],
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        )

    contents = [
        {
            "role": "user",
            "parts": [
                {"file_data": {"file_uri": "https://f/1", "mime_type": "application/pdf"}},
                {"text": "q"},
            ],
        }
    ]
    text = await _client(ok).generate_text(
        label="t", model="m", system="s", contents=contents, thinking="medium"
    )
    assert text == "Repeat in 4 weeks (p. 2)."

    def blocked(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"candidates": [{"finishReason": "SAFETY"}]})

    with pytest.raises(LLMError) as ei:
        await _client(blocked).generate_text(
            label="t", model="m", system="s", contents=contents, thinking="low"
        )
    assert ei.value.kind == "blocked"


def test_extraction_eval_scorer_on_a_perfect_answer():
    """Guards evals/run_extraction.py: a correct extraction scores 100%."""
    import importlib.util
    from pathlib import Path

    from inquiry.documents.schema import MedicalReport

    path = Path(__file__).parents[1] / "evals" / "run_extraction.py"
    spec = importlib.util.spec_from_file_location("run_extraction", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    case = json.loads((path.parent / "extraction.jsonl").read_text().splitlines()[0])
    report = MedicalReport.model_validate(
        {
            **CBC_EXTRACTION,
            "lab_results": [
                *CBC_EXTRACTION["lab_results"],
                {
                    "name": "Neutrophils",
                    "value": "72",
                    "unit": "%",
                    "reference_range": "40 - 75",
                    "flag": "normal",
                    "page": 1,
                },
            ],
        }
    )
    checks = mod.score(case, report)
    assert checks and all(ok for _, ok, _ in checks), checks
