"""Upload validation: is this a readable, reasonably sized PDF? Content is never trusted."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class UploadError(ValueError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class ValidPdf:
    filename: str
    pages: int
    sha256: str


_UNSAFE = re.compile(r"[^\w.\- ()]+")


def safe_filename(name: str | None) -> str:
    """Display-safe filename: no paths, control or markup characters, bounded length.
    (Filenames are user-controlled and later appear in model context as data.)"""
    base = (name or "report.pdf").replace("\\", "/").rsplit("/", 1)[-1]
    base = _UNSAFE.sub("_", base).strip(" ._") or "report"
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base[-80:]


def validate_pdf(data: bytes, filename: str | None, *, max_mb: int, max_pages: int) -> ValidPdf:
    if not data:
        raise UploadError(400, "The file is empty.")
    if len(data) > max_mb * 1024 * 1024:
        raise UploadError(413, f"The file is larger than {max_mb} MB.")
    if not data[:1024].lstrip().startswith(b"%PDF-"):
        raise UploadError(415, "Only PDF files can be uploaded.")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise UploadError(
                422, "This PDF is password-protected. Please upload an unlocked copy."
            )
        pages = len(reader.pages)
    except UploadError:
        raise
    except (PdfReadError, ValueError, KeyError, TypeError, OSError) as e:
        raise UploadError(422, "This PDF couldn't be read. Is the file damaged?") from e
    if pages == 0:
        raise UploadError(422, "This PDF has no pages.")
    if pages > max_pages:
        raise UploadError(
            413, f"Reports can have at most {max_pages} pages (this one has {pages})."
        )
    return ValidPdf(
        filename=safe_filename(filename), pages=pages, sha256=hashlib.sha256(data).hexdigest()
    )
