"""Tiny dependency-free PDF writer for SYNTHETIC test reports (text only, Helvetica).

Never use real patient data. Produces valid PDF 1.4 with correct xref offsets, readable
by pypdf and by Gemini.
"""

from __future__ import annotations


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_pdf(pages: list[list[str]], *, font_size: int = 11) -> bytes:
    objects: list[bytes] = []

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # placeholders, filled once page ids are known
    pages_id = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    kids: list[int] = []
    for lines in pages:
        ops = [f"BT /F1 {font_size} Tf 56 760 Td {font_size + 5} TL"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1", "replace")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        kids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 612 792] "
                b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
                % (pages_id, font, content)
            )
        )
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_id
    objects[pages_id - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (
        b" ".join(b"%d 0 R" % k for k in kids),
        len(kids),
    )

    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        catalog,
        xref,
    )
    return bytes(out)


CBC_REPORT = [
    [
        "Riverside Community Lab - SYNTHETIC TEST REPORT (not a real patient)",
        "Report: Complete Blood Count (CBC)",
        "Collected: 2026-11-02",
        "",
        "Test                          Result   Unit      Reference range   Flag",
        "White blood cell count (WBC)  11.8     10^9/L    4.0 - 10.0        H",
        "Hemoglobin                    11.2     g/dL      12.0 - 15.5       L",
        "Platelets                     250      10^9/L    150 - 400",
        "Neutrophils                   72       %         40 - 75",
    ],
    [
        "Comments:",
        "Mild leukocytosis and mild anemia. Recommend repeat CBC in 4 weeks.",
        "Reviewed by: Laboratory staff (synthetic)",
    ],
]

LIPID_REPORT = [
    [
        "Northside Medical Lab - SYNTHETIC TEST REPORT (not a real patient)",
        "Report: Lipid Panel",
        "Collected: 2026-10-15",
        "",
        "Test                 Result   Unit     Reference range",
        "Total cholesterol    6.1      mmol/L   < 5.2",
        "LDL cholesterol      4.2      mmol/L   < 3.4",
        "HDL cholesterol      1.3      mmol/L   > 1.0",
        "Triglycerides        1.6      mmol/L   < 1.7",
    ]
]

INVOICE = [
    [
        "ACME Garden Supplies - INVOICE #4471 (synthetic)",
        "2 x Watering can          $24.00",
        "1 x Hose 15 m             $31.50",
        "Total due                 $55.50",
    ]
]
