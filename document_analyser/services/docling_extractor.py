"""Extraction through `lens-extract` (Docling), selected with EXTRACTOR=docling.

Returns the same shape as the legacy extractor (`full_text`, `pages`,
`total_pages`, `layout`) so existing callers keep working, and adds the unit
table (`spans`) and the extraction record (`extraction`).

`full_text` is the non-empty pages joined by a blank line, as before. Inside a
page, units are separated by a blank line and the rows of one table by a line
break. A unit that continues on the next page is split at the page break, and
its entry in `spans` lists each piece.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from document_analyser.core.config import settings

DOCLING_MIME_TYPES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
DOCLING_SUFFIXES = {".pdf", ".docx", ".pptx", ".xlsx"}
HEADING_LABELS = {"title", "section_header"}
UNIT_SEP = "\n\n"
ROW_SEP = "\n"


def enabled() -> bool:
    return settings.EXTRACTOR == "docling"


def _cache_dir(extract_settings: Any) -> Path:
    if settings.EXTRACT_CACHE_DIR:
        root = Path(settings.EXTRACT_CACHE_DIR)
    else:
        from platformdirs import user_cache_dir

        root = Path(user_cache_dir("document-analyser")) / "extractions"
    mode = extract_settings.resolved_mode()
    where = "local"
    if mode == "remote":
        from urllib.parse import urlsplit

        where = urlsplit(extract_settings.server_url).netloc.replace(":", "_")
    return root / f"{mode}-{where}"


def extract_document(content: bytes, filename: str) -> Any:
    """Extract once per file and extractor; later calls read the stored result."""
    try:
        from lens_extract import ExtractedDocument, Settings, extract
    except ImportError as e:
        raise RuntimeError(
            "EXTRACTOR=docling needs the lens-extract package: "
            "install document-analyser[docling]"
        ) from e

    extract_settings = Settings.from_env()
    directory = _cache_dir(extract_settings)
    stem = hashlib.sha256(content).hexdigest()
    stored = directory / f"{stem}.extract.json"
    if stored.exists():
        return ExtractedDocument.load(stored)
    doc = extract(content, name=filename, settings=extract_settings)
    doc.save(directory, stem=stem)
    return doc


def _pieces(doc: Any, span: Any) -> list[tuple[int, str]]:
    """Split a span's text by the page each part is printed on."""
    segments = span.segments
    if not segments:
        return [(1, doc.text[span.start : span.end])]
    runs: list[list[int]] = []
    for seg in segments:
        if runs and runs[-1][0] == seg.page:
            continue
        runs.append([seg.page, max(seg.start, span.start)])
    runs[0][1] = span.start
    out = []
    for i, (page, start) in enumerate(runs):
        end = runs[i + 1][1] if i + 1 < len(runs) else span.end
        text = doc.text[start:end].strip()
        if text:
            out.append((page, text))
    return out


def build_result(
    doc: Any, *, include_ocr: bool = True, include_furniture: bool = False
) -> dict[str, Any]:
    layers = ("body", "furniture") if include_furniture else ("body",)
    selected = [
        s
        for s in doc.spans
        if s.layer in layers and (include_ocr or s.origin != "ocr")
    ]

    parts_by_page: dict[int, list[dict[str, Any]]] = {}
    units: list[dict[str, Any]] = []
    for span in selected:
        table = span.ref.split("/row/")[0] if span.label == "table_row" else None
        unit: dict[str, Any] = {
            "index": len(units),
            "label": span.label,
            "level": span.level,
            "origin": span.origin,
            "layer": span.layer,
            "in_picture": span.in_picture,
            "bbox": span.bbox,
            "pieces": [],
        }
        for page, text in _pieces(doc, span):
            part = {"text": text, "table": table, "unit": unit, "page": page}
            parts_by_page.setdefault(page, []).append(part)
            unit["pieces"].append(part)
        if unit["pieces"]:
            units.append(unit)

    total_pages = max(doc.record.pages, max(parts_by_page, default=1), 1)
    pages: list[dict[str, Any]] = []
    cursor = 0
    first_page = True
    for page_number in range(1, total_pages + 1):
        chunks: list[str] = []
        length = 0
        previous_table = None
        base = cursor if first_page else cursor + len(UNIT_SEP)
        for part in parts_by_page.get(page_number, []):
            if chunks:
                same_table = part["table"] is not None and part["table"] == previous_table
                sep = ROW_SEP if same_table else UNIT_SEP
                chunks.append(sep)
                length += len(sep)
            part["start_offset"] = base + length
            chunks.append(part["text"])
            length += len(part["text"])
            part["end_offset"] = base + length
            previous_table = part["table"]
        text = "".join(chunks)
        pages.append({"page_number": page_number, "text": text})
        if text:
            cursor = base + length
            first_page = False

    full_text = UNIT_SEP.join(p["text"] for p in pages if p["text"])

    headings: list[dict[str, Any]] = []
    for unit in units:
        pieces = unit["pieces"]
        unit["page_number"] = pieces[0]["page"]
        unit["start_offset"] = pieces[0]["start_offset"]
        unit["end_offset"] = pieces[-1]["end_offset"]
        unit["text"] = " ".join(p["text"] for p in pieces)
        unit["pieces"] = [
            {
                "page_number": p["page"],
                "start_offset": p["start_offset"],
                "end_offset": p["end_offset"],
            }
            for p in pieces
        ]
        if unit["label"] in HEADING_LABELS:
            headings.append(
                {
                    "page_number": unit["page_number"],
                    "text": unit["text"],
                    "font_size": None,
                    "bold": None,
                    "level": unit["level"],
                    "start_offset": unit["start_offset"],
                    "end_offset": unit["end_offset"],
                }
            )

    record = doc.record.to_dict()
    return {
        "full_text": full_text,
        "pages": pages,
        "total_pages": total_pages,
        "layout": {
            "headings": headings,
            "pages_scanned": total_pages,
            "dropped": 0,
            "source": "docling",
        },
        "spans": units,
        "extraction": {
            "extractor": "docling",
            "include_ocr": include_ocr,
            "include_furniture": include_furniture,
            "spans_excluded": len(doc.spans) - len(selected),
            **record,
        },
    }


def extract_with_pages(content: bytes, filename: str) -> dict[str, Any]:
    result = build_result(
        extract_document(content, filename),
        include_ocr=settings.EXTRACT_INCLUDE_OCR,
        include_furniture=settings.EXTRACT_INCLUDE_FURNITURE,
    )
    if not result["full_text"].strip():
        raise ValueError("No text could be extracted from this document")
    return result
