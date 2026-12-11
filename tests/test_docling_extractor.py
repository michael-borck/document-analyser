"""Docling extraction path (lens-family ADR-0002), selected with EXTRACTOR=docling.

No model and no server: the extracted document is built by hand, so these
tests cover how document-analyser turns lens-extract spans into its own
`full_text` / `pages` / `layout` / `spans` shape.
"""

import asyncio

import pytest

lens_extract = pytest.importorskip("lens_extract")

from lens_extract import ExtractedDocument, ExtractionRecord, Segment, Span  # noqa: E402

from document_analyser.core.config import settings  # noqa: E402
from document_analyser.services import docling_extractor  # noqa: E402
from document_analyser.services.document_processor import DocumentProcessor  # noqa: E402

PDF = "application/pdf"


def make_doc(pages: int = 3) -> ExtractedDocument:
    items = [
        ("page_header", "furniture", "text-layer", "Annual Report 2025", [1], None),
        ("section_header", "body", "text-layer", "Climate strategy", [1], None),
        ("text", "body", "text-layer", "We will cut emissions by half. The plan continues over the page.", [1, 2], None),
        ("table_row", "body", "text-layer", "Scope | Tonnes", [2], "#/tables/0/row/0"),
        ("table_row", "body", "text-layer", "Scope 1 | 120", [2], "#/tables/0/row/1"),
        ("text", "body", "ocr", "Signed by the Chancellor", [2], None),
    ]
    text, spans, pos = "", [], 0
    for i, (label, layer, origin, body, on_pages, ref) in enumerate(items):
        if i:
            text += "\n\n"
            pos += 2
        start = pos
        text += body
        pos += len(body)
        if len(on_pages) == 2:
            cut = body.index("The plan")
            segments = [
                Segment(on_pages[0], [0, 10, 10, 0], start, start + cut - 1),
                Segment(on_pages[1], [0, 10, 10, 0], start + cut, pos),
            ]
        else:
            segments = [Segment(on_pages[0], [0, 10, 10, 0], start, pos)]
        spans.append(
            Span(
                idx=i,
                start=start,
                end=pos,
                label=label,
                layer=layer,
                ref=ref or f"#/texts/{i}",
                origin=origin,
                level=1 if label == "section_header" else None,
                segments=segments,
            )
        )
    record = ExtractionRecord(
        lens_extract="0.1.0",
        mode="remote",
        device="server",
        docling="2.155.0",
        docling_core="2.108.0",
        docling_parse="7.28.0",
        docling_ibm_models="4.0.5",
        docling_serve="1.41.0",
        server="docling.test",
        flattened_with_docling_core="2.108.0",
        options={},
        input_name="sample.pdf",
        input_bytes=1,
        input_sha256="0" * 64,
        document_sha256="1" * 64,
        text_sha256="2" * 64,
        pages=pages,
        spans=len(spans),
        status="success",
        errors=[],
        seconds=1.0,
        extracted_at="2026-12-11T00:00:00+00:00",
        platform="test",
    )
    return ExtractedDocument(text=text, spans=spans, record=record)


@pytest.fixture
def docling_mode(monkeypatch):
    monkeypatch.setattr(settings, "EXTRACTOR", "docling")
    monkeypatch.setattr(docling_extractor, "extract_document", lambda content, filename: make_doc())


def test_full_text_is_the_non_empty_pages_joined_by_a_blank_line():
    result = docling_extractor.build_result(make_doc())
    assert result["total_pages"] == 3
    assert [p["page_number"] for p in result["pages"]] == [1, 2, 3]
    assert result["pages"][2]["text"] == ""
    assert result["full_text"] == "\n\n".join(p["text"] for p in result["pages"] if p["text"])


def test_every_piece_offset_points_at_its_own_text():
    result = docling_extractor.build_result(make_doc())
    text = result["full_text"]
    for unit in result["spans"]:
        for piece in unit["pieces"]:
            assert text[piece["start_offset"] : piece["end_offset"]] in unit["text"]
        assert unit["start_offset"] == unit["pieces"][0]["start_offset"]
    starts = [u["start_offset"] for u in result["spans"]]
    assert starts == sorted(starts)


def test_page_headers_are_left_out_unless_asked_for():
    assert "Annual Report 2025" not in docling_extractor.build_result(make_doc())["full_text"]
    with_furniture = docling_extractor.build_result(make_doc(), include_furniture=True)
    assert with_furniture["full_text"].startswith("Annual Report 2025")


def test_a_paragraph_over_a_page_break_is_split_at_the_break():
    result = docling_extractor.build_result(make_doc())
    para = next(u for u in result["spans"] if u["text"].startswith("We will"))
    assert [p["page_number"] for p in para["pieces"]] == [1, 2]
    assert para["page_number"] == 1
    assert result["pages"][0]["text"].endswith("We will cut emissions by half.")
    assert result["pages"][1]["text"].startswith("The plan continues over the page.")
    assert para["text"] == "We will cut emissions by half. The plan continues over the page."


def test_table_rows_are_units_separated_by_a_line_break():
    result = docling_extractor.build_result(make_doc())
    assert "Scope | Tonnes\nScope 1 | 120" in result["full_text"]
    assert [u["label"] for u in result["spans"]].count("table_row") == 2


def test_ocr_text_is_marked_and_can_be_left_out():
    result = docling_extractor.build_result(make_doc())
    assert [u["origin"] for u in result["spans"]][-1] == "ocr"
    without = docling_extractor.build_result(make_doc(), include_ocr=False)
    assert "Signed by the Chancellor" not in without["full_text"]
    assert without["extraction"]["spans_excluded"] == 2


def test_headings_come_from_the_units_with_offsets():
    result = docling_extractor.build_result(make_doc())
    (heading,) = result["layout"]["headings"]
    assert heading["text"] == "Climate strategy" and heading["level"] == 1
    assert result["full_text"][heading["start_offset"] : heading["end_offset"]] == "Climate strategy"
    assert result["layout"]["source"] == "docling"


def test_the_extraction_record_travels_with_the_result():
    extraction = docling_extractor.build_result(make_doc())["extraction"]
    assert extraction["extractor"] == "docling"
    assert (extraction["docling"], extraction["mode"], extraction["server"]) == ("2.155.0", "remote", "docling.test")


def test_a_document_without_pages_is_one_page():
    doc = make_doc(pages=0)
    for i, span in enumerate(doc.spans):
        doc.spans[i] = Span(**{**span.__dict__, "segments": []})
    result = docling_extractor.build_result(doc)
    assert result["total_pages"] == 1
    assert result["full_text"] == result["pages"][0]["text"]


def test_the_processor_uses_docling_when_selected(docling_mode):
    result = asyncio.run(DocumentProcessor().extract_text_with_pages(b"%PDF", PDF, "sample.pdf"))
    assert result["extraction"]["extractor"] == "docling"
    assert asyncio.run(DocumentProcessor().extract_text(b"%PDF", PDF, "sample.pdf")) == result["full_text"]


def test_plain_text_is_read_directly_in_docling_mode(docling_mode):
    result = asyncio.run(DocumentProcessor().extract_text_with_pages(b"hello there", "text/plain", "a.txt"))
    assert result["full_text"] == "hello there"
    assert result["extraction"] == {"extractor": "legacy"}


def test_the_default_is_the_legacy_extractor():
    assert settings.EXTRACTOR == "legacy"
    assert docling_extractor.enabled() is False


def test_extract_text_follows_the_setting(docling_mode, tmp_path):
    from document_analyser import extract_text, extract_text_from_bytes

    path = tmp_path / "sample.pdf"
    path.write_bytes(b"%PDF")
    assert extract_text(path).startswith("Climate strategy")
    assert extract_text_from_bytes(b"%PDF", ".pdf").startswith("Climate strategy")
    note = tmp_path / "note.txt"
    note.write_text("plain note")
    assert extract_text(note) == "plain note"


def test_a_file_is_extracted_once_and_then_read_from_the_store(monkeypatch, tmp_path):
    calls = []

    def fake_extract(content, name, settings):
        calls.append(name)
        return make_doc()

    monkeypatch.setattr(lens_extract, "extract", fake_extract)
    monkeypatch.setattr(settings, "EXTRACT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("LENS_EXTRACT_MODE", "remote")
    monkeypatch.setenv("LENS_EXTRACT_SERVER", "https://docling.test")
    first = docling_extractor.extract_document(b"same bytes", "a.pdf")
    second = docling_extractor.extract_document(b"same bytes", "renamed.pdf")
    assert calls == ["a.pdf"]
    assert second.text == first.text and second.record == first.record
    assert (tmp_path / "remote-docling.test").is_dir()
    docling_extractor.extract_document(b"other bytes", "b.pdf")
    assert calls == ["a.pdf", "b.pdf"]


def test_paragraph_route_serves_docling_units(docling_mode, client, tmp_path):
    import fitz

    pdf = fitz.open()
    for _ in range(3):
        pdf.new_page()
    path = tmp_path / "sample.pdf"
    path.write_bytes(pdf.tobytes())
    response = client.post("/layout/paragraphs", json={"file_path": str(path)})
    if response.status_code == 404:
        response = client.post("/api/layout/paragraphs", json={"file_path": str(path)})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dropped"] == 0 and body["paragraph_count"] == 5
    assert body["paragraphs"][0] == {"page_number": 1, "start_offset": 0, "text": "Climate strategy"}
    assert [p["pdf_page"] for p in body["page_map"]] == [1, 2, 3]
