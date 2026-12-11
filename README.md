# document-analyser

Extracts text from documents and returns readability metrics, word counts, and structural information. Accepts PDF, DOCX, PPTX, and plain text formats.

Part of the [analyser family](https://github.com/michael-borck/lens-analysers).

## Install

```bash
pip install document-analyser
```

Requires Python 3.11+.

## Usage

### Python

```python
from app.analyser import DocumentAnalyser

result = DocumentAnalyser().analyse("report.pdf")

print(f"Words:       {result['word_count']}")
print(f"Sentences:   {result['sentence_count']}")
print(f"Readability: {result['readability']['flesch_reading_ease']:.1f} (Flesch)")
print(result["text"][:500])
```

### CLI

```bash
# Human-readable summary
document-analyser report.pdf

# Machine-readable JSON
document-analyser thesis.docx --json

# Start the HTTP server
document-analyser serve --port 8000
```

### HTTP API

```bash
curl -X POST http://localhost:8000/analyse \
  -F "file=@report.pdf"
```

## Supported formats

| Format | Extensions |
|---|---|
| PDF | `.pdf` |
| Word | `.docx` |
| PowerPoint | `.pptx` |
| Plain text | `.txt` `.md` |

## Extraction with Docling (optional)

By default PDFs are read with pypdf and pdfplumber and Office files with
markitdown. Set `EXTRACTOR=docling` to read PDF, DOCX, PPTX and XLSX through
[lens-extract](https://github.com/michael-borck/lens-extract) instead, which
runs [Docling](https://github.com/docling-project/docling) on this machine or
on a docling-serve instance you name
([ADR-0002](https://github.com/michael-borck/lens-analysers/blob/main/docs/adr/0002-docling-as-family-extraction-layer.md)).

```bash
pip install "document-analyser[docling]"         # use a docling-serve instance
pip install "document-analyser[docling-local]"   # run Docling on this machine

export EXTRACTOR=docling
export LENS_EXTRACT_MODE=remote                  # default is local; a file is uploaded only in remote mode
export LENS_EXTRACT_SERVER=https://docling.example.org
export LENS_EXTRACT_TOKEN=...
```

What changes with `EXTRACTOR=docling`:

- Page headers and footers are left out of the text (`EXTRACT_INCLUDE_FURNITURE=true` keeps them).
- A table row is one line, with cells joined by ` | `.
- Text read by OCR is included and marked (`EXTRACT_INCLUDE_OCR=false` leaves it out).
- The extracted text gains `spans` (one entry per paragraph, heading, list
  item or table row, with offsets, page and origin) and `extraction` (the
  Docling version, mode and server that did the work).
- Headings and the coding-sheet paragraphs come from Docling's units instead
  of the font-size and block heuristics.
- Each file is extracted once and stored (`EXTRACT_CACHE_DIR`); later calls
  read the stored result.

Word and keyword counts differ between the two extractors. Do not change the
setting part-way through a set of documents you intend to compare.

## Output

```json
{
  "format": "pdf",
  "file_path": "/path/to/report.pdf",
  "file_size": 204800,
  "page_count": 12,
  "word_count": 4823,
  "sentence_count": 312,
  "paragraph_count": 89,
  "text": "Executive summary...",
  "readability": {
    "flesch_reading_ease": 52.3,
    "flesch_kincaid_grade": 11.2,
    "gunning_fog": 13.8,
    "smog_index": 12.1,
    "automated_readability_index": 11.9
  }
}
```

## The analyser family

Low-level analysis tools. Each accepts files directly and returns structured JSON. Build your own UI or pipeline on top.

| Package | Handles |
|---|---|
| [speech-analyser](https://github.com/michael-borck/speech-analyser) | audio and video files — transcript and speech metrics |
| [video-analyser](https://github.com/michael-borck/video-analyser) | video files — frames, scenes, and visual quality |
| [document-analyser](https://github.com/michael-borck/document-analyser) | PDF, DOCX, PPTX, TXT — text and readability |
| [code-analyser](https://github.com/michael-borck/code-analyser) | source code — style, complexity, and quality metrics |
| [records-analyser](https://github.com/michael-borck/records-analyser) | CSV, Excel, SQLite, Parquet, JSON — data profiling |
| [auto-analyser](https://github.com/michael-borck/auto-analyser) | any file — detects format and routes to the right tool |

## Licence

MIT
