# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run the app
streamlit run app.py

# Run all tests
pytest tests/ -v

# Run a single test file
pytest tests/test_preprocessor.py -v

# Run a single test by name
pytest tests/test_summarizer.py::TestExtractiveSummarizer::test_returns_n_sentences -v

# Install dependencies
pip install -r requirements.txt
```

## Environment Setup

Copy `.env.example` to `.env` before first run. The three variables it controls:

| Variable | Effect |
|---|---|
| `DEFAULT_MODEL` | Which model is pre-selected in the UI dropdown |
| `HF_CACHE_DIR` | Where HuggingFace downloads and caches model weights (`HF_HOME` is set from this at startup) |
| `LOG_LEVEL` | Python logging level; logs go to both `app.log` and stderr |

`app.py` reads `.env` and sets `os.environ["HF_HOME"]` **before** importing transformers — this ordering is intentional and must be preserved.

## Architecture

The app is a single Streamlit page (`app.py`) that delegates all heavy logic to four `src/` modules. Data flows strictly in one direction:

```
uploaded bytes
  → PDFExtractor       (src/extractor.py)   → ExtractionResult
  → TextPreprocessor   (src/preprocessor.py) → PreprocessResult
  → Summarizer         (src/summarizer.py)   → str / list[str]
  → Exporter           (src/exporter.py)     → bytes  (download)
```

### Key design points

**`Summarizer` lifecycle** — `app.py` wraps `Summarizer(model_name)` in `@st.cache_resource`, so one instance is kept alive per model name across Streamlit reruns. `_load_pipeline` is a `@staticmethod` that lazy-imports `transformers` to avoid import-time errors when the package is absent.

**Chunking** — `Summarizer._split_into_chunks` splits on word boundaries with 50-token overlap. Chunks are summarized individually, then merged with a second-pass pipeline call when there are multiple chunks. `DEFAULT_CHUNK_SIZE = 1024` and `DEFAULT_CHUNK_OVERLAP = 50` are module-level constants (not surfaced in the UI).

**Scanned PDF detection** — `PDFExtractor` marks a page as scanned when `extract_text()` returns fewer than `SCANNED_CHAR_THRESHOLD = 10` characters. If >50% of pages are scanned, `ExtractionResult.is_scanned = True` and `app.py` shows a warning + OCR checkbox. OCR uses `pdf2image` + `pytesseract` and is only invoked on explicit user opt-in.

**Header/footer removal** — `TextPreprocessor._detect_repeated_lines` counts how many pages each line appears on. Lines present on ≥ `header_footer_threshold` (default 0.5) of pages and shorter than 200 chars are stripped. Page-number lines matching `r'^\s*[-–]?\s*\d+\s*[-–]?\s*$'` are always stripped.

**Exception hierarchy** — All errors subclass `PDFSummarizerError` (defined in `src/exceptions.py`). `app.py` catches this base class to show `st.error()` banners; individual modules raise the specific subclass.

**Session state** — `app.py` stores extraction/preprocessing results and all three summaries in `st.session_state`. Re-extraction is skipped when `extraction_result.filename` matches the currently uploaded file name.

**Export** — `Exporter` methods are all static and return raw `bytes`, consumed directly by Streamlit's `st.download_button`. JSON schema (`minimal` / `standard` / `full`) is chosen via a radio button in the sidebar after summarization completes.

## Testing Notes

- Tests for `Summarizer` mock `_load_pipeline` at the class level to avoid downloading model weights.
- Tests for `PDFExtractor` use `reportlab` to build small in-memory PDFs, and `unittest.mock.patch` for scanned-page scenarios.
- `test_extractor.py` imports `SCANNED_CHAR_THRESHOLD` directly to stay in sync with the detection constant.
- OCR and HuggingFace pipeline paths are **not** covered by unit tests — they require real external tools.
