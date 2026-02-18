# PDF Summarizer — Instruction Manual

A Streamlit web application that extracts text from PDF files and generates AI-powered summaries using local HuggingFace Transformer models. All processing happens on your own machine — no data is sent to external APIs.

---

## Table of Contents

1. [System Requirements](#1-system-requirements)
2. [Installation](#2-installation)
   - [2.1 Python dependencies](#21-python-dependencies)
   - [2.2 OCR dependencies (optional)](#22-ocr-dependencies-optional)
3. [Configuration](#3-configuration)
4. [Running the App](#4-running-the-app)
5. [Using the Interface](#5-using-the-interface)
   - [5.1 Uploading a PDF](#51-uploading-a-pdf)
   - [5.2 Extracted Text and Metadata tabs](#52-extracted-text-and-metadata-tabs)
   - [5.3 Model Settings](#53-model-settings)
   - [5.4 Summarizing](#54-summarizing)
   - [5.5 Reading the results](#55-reading-the-results)
   - [5.6 Exporting](#56-exporting)
6. [Summary Modes Explained](#6-summary-modes-explained)
7. [Available Models](#7-available-models)
8. [Export Formats Reference](#8-export-formats-reference)
9. [Scanned PDFs and OCR](#9-scanned-pdfs-and-ocr)
10. [How the Text Pipeline Works](#10-how-the-text-pipeline-works)
11. [Running the Tests](#11-running-the-tests)
12. [Logging and Troubleshooting](#12-logging-and-troubleshooting)
13. [Project Structure](#13-project-structure)

---

## 1. System Requirements

| Requirement | Minimum |
|---|---|
| Python | 3.10 or newer |
| RAM | 8 GB (16 GB recommended for `bart-large-cnn`) |
| Disk space | ~2 GB for model weights (downloaded on first use) |
| OS | Windows 10/11, macOS 12+, Ubuntu 20.04+ |
| Internet | Required on first run to download model weights |

GPU (CUDA) is supported but not required. All models run on CPU, though abstractive summarization of long documents will be noticeably slower without a GPU.

---

## 2. Installation

### 2.1 Python dependencies

Clone or download the project, then install all Python packages:

```bash
pip install -r requirements.txt
```

> **PyTorch note:** The `requirements.txt` installs the default CPU build of PyTorch.
> For a CUDA-enabled GPU build, visit [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/)
> and run the site-generated `pip install` command **before** running the above.

### 2.2 OCR dependencies (optional)

OCR is only needed for scanned PDFs (images inside a PDF with no selectable text). If you only work with text-based PDFs, skip this section.

OCR requires two external tools installed at the system level:

**Tesseract OCR**

| OS | Command |
|---|---|
| Windows | Download the installer from [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki). During install, check "Add to PATH". |
| macOS | `brew install tesseract` |
| Ubuntu/Debian | `sudo apt install tesseract-ocr` |

Verify it works:
```bash
tesseract --version
```

**Poppler** (required by `pdf2image` to render PDF pages as images)

| OS | Instructions |
|---|---|
| Windows | Download a pre-built release from [oschwartz10612/poppler-windows](https://github.com/oschwartz10612/poppler-windows/releases). Extract it and add the `bin\` folder to your system `PATH`. |
| macOS | `brew install poppler` |
| Ubuntu/Debian | `sudo apt install poppler-utils` |

Verify it works:
```bash
pdftoppm -v
```

---

## 3. Configuration

Copy the example environment file and edit it:

```bash
cp .env.example .env
```

Open `.env` in any text editor. The three available settings:

```
DEFAULT_MODEL=facebook/bart-large-cnn
HF_CACHE_DIR=~/.cache/huggingface
LOG_LEVEL=INFO
```

| Variable | Default | What it controls |
|---|---|---|
| `DEFAULT_MODEL` | `facebook/bart-large-cnn` | Which model is pre-selected in the UI dropdown when the app starts. Must be one of the three model IDs listed in [Section 7](#7-available-models). |
| `HF_CACHE_DIR` | `~/.cache/huggingface` | Directory where HuggingFace saves downloaded model weights. Change this if your home directory has limited disk space. Supports `~` expansion. |
| `LOG_LEVEL` | `INFO` | Controls how much is written to `app.log` and the terminal. Valid values: `DEBUG`, `INFO`, `WARNING`, `ERROR`. Use `DEBUG` when troubleshooting. |

> The `.env` file is read once at startup. Changes take effect only after restarting the app.

---

## 4. Running the App

From the project root directory:

```bash
streamlit run app.py
```

Streamlit will print a local URL (default `http://localhost:8501`) and open it automatically in your browser. If it does not open automatically, paste the URL into your browser manually.

To run on a specific port:

```bash
streamlit run app.py --server.port 8080
```

To make the app accessible from other machines on your network:

```bash
streamlit run app.py --server.address 0.0.0.0
```

**First-run note:** The first time you click **Summarize** with a given model, the model weights are downloaded from HuggingFace (up to ~1.6 GB). This can take several minutes depending on your internet connection. The weights are saved to `HF_CACHE_DIR` and reused on all subsequent runs — no repeated download.

---

## 5. Using the Interface

The interface is split into a **sidebar** on the left and a **main area** on the right.

### 5.1 Uploading a PDF

1. In the sidebar, find the **Upload** section at the top.
2. Click the dashed upload box or drag a `.pdf` file onto it.
3. The app immediately extracts text from the PDF and displays it. No button press needed.

**File size limit:** 200 MB. Files larger than this will be rejected by the uploader.

**What happens automatically on upload:**
- All pages are read with `pypdf`.
- Headers, footers, and standalone page numbers are removed.
- A word count and character count are computed from the cleaned text.
- The document is checked for signs of being a scanned PDF (see [Section 9](#9-scanned-pdfs-and-ocr)).
- Any previously loaded summaries are cleared, so the results area always corresponds to the currently uploaded file.

### 5.2 Extracted Text and Metadata tabs

After upload, two tabs appear in the main area:

**📝 Extracted Text**
A scrollable text area showing the cleaned, preprocessed text. This is the exact input that will be fed to the summarizer. Use this to verify that the text was extracted correctly before running summarization.

**ℹ️ Metadata**
A JSON panel showing:
```json
{
  "filename": "my_report.pdf",
  "page_count": 42,
  "is_scanned": false,
  "scanned_pages": [],
  "word_count": 12450,
  "char_count": 78301,
  "model": "facebook/bart-large-cnn",
  "min_length": 50,
  "max_length": 300
}
```

The four stat cards above the tabs show the same key numbers at a glance: page count, word count, character count, and the currently selected model.

### 5.3 Model Settings

The **Model Settings** section in the sidebar has three controls:

**Summarization model (dropdown)**
Select which HuggingFace model to use. The model is loaded once and cached for the duration of the session. Switching to a different model loads it on the next **Summarize** click. See [Section 7](#7-available-models) for a comparison.

**Min summary length (slider)**
Sets the minimum number of tokens (roughly words) in the abstractive output. Range: 20–200. Default: 50.

**Max summary length (slider)**
Sets the maximum number of tokens in the abstractive output. Range: 100–600. Default: 300.

> If you set Min ≥ Max, a warning appears and the **Summarize** button is disabled until you fix the values.

These length controls apply to the abstractive summary only. Extractive summarization always extracts 5 sentences, and bullet points are derived from the abstractive result.

### 5.4 Summarizing

Click the **🚀 Summarize** button (full-width, below the metadata tabs).

A progress bar and a status message appear and update in real time as the app works through these steps:

| Step | What is happening |
|---|---|
| *Splitting text into N chunk(s)...* | The cleaned text is divided into 1,024-word chunks with 50-word overlap. |
| *Summarizing chunk X/N...* | Each chunk is independently summarized by the HuggingFace model. |
| *Merging chunk summaries...* | If there were multiple chunks, their partial summaries are joined and summarized a second time to produce a single coherent result. |
| *Running extractive summarization...* | TF-IDF scoring selects the 5 most representative sentences from the original text. |
| *Generating bullet points...* | The abstractive summary is split into sentence-level bullets. |
| ✅ **Done!** | All three result tabs are now populated. |

Summarization time depends on document length, model size, and whether you have a GPU. A 10-page document with `distilbart-cnn-12-6` on CPU typically takes 30–90 seconds.

### 5.5 Reading the results

Three result tabs appear below the **Summarize** button:

**✨ Abstractive**
A neural-generated summary produced by the selected transformer model. The model reads the text and writes a new condensed version in its own words. This is the most readable of the three outputs but may occasionally introduce minor rephrasing.

**📌 Extractive**
Five sentences lifted directly from the original document, selected because they contain the highest density of important terms (measured by TF-IDF). Nothing is rephrased — every word is from the source. Use this when you need to verify that summary claims are verbatim from the document.

**🔵 Bullet Points**
The abstractive summary reformatted as a list of one-sentence bullets. Each bullet is a sentence from the abstractive result. Useful for presentations or quick scanning.

### 5.6 Exporting

After summarization completes, an **Export** section appears at the bottom of the sidebar with three download buttons.

**Before downloading JSON**, choose a schema from the radio buttons directly above the download buttons:
- `minimal` — smallest output, just the summary and filename
- `standard` — full provenance metadata (default)
- `full` — includes all raw text chunks that were fed to the model

Click any button to immediately download the file. The files are generated in memory from the current abstractive summary:

| Button | File | Content |
|---|---|---|
| ⬇ Download TXT | `summary.txt` | Plain UTF-8 text of the abstractive summary |
| ⬇ Download JSON | `summary.json` | JSON object — schema determined by the radio selection |
| ⬇ Download PDF | `summary.pdf` | A formatted A4 PDF with title, source filename, and summary body |

All three formats contain the **abstractive** summary. The extractive and bullet results are not separately exportable from the UI (they can be added programmatically via `src/exporter.py`).

---

## 6. Summary Modes Explained

### Abstractive summarization

Uses the selected transformer model (BART or Flan-T5) to generate a condensed rewrite. The model is not restricted to sentences from the original text — it can merge ideas, paraphrase, and produce output shorter than any single sentence in the source.

For documents longer than ~1,024 words, the text is split into overlapping chunks. Each chunk is summarized independently, and then all the partial summaries are concatenated and passed through the model a second time ("map-reduce" style). This two-pass approach allows the final summary to cover the full document even when the model has a fixed context window.

**Best for:** General-purpose summaries, executive briefings, quick overviews.

### Extractive summarization

Uses scikit-learn's `TfidfVectorizer` to score every sentence in the document. Each sentence is treated as a small document; its score is the sum of its TF-IDF term weights. The five highest-scoring sentences are selected and returned in their **original document order** (not sorted by score), so the result reads as a coherent passage.

No model loading is required — this mode works entirely with scikit-learn and runs in under a second regardless of document length.

**Best for:** When you need traceable, verbatim quotes from the source. Academic or legal contexts where paraphrasing is undesirable.

### Bullet points

Post-processes the abstractive summary. The summary paragraph is split on sentence boundaries (`. `, `! `, `? ` followed by an uppercase letter) and each fragment longer than 10 characters is returned as a separate bullet. No additional model inference is performed.

**Best for:** Slide decks, quick-scan overviews, team briefings.

---

## 7. Available Models

| Model ID | Download size | RAM usage | Speed (CPU) | Summary quality |
|---|---|---|---|---|
| `facebook/bart-large-cnn` | ~1.6 GB | ~3 GB | Slow (~2–3 min / chunk) | Best — trained on news summarization |
| `sshleifer/distilbart-cnn-12-6` | ~1.2 GB | ~2 GB | Medium (~1 min / chunk) | Good — distilled from BART-large |
| `google/flan-t5-base` | ~250 MB | ~1 GB | Fast (~15 sec / chunk) | Moderate — general-purpose instruction model |

**Choosing a model:**

- For the highest quality summaries and you have time and RAM → `facebook/bart-large-cnn`
- For a balance of quality and speed → `sshleifer/distilbart-cnn-12-6`
- For fast iteration, testing, or limited hardware → `google/flan-t5-base`

Model weights are downloaded once and cached at `HF_CACHE_DIR`. After the first download, model loading takes 5–20 seconds (just reading from disk). Models are kept in memory for the session using `@st.cache_resource`, so switching between models within the same session loads the second model on top of the first — monitor RAM if switching frequently.

---

## 8. Export Formats Reference

### TXT

A plain UTF-8 text file containing only the abstractive summary text, with no metadata or formatting. Suitable for pasting into documents or feeding into other tools.

### JSON

A UTF-8 encoded JSON file. Three schemas are available:

**`minimal`**
```json
{
  "summary": "The report examines...",
  "filename": "annual_report.pdf"
}
```

**`standard`** (default)
```json
{
  "filename": "annual_report.pdf",
  "page_count": 42,
  "word_count": 12450,
  "model": "facebook/bart-large-cnn",
  "summary": "The report examines...",
  "timestamp": "2026-02-18T10:23:45.123456+00:00"
}
```

**`full`**
Same as `standard`, plus a `chunks` array containing every raw text chunk that was fed to the model during abstractive summarization. Useful for auditing or reprocessing.
```json
{
  "filename": "annual_report.pdf",
  "page_count": 42,
  "word_count": 12450,
  "model": "facebook/bart-large-cnn",
  "summary": "The report examines...",
  "timestamp": "2026-02-18T10:23:45.123456+00:00",
  "chunks": [
    "Introduction The company was founded...",
    "...continued from previous chunk..."
  ]
}
```

The `timestamp` field is always in ISO 8601 format with UTC timezone.

### PDF

An A4-formatted PDF generated with `reportlab`. Layout:

```
PDF Summary                          ← title, purple (#6C63FF)
Source: annual_report.pdf            ← subtitle, grey
────────────────────────────────     ← horizontal rule
The report examines the company's    ← body text, 11pt, 1.7 line height
fiscal performance across three
regions...
```

Paragraph breaks in the summary (double newlines) become separate paragraphs in the PDF. Single newlines within a paragraph are collapsed to spaces.

---

## 9. Scanned PDFs and OCR

### Detection

When a PDF is uploaded, every page's extracted text is checked. If a page yields fewer than 10 characters of selectable text, it is flagged as a scanned page. If more than 50% of the document's pages are flagged, the whole document is considered scanned and a yellow warning banner appears:

> ⚠️ **Scanned PDF detected** — most pages contain little or no selectable text. (38 of 42 pages appear scanned.)

### Attempting OCR

A checkbox labeled **"Attempt OCR (requires Tesseract installed on your system)"** appears below the warning. Checking it triggers the following:

1. Every page of the PDF is rendered as a 300 DPI image using `pdf2image` (which uses Poppler internally).
2. Each image is passed through `pytesseract.image_to_string()`.
3. The resulting text undergoes the same header/footer and whitespace cleaning as regular extraction.
4. The cleaned text replaces the (empty) original in the text area and stats cards.

OCR quality depends on the scan resolution, font clarity, and whether the document contains non-Latin characters. Tesseract supports many languages but defaults to English. For non-English documents you may need to install additional language packs:

```bash
# Example: install French language pack on Ubuntu
sudo apt install tesseract-ocr-fra
```

### If OCR is unavailable

If Tesseract or Poppler are not installed, checking the OCR checkbox will show an error banner explaining what is missing. You can still summarize whatever text was extractable — partial text often produces usable results for mixed documents.

---

## 10. How the Text Pipeline Works

Understanding this pipeline helps you predict what the summarizer will see and why the output looks the way it does.

```
Raw PDF bytes
    │
    ▼
PDFExtractor.extract()
    • Reads all pages with pypdf
    • Flags scanned pages (< 10 chars of text)
    • Returns ExtractionResult: list of per-page strings
    │
    ▼
TextPreprocessor.clean()
    • Step 1 — Header/footer removal:
        Count how many pages each line appears on.
        Any line present on ≥ 50% of pages (and < 200 chars) is stripped.
    • Step 2 — Page number removal:
        Lines matching the pattern  ^\s*[-–]?\s*\d+\s*[-–]?\s*$  are stripped.
        Matches: "12", "- 12 -", "– 3 –", "  42  ", etc.
    • Step 3 — Whitespace normalization:
        Multiple spaces/tabs → single space.
        3+ consecutive newlines → 2 newlines.
    • Returns PreprocessResult: single cleaned string + word/char counts
    │
    ▼
Summarizer.summarize_abstractive()
    • Split cleaned text into 1,024-word chunks, 50-word overlap
    • Summarize each chunk individually with the HF pipeline
    • If multiple chunks: join partial summaries → one final summarization pass
    • Returns: abstractive summary string
    │
    ▼
Summarizer.summarize_extractive()
    • TF-IDF score every sentence in the cleaned text
    • Return top 5 sentences in original document order
    │
    ▼
Summarizer.summarize_bullets()
    • Split abstractive summary on sentence boundaries
    • Filter fragments shorter than 10 characters
    • Return: list of bullet strings
```

### Why headers and footers matter

A document with a repeated footer like `"Confidential — ACME Corp 2024"` on every page would cause the TF-IDF scorer to treat words like "Confidential", "ACME", and "Corp" as highly significant — because they appear on every page. The header/footer removal step prevents this artificial inflation.

### Why chunking matters

Transformer models have a fixed context window (BART's is ~1,024 tokens). Feeding a 50-page document directly would silently truncate most of it. The chunking strategy ensures every part of the document contributes to the final summary, not just the first few pages.

---

## 11. Running the Tests

The test suite covers the three core modules without requiring a GPU or an internet connection.

**Run all tests:**
```bash
pytest tests/ -v
```

**Run a single test file:**
```bash
pytest tests/test_preprocessor.py -v
```

**Run a single test by name:**
```bash
pytest tests/test_summarizer.py::TestExtractiveSummarizer::test_returns_n_sentences -v
```

**Run tests matching a keyword:**
```bash
pytest tests/ -v -k "scanned"
```

### What is tested

| Test file | What it covers | External dependencies |
|---|---|---|
| `test_extractor.py` | Text extraction, page count, scanned detection, corrupt file error | `reportlab` (creates in-memory PDFs); `unittest.mock` for scanned scenarios |
| `test_preprocessor.py` | Header/footer removal, page number stripping, whitespace normalization, word count | None |
| `test_summarizer.py` | Abstractive (mocked pipeline), extractive (real TF-IDF), bullets, chunking | `unittest.mock` — no model weights downloaded |

The HuggingFace pipeline is mocked in all summarizer tests, so `pytest` completes in seconds without an internet connection or GPU.

**Expected output** (all tests passing):
```
tests/test_extractor.py::TestPDFExtractor::test_basic_extraction PASSED
tests/test_extractor.py::TestPDFExtractor::test_single_page PASSED
...
tests/test_summarizer.py::TestChunking::test_chunks_cover_all_content PASSED
tests/test_summarizer.py::TestChunking::test_empty_text PASSED

========== 27 passed in 3.42s ==========
```

---

## 12. Logging and Troubleshooting

### Log file

Every run appends to `app.log` in the project root directory. Log entries follow this format:

```
2026-02-18 10:23:45,123 [INFO] src.extractor: Extracted 42 pages from 'report.pdf'; scanned=False
2026-02-18 10:23:45,891 [INFO] src.preprocessor: Preprocessed 42 pages → 12450 words, 78301 chars; removed 3 repeated lines
2026-02-18 10:23:46,012 [INFO] src.summarizer: Loaded model 'facebook/bart-large-cnn'
```

For verbose output during debugging, set `LOG_LEVEL=DEBUG` in `.env` and restart the app. This adds progress messages for every chunk and detailed header/footer detection counts.

### Common issues

**The Summarize button is greyed out**
Min summary length is set equal to or greater than Max summary length. Adjust the sliders so that Min < Max.

**"Could not read PDF file" error**
The uploaded file is corrupt, password-protected, or not a valid PDF. Try opening it in a PDF viewer first. Password-protected PDFs must be unlocked before uploading.

**"Could not load model" error**
Usually a network issue on first download, or insufficient disk space in `HF_CACHE_DIR`. Check `app.log` for the full traceback. Ensure you have at least 2 GB free at the cache location.

**OCR produces garbled or empty text**
- Confirm Tesseract is on your system `PATH` (`tesseract --version` should print a version number).
- Confirm Poppler is installed and `pdftoppm -v` works.
- For very low-resolution scans (below 150 DPI), OCR accuracy drops sharply. The app renders at 300 DPI, but if the original scan was low quality, results may be poor.
- For non-English documents, install the appropriate Tesseract language pack.

**Summarization is very slow**
- Use `sshleifer/distilbart-cnn-12-6` or `google/flan-t5-base` instead of `bart-large-cnn` for faster results.
- Install the CUDA version of PyTorch if you have an NVIDIA GPU.
- For very long documents (100+ pages), abstractive summarization will always take several minutes on CPU — this is expected.

**The app crashes when switching models rapidly**
Each model occupies several GB of RAM. Switching models quickly before the previous model has fully loaded can cause memory pressure. Wait for the spinner to disappear before switching models.

**Old summaries are showing after uploading a new file**
Summaries are tied to the filename. If you upload two different files with the same filename, the app may not re-extract. Rename the file and re-upload.

---

## 13. Project Structure

```
pdf-summarizer/
│
├── app.py                      # Streamlit entry point. Handles UI layout,
│                               # session state, and orchestrates all src/ modules.
│
├── src/
│   ├── __init__.py
│   ├── exceptions.py           # PDFSummarizerError base + 4 subclasses
│   ├── extractor.py            # PDFExtractor: pypdf text extraction + OCR fallback
│   ├── preprocessor.py         # TextPreprocessor: cleaning + normalization
│   ├── summarizer.py           # Summarizer: abstractive / extractive / bullets
│   └── exporter.py             # Exporter: TXT / JSON / PDF as bytes
│
├── tests/
│   ├── __init__.py
│   ├── test_extractor.py
│   ├── test_preprocessor.py
│   └── test_summarizer.py
│
├── .streamlit/
│   └── config.toml             # Dark theme: primary #6C63FF, background #0E1117
│
├── requirements.txt            # All Python dependencies
├── .env.example                # Template — copy to .env and edit
├── .env                        # Your local config (not committed to version control)
├── app.log                     # Runtime log file (created automatically)
├── CLAUDE.md                   # Guidance for AI coding assistants
└── README.md                   # This file
```
