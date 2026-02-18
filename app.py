"""PDF Summarizer — Streamlit entry point."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# ------------------------------------------------------------------
# Environment / logging setup (before any other imports)
# ------------------------------------------------------------------
from dotenv import load_dotenv

load_dotenv()

_LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO").upper()
_HF_CACHE = os.getenv("HF_CACHE_DIR", "~/.cache/huggingface")
_DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "facebook/bart-large-cnn")

# Expand ~ in HF cache path and set env var so HuggingFace picks it up
os.environ["HF_HOME"] = str(Path(_HF_CACHE).expanduser())

logging.basicConfig(
    level=getattr(logging, _LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stderr),
        logging.FileHandler("app.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Streamlit imports
# ------------------------------------------------------------------
import streamlit as st

# Must be first Streamlit call
st.set_page_config(
    page_title="PDF Summarizer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom CSS / theme
# ------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Header ─────────────────────────────────────────────────── */
.app-header {
    background: linear-gradient(135deg, #6C63FF 0%, #4A44CC 100%);
    padding: 1.5rem 2rem;
    border-radius: 12px;
    margin-bottom: 1.5rem;
    color: white;
}
.app-header h1 { margin: 0; font-size: 1.8rem; font-weight: 700; }
.app-header p  { margin: 0.25rem 0 0; opacity: 0.85; font-size: 0.95rem; }

/* ── Stat cards ──────────────────────────────────────────────── */
.stat-card {
    background: #1E2130;
    border: 1px solid #2E3250;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    text-align: center;
}
.stat-card .value { font-size: 1.6rem; font-weight: 700; color: #6C63FF; }
.stat-card .label { font-size: 0.8rem; color: #888; margin-top: 4px; }

/* ── Summary result cards ───────────────────────────────────── */
.summary-card {
    background: #1E2130;
    border: 1px solid #2E3250;
    border-left: 4px solid #6C63FF;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    line-height: 1.7;
    font-size: 0.95rem;
}

/* ── Bullet list ────────────────────────────────────────────── */
.bullet-list li {
    margin-bottom: 0.5rem;
    padding-left: 0.5rem;
    line-height: 1.6;
}

/* ── Upload zone ────────────────────────────────────────────── */
[data-testid="stFileUploader"] {
    border: 2px dashed #6C63FF !important;
    border-radius: 10px !important;
    padding: 1rem !important;
}

/* ── Progress bar color ─────────────────────────────────────── */
[data-testid="stProgressBar"] > div > div {
    background: linear-gradient(90deg, #6C63FF, #9C94FF) !important;
}

/* ── Sidebar ────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #161824;
}
section[data-testid="stSidebar"] .stMarkdown h3 {
    color: #6C63FF;
    font-size: 0.85rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
}

/* ── Download buttons ───────────────────────────────────────── */
[data-testid="stDownloadButton"] button {
    width: 100%;
    border-radius: 8px !important;
    font-weight: 500 !important;
}

/* ── Warning / error banners ─────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 8px !important;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Local imports (after path setup)
# ------------------------------------------------------------------
from src.extractor import PDFExtractor
from src.preprocessor import TextPreprocessor
from src.summarizer import Summarizer, AVAILABLE_MODELS
from src.exporter import Exporter
from src.exceptions import PDFSummarizerError


# ------------------------------------------------------------------
# Cached resource: Summarizer (one instance per model)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_summarizer(model_name: str) -> Summarizer:
    with st.spinner(f"Loading model **{model_name}**… (first run downloads weights)"):
        return Summarizer(model_name=model_name)


# ------------------------------------------------------------------
# Session-state initialization
# ------------------------------------------------------------------
def _init_state() -> None:
    defaults = {
        "extraction_result": None,
        "preprocess_result": None,
        "abstractive_summary": None,
        "extractive_summary": None,
        "bullet_summary": [],
        "summarized": False,
        "last_model": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------
st.markdown(
    """
    <div class="app-header">
        <h1>📄 PDF Summarizer</h1>
        <p>Upload a PDF, extract text, and generate AI-powered summaries in seconds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📂 Upload")
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Maximum 200 MB",
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### ⚙️ Model Settings")

    selected_model = st.selectbox(
        "Summarization model",
        options=AVAILABLE_MODELS,
        index=AVAILABLE_MODELS.index(_DEFAULT_MODEL) if _DEFAULT_MODEL in AVAILABLE_MODELS else 0,
        help="First load downloads the model weights from HuggingFace.",
    )

    min_len = st.slider(
        "Min summary length (tokens)",
        min_value=20,
        max_value=200,
        value=50,
        step=10,
    )
    max_len = st.slider(
        "Max summary length (tokens)",
        min_value=100,
        max_value=600,
        value=300,
        step=50,
    )

    if min_len >= max_len:
        st.warning("Min length should be less than max length.")

    st.divider()

    # Export controls — shown only after summarization
    if st.session_state.summarized:
        st.markdown("### 📥 Export")

        json_schema = st.radio(
            "JSON schema",
            options=["minimal", "standard", "full"],
            index=1,
            horizontal=False,
        )

        meta = {
            "filename": st.session_state.extraction_result.filename
            if st.session_state.extraction_result
            else "",
            "page_count": st.session_state.extraction_result.page_count
            if st.session_state.extraction_result
            else 0,
            "word_count": st.session_state.preprocess_result.word_count
            if st.session_state.preprocess_result
            else 0,
            "model": selected_model,
        }
        summary_text = st.session_state.abstractive_summary or ""

        try:
            txt_bytes = Exporter.to_txt(summary_text)
            st.download_button(
                "⬇ Download TXT",
                data=txt_bytes,
                file_name="summary.txt",
                mime="text/plain",
            )
        except Exception as e:
            st.error(f"TXT export error: {e}")

        try:
            json_bytes = Exporter.to_json(summary_text, meta, schema=json_schema)
            st.download_button(
                "⬇ Download JSON",
                data=json_bytes,
                file_name="summary.json",
                mime="application/json",
            )
        except Exception as e:
            st.error(f"JSON export error: {e}")

        try:
            pdf_bytes = Exporter.to_pdf(
                summary_text,
                filename=meta["filename"],
            )
            st.download_button(
                "⬇ Download PDF",
                data=pdf_bytes,
                file_name="summary.pdf",
                mime="application/pdf",
            )
        except Exception as e:
            st.error(f"PDF export error: {e}")

# ------------------------------------------------------------------
# Main area — extraction + display
# ------------------------------------------------------------------

if uploaded_file is not None:
    file_bytes = uploaded_file.read()

    # Run extraction only when a new file is uploaded
    if (
        st.session_state.extraction_result is None
        or st.session_state.extraction_result.filename != uploaded_file.name
    ):
        with st.spinner("Extracting text from PDF…"):
            try:
                extractor = PDFExtractor()
                extraction = extractor.extract(file_bytes, filename=uploaded_file.name)
                st.session_state.extraction_result = extraction

                preprocessor = TextPreprocessor()
                preprocess = preprocessor.clean(extraction.pages)
                st.session_state.preprocess_result = preprocess

                # Reset summaries on new file
                st.session_state.abstractive_summary = None
                st.session_state.extractive_summary = None
                st.session_state.bullet_summary = []
                st.session_state.summarized = False

                logger.info("File '%s' loaded: %d pages", uploaded_file.name, extraction.page_count)

            except PDFSummarizerError as e:
                logger.error("Extraction error: %s", e, exc_info=True)
                st.error(f"**Extraction failed:** {e}")
                st.stop()
            except Exception as e:
                logger.error("Unexpected extraction error: %s", e, exc_info=True)
                st.error(f"**Unexpected error during extraction:** {e}")
                st.stop()

    extraction = st.session_state.extraction_result
    preprocess = st.session_state.preprocess_result

    # ── Scanned PDF warning ──────────────────────────────────────
    ocr_attempt = False
    if extraction.is_scanned:
        st.warning(
            "⚠️ **Scanned PDF detected** — most pages contain little or no selectable text. "
            f"({len(extraction.scanned_page_indices)} of {extraction.page_count} pages appear scanned.)"
        )
        ocr_attempt = st.checkbox(
            "Attempt OCR (requires Tesseract installed on your system)",
            value=False,
        )

        if ocr_attempt:
            with st.spinner("Running OCR… this may take a while."):
                try:
                    extractor = PDFExtractor()
                    extraction = extractor.extract_with_ocr(file_bytes, filename=uploaded_file.name)
                    preprocessor = TextPreprocessor()
                    preprocess = preprocessor.clean(extraction.pages)
                    st.session_state.extraction_result = extraction
                    st.session_state.preprocess_result = preprocess
                    st.success("OCR complete!")
                except PDFSummarizerError as e:
                    logger.error("OCR failed: %s", e, exc_info=True)
                    st.error(f"**OCR failed:** {e}")

    # ── Stats row ────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="stat-card"><div class="value">{extraction.page_count}</div>'
            f'<div class="label">Pages</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="stat-card"><div class="value">{preprocess.word_count:,}</div>'
            f'<div class="label">Words</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="stat-card"><div class="value">{preprocess.char_count:,}</div>'
            f'<div class="label">Characters</div></div>',
            unsafe_allow_html=True,
        )
    with col4:
        model_short = selected_model.split("/")[-1]
        st.markdown(
            f'<div class="stat-card"><div class="value" style="font-size:1rem">{model_short}</div>'
            f'<div class="label">Model</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Extracted text tabs ──────────────────────────────────────
    text_tab, meta_tab = st.tabs(["📝 Extracted Text", "ℹ️ Metadata"])

    with text_tab:
        st.text_area(
            "Raw extracted text (scroll to explore)",
            value=preprocess.text,
            height=300,
            label_visibility="collapsed",
        )

    with meta_tab:
        st.json(
            {
                "filename": extraction.filename,
                "page_count": extraction.page_count,
                "is_scanned": extraction.is_scanned,
                "scanned_pages": extraction.scanned_page_indices,
                "word_count": preprocess.word_count,
                "char_count": preprocess.char_count,
                "model": selected_model,
                "min_length": min_len,
                "max_length": max_len,
            }
        )

    st.divider()

    # ── Summarize button ─────────────────────────────────────────
    if st.button("🚀 Summarize", type="primary", use_container_width=True, disabled=(min_len >= max_len)):
        progress_bar = st.progress(0.0)
        status_text = st.empty()

        def progress_cb(step: int, total: int, message: str) -> None:
            frac = step / max(total, 1)
            progress_bar.progress(min(frac, 1.0))
            status_text.markdown(f"*{message}*")
            logger.debug("Progress %d/%d: %s", step, total, message)

        try:
            summarizer = get_summarizer(selected_model)

            # Abstractive
            status_text.markdown("*Starting abstractive summarization…*")
            abstractive = summarizer.summarize_abstractive(
                preprocess.text,
                min_len=min_len,
                max_len=max_len,
                progress_cb=progress_cb,
            )
            st.session_state.abstractive_summary = abstractive

            # Extractive
            progress_bar.progress(0.8)
            status_text.markdown("*Running extractive summarization…*")
            extractive = summarizer.summarize_extractive(preprocess.text, n_sentences=5)
            st.session_state.extractive_summary = extractive

            # Bullets
            progress_bar.progress(0.95)
            status_text.markdown("*Generating bullet points…*")
            bullets = summarizer.summarize_bullets(abstractive)
            st.session_state.bullet_summary = bullets

            progress_bar.progress(1.0)
            status_text.markdown("✅ **Done!**")
            st.session_state.summarized = True
            st.session_state.last_model = selected_model

        except PDFSummarizerError as e:
            logger.error("Summarization error: %s", e, exc_info=True)
            st.error(f"**Summarization failed:** {e}")
        except Exception as e:
            logger.error("Unexpected summarization error: %s", e, exc_info=True)
            st.error(f"**Unexpected error:** {e}")

    # ── Summary results ──────────────────────────────────────────
    if st.session_state.summarized:
        st.markdown("### 📊 Summary Results")

        abs_tab, ext_tab, bul_tab = st.tabs(
            ["✨ Abstractive", "📌 Extractive", "🔵 Bullet Points"]
        )

        with abs_tab:
            st.markdown(
                f'<div class="summary-card">{st.session_state.abstractive_summary}</div>',
                unsafe_allow_html=True,
            )

        with ext_tab:
            st.markdown(
                f'<div class="summary-card">{st.session_state.extractive_summary}</div>',
                unsafe_allow_html=True,
            )

        with bul_tab:
            if st.session_state.bullet_summary:
                bullets_html = "<ul class='bullet-list'>" + "".join(
                    f"<li>{b}</li>" for b in st.session_state.bullet_summary
                ) + "</ul>"
                st.markdown(
                    f'<div class="summary-card">{bullets_html}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.info("No bullet points generated.")

else:
    # ── Landing state ────────────────────────────────────────────
    st.markdown(
        """
        <div style="text-align:center; padding: 4rem 2rem; color: #888;">
            <div style="font-size: 4rem; margin-bottom: 1rem;">📂</div>
            <h3 style="color: #aaa; font-weight: 500;">Upload a PDF to get started</h3>
            <p style="max-width: 400px; margin: 0 auto; font-size: 0.9rem;">
                Use the sidebar to upload your document, configure the model,
                and adjust summary length. Supports text-based and scanned PDFs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
