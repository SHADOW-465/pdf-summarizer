"""Tests for src/extractor.py."""

import io
import pytest

from src.exceptions import ExtractorError
from src.extractor import PDFExtractor, SCANNED_CHAR_THRESHOLD


# ---------------------------------------------------------------------------
# Helpers — build minimal in-memory PDFs with pypdf / reportlab
# ---------------------------------------------------------------------------

def _make_pdf_bytes(pages_text: list[str]) -> bytes:
    """Create a minimal PDF in memory with the given page texts."""
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import SimpleDocTemplate, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []
    for i, text in enumerate(pages_text):
        story.append(Paragraph(text or " ", styles["Normal"]))
        # Force new page between entries (except last)
        if i < len(pages_text) - 1:
            from reportlab.platypus import PageBreak
            story.append(PageBreak())
    doc.build(story)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPDFExtractor:
    def setup_method(self):
        self.extractor = PDFExtractor()

    def test_basic_extraction(self):
        pdf_bytes = _make_pdf_bytes(["Hello world, this is page one.", "Second page content here."])
        result = self.extractor.extract(pdf_bytes, filename="test.pdf")

        assert result.page_count == 2
        assert result.filename == "test.pdf"
        assert len(result.pages) == 2
        # At least one page has substantial text
        assert any(len(p.strip()) > 5 for p in result.pages)

    def test_single_page(self):
        pdf_bytes = _make_pdf_bytes(["Single page with enough text to not be scanned."])
        result = self.extractor.extract(pdf_bytes)

        assert result.page_count == 1
        assert not result.is_scanned

    def test_scanned_detection(self):
        """A page with very little text should be flagged as scanned."""
        # We can't truly create a "scanned" PDF in-memory easily, but we can
        # test the detection logic by patching pypdf.
        from unittest.mock import MagicMock, patch

        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""  # empty = scanned

        mock_reader = MagicMock()
        mock_reader.pages = [mock_page, mock_page, mock_page]

        with patch("src.extractor.PdfReader", return_value=mock_reader):
            result = self.extractor.extract(b"fake", filename="scanned.pdf")

        assert result.is_scanned is True
        assert result.page_count == 3
        assert result.scanned_page_indices == [0, 1, 2]

    def test_corrupt_pdf_raises_extractor_error(self):
        with pytest.raises(ExtractorError):
            self.extractor.extract(b"not a pdf at all", filename="bad.pdf")

    def test_filename_stored(self):
        pdf_bytes = _make_pdf_bytes(["Content"])
        result = self.extractor.extract(pdf_bytes, filename="my_report.pdf")
        assert result.filename == "my_report.pdf"

    def test_mixed_pages_scanned_detection(self):
        """Only flag as scanned if >50% of pages are short."""
        from unittest.mock import MagicMock, patch

        good_page = MagicMock()
        good_page.extract_text.return_value = "This page has plenty of readable text content."

        bad_page = MagicMock()
        bad_page.extract_text.return_value = ""

        mock_reader = MagicMock()
        # 2 good, 1 bad → not scanned
        mock_reader.pages = [good_page, good_page, bad_page]

        with patch("src.extractor.PdfReader", return_value=mock_reader):
            result = self.extractor.extract(b"fake")

        assert result.is_scanned is False
