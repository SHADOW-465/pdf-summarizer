"""PDF text extraction module."""

import io
import logging
from dataclasses import dataclass, field
from typing import Optional

from .exceptions import ExtractorError

logger = logging.getLogger(__name__)

SCANNED_CHAR_THRESHOLD = 10  # pages with fewer chars are considered scanned


@dataclass
class ExtractionResult:
    pages: list[str]
    page_count: int
    filename: str
    is_scanned: bool = False
    scanned_page_indices: list[int] = field(default_factory=list)


class PDFExtractor:
    """Extracts text from PDF files using pypdf."""

    def extract(self, file_bytes: bytes, filename: str = "document.pdf") -> ExtractionResult:
        """
        Extract text from PDF bytes.

        Args:
            file_bytes: Raw PDF file bytes.
            filename: Original filename (for metadata).

        Returns:
            ExtractionResult with pages list and metadata.

        Raises:
            ExtractorError: If the PDF cannot be read.
        """
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ExtractorError("pypdf is not installed. Run: pip install pypdf")

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except Exception as exc:
            logger.error("Failed to open PDF: %s", exc, exc_info=True)
            raise ExtractorError(f"Could not read PDF file: {exc}") from exc

        pages: list[str] = []
        scanned_indices: list[int] = []

        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                logger.warning("Failed to extract text from page %d: %s", i + 1, exc)
                text = ""

            pages.append(text)
            if len(text.strip()) < SCANNED_CHAR_THRESHOLD:
                scanned_indices.append(i)

        is_scanned = len(scanned_indices) > len(pages) * 0.5 if pages else False

        logger.info(
            "Extracted %d pages from '%s'; scanned=%s",
            len(pages),
            filename,
            is_scanned,
        )

        return ExtractionResult(
            pages=pages,
            page_count=len(pages),
            filename=filename,
            is_scanned=is_scanned,
            scanned_page_indices=scanned_indices,
        )

    def extract_with_ocr(
        self,
        file_bytes: bytes,
        filename: str = "document.pdf",
        dpi: int = 300,
    ) -> ExtractionResult:
        """
        Extract text from a scanned PDF using OCR (pytesseract + pdf2image).

        Args:
            file_bytes: Raw PDF file bytes.
            filename: Original filename.
            dpi: DPI for image rendering.

        Returns:
            ExtractionResult with OCR-extracted text.

        Raises:
            ExtractorError: If OCR dependencies are missing or fail.
        """
        try:
            import pytesseract
            from pdf2image import convert_from_bytes
        except ImportError as exc:
            raise ExtractorError(
                "OCR requires pytesseract and pdf2image. "
                "Install them and ensure Tesseract is on your PATH."
            ) from exc

        try:
            images = convert_from_bytes(file_bytes, dpi=dpi)
        except Exception as exc:
            logger.error("pdf2image conversion failed: %s", exc, exc_info=True)
            raise ExtractorError(f"Failed to convert PDF to images for OCR: {exc}") from exc

        pages: list[str] = []
        for i, img in enumerate(images):
            try:
                text = pytesseract.image_to_string(img)
            except Exception as exc:
                logger.warning("OCR failed for page %d: %s", i + 1, exc)
                text = ""
            pages.append(text)

        logger.info("OCR extracted %d pages from '%s'", len(pages), filename)

        return ExtractionResult(
            pages=pages,
            page_count=len(pages),
            filename=filename,
            is_scanned=True,
            scanned_page_indices=list(range(len(pages))),
        )
