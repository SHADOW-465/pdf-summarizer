"""Export module — generates TXT, JSON, and PDF downloads."""

from __future__ import annotations

import io
import json
import logging
from datetime import datetime, timezone
from typing import Literal, Optional

from .exceptions import ExporterError

logger = logging.getLogger(__name__)

JsonSchema = Literal["minimal", "standard", "full"]


class Exporter:
    """Static methods for exporting summaries in multiple formats."""

    @staticmethod
    def to_txt(summary: str) -> bytes:
        """
        Encode a summary as UTF-8 plain text bytes.

        Args:
            summary: The summary string.

        Returns:
            Raw UTF-8 bytes.
        """
        try:
            return summary.encode("utf-8")
        except Exception as exc:
            logger.error("TXT export failed: %s", exc, exc_info=True)
            raise ExporterError(f"TXT export failed: {exc}") from exc

    @staticmethod
    def to_json(
        summary: str,
        metadata: dict,
        schema: JsonSchema = "standard",
        chunks: Optional[list[str]] = None,
    ) -> bytes:
        """
        Serialize summary + metadata as JSON bytes.

        Schemas:
            minimal:  {summary, filename}
            standard: {filename, page_count, word_count, model, summary, timestamp}
            full:     standard + {chunks}

        Args:
            summary: The summary text.
            metadata: Dict with keys: filename, page_count, word_count, model.
            schema: Output schema variant.
            chunks: Optional list of text chunks (used for "full" schema).

        Returns:
            JSON-encoded bytes.
        """
        try:
            timestamp = datetime.now(timezone.utc).isoformat()

            if schema == "minimal":
                payload = {
                    "summary": summary,
                    "filename": metadata.get("filename", ""),
                }
            elif schema == "standard":
                payload = {
                    "filename": metadata.get("filename", ""),
                    "page_count": metadata.get("page_count", 0),
                    "word_count": metadata.get("word_count", 0),
                    "model": metadata.get("model", ""),
                    "summary": summary,
                    "timestamp": timestamp,
                }
            elif schema == "full":
                payload = {
                    "filename": metadata.get("filename", ""),
                    "page_count": metadata.get("page_count", 0),
                    "word_count": metadata.get("word_count", 0),
                    "model": metadata.get("model", ""),
                    "summary": summary,
                    "timestamp": timestamp,
                    "chunks": chunks or [],
                }
            else:
                raise ExporterError(f"Unknown JSON schema: '{schema}'")

            return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")

        except ExporterError:
            raise
        except Exception as exc:
            logger.error("JSON export failed: %s", exc, exc_info=True)
            raise ExporterError(f"JSON export failed: {exc}") from exc

    @staticmethod
    def to_pdf(summary: str, filename: str = "summary") -> bytes:
        """
        Render a summary as a clean PDF using reportlab.

        Args:
            summary: The summary text to render.
            filename: Source filename (shown in the PDF header).

        Returns:
            Raw PDF bytes.
        """
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import cm
            from reportlab.lib import colors
            from reportlab.platypus import (
                SimpleDocTemplate,
                Paragraph,
                Spacer,
                HRFlowable,
            )
        except ImportError as exc:
            raise ExporterError(
                "reportlab is required for PDF export. Install with: pip install reportlab"
            ) from exc

        try:
            buffer = io.BytesIO()
            doc = SimpleDocTemplate(
                buffer,
                pagesize=A4,
                leftMargin=2.5 * cm,
                rightMargin=2.5 * cm,
                topMargin=2.5 * cm,
                bottomMargin=2.5 * cm,
            )

            styles = getSampleStyleSheet()

            title_style = ParagraphStyle(
                "Title",
                parent=styles["Heading1"],
                fontSize=18,
                textColor=colors.HexColor("#6C63FF"),
                spaceAfter=6,
            )
            subtitle_style = ParagraphStyle(
                "Subtitle",
                parent=styles["Normal"],
                fontSize=10,
                textColor=colors.grey,
                spaceAfter=12,
            )
            body_style = ParagraphStyle(
                "Body",
                parent=styles["Normal"],
                fontSize=11,
                leading=16,
                spaceAfter=8,
            )

            story = [
                Paragraph("PDF Summary", title_style),
                Paragraph(f"Source: {filename}", subtitle_style),
                HRFlowable(width="100%", thickness=1, color=colors.HexColor("#6C63FF")),
                Spacer(1, 0.4 * cm),
            ]

            # Split on double newlines for paragraph breaks
            for para in summary.split("\n\n"):
                para = para.strip()
                if para:
                    story.append(Paragraph(para.replace("\n", " "), body_style))

            doc.build(story)
            return buffer.getvalue()

        except ExporterError:
            raise
        except Exception as exc:
            logger.error("PDF export failed: %s", exc, exc_info=True)
            raise ExporterError(f"PDF export failed: {exc}") from exc
