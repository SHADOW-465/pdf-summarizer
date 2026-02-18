"""Text preprocessing module — cleans extracted PDF text."""

import logging
import re
from collections import Counter
from dataclasses import dataclass

from .exceptions import PreprocessorError

logger = logging.getLogger(__name__)

# Matches standalone page numbers like "- 12 -", "12", "– 3 –"
PAGE_NUMBER_RE = re.compile(r"^\s*[-–]?\s*\d+\s*[-–]?\s*$", re.MULTILINE)


@dataclass
class PreprocessResult:
    text: str
    word_count: int
    char_count: int


class TextPreprocessor:
    """Cleans and normalizes extracted PDF text."""

    def __init__(self, header_footer_threshold: float = 0.5):
        """
        Args:
            header_footer_threshold: Lines appearing in at least this fraction
                of pages are considered headers/footers and removed.
        """
        self.header_footer_threshold = header_footer_threshold

    def clean(self, pages: list[str]) -> PreprocessResult:
        """
        Clean a list of per-page strings into a single normalized string.

        Steps:
            1. Detect and remove repeated headers/footers.
            2. Remove standalone page number lines.
            3. Normalize whitespace.

        Args:
            pages: List of raw page text strings.

        Returns:
            PreprocessResult with cleaned text and statistics.

        Raises:
            PreprocessorError: On unexpected failures.
        """
        if not pages:
            return PreprocessResult(text="", word_count=0, char_count=0)

        try:
            repeated = self._detect_repeated_lines(pages)
            cleaned_pages = [self._clean_page(p, repeated) for p in pages]
            combined = "\n\n".join(cleaned_pages)
            combined = self._normalize_whitespace(combined)

            word_count = len(combined.split())
            char_count = len(combined)

            logger.info(
                "Preprocessed %d pages → %d words, %d chars; removed %d repeated lines",
                len(pages),
                word_count,
                char_count,
                len(repeated),
            )
            return PreprocessResult(text=combined, word_count=word_count, char_count=char_count)

        except PreprocessorError:
            raise
        except Exception as exc:
            logger.error("Preprocessing failed: %s", exc, exc_info=True)
            raise PreprocessorError(f"Text preprocessing failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _detect_repeated_lines(self, pages: list[str]) -> set[str]:
        """Return lines that appear in >= threshold fraction of pages."""
        n_pages = len(pages)
        line_page_counts: Counter = Counter()

        for page_text in pages:
            # Deduplicate within a single page before counting
            page_lines = {
                line.strip()
                for line in page_text.splitlines()
                if line.strip()
            }
            for line in page_lines:
                line_page_counts[line] += 1

        threshold_count = max(2, int(n_pages * self.header_footer_threshold))
        repeated = {
            line
            for line, count in line_page_counts.items()
            if count >= threshold_count and len(line) < 200  # ignore very long repeated text
        }
        logger.debug("Detected %d repeated header/footer lines", len(repeated))
        return repeated

    def _clean_page(self, text: str, repeated_lines: set[str]) -> str:
        """Remove repeated lines and page numbers from a single page."""
        lines = text.splitlines()
        cleaned: list[str] = []
        for line in lines:
            stripped = line.strip()
            # Skip empty, repeated, or page-number lines
            if not stripped:
                continue
            if stripped in repeated_lines:
                continue
            if PAGE_NUMBER_RE.match(stripped):
                continue
            cleaned.append(line)
        return "\n".join(cleaned)

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Collapse multiple spaces and reduce excessive blank lines."""
        # Collapse horizontal whitespace runs (but keep newlines)
        text = re.sub(r"[ \t]+", " ", text)
        # Collapse 3+ consecutive newlines to 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
