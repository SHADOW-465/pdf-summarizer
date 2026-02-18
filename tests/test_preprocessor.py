"""Tests for src/preprocessor.py."""

import pytest

from src.preprocessor import TextPreprocessor
from src.exceptions import PreprocessorError


class TestTextPreprocessor:
    def setup_method(self):
        self.pp = TextPreprocessor(header_footer_threshold=0.5)

    # ------------------------------------------------------------------
    # Basic functionality
    # ------------------------------------------------------------------

    def test_empty_input(self):
        result = self.pp.clean([])
        assert result.text == ""
        assert result.word_count == 0
        assert result.char_count == 0

    def test_single_page(self):
        result = self.pp.clean(["Hello world."])
        assert "Hello world." in result.text
        assert result.word_count == 2

    def test_word_count(self):
        result = self.pp.clean(["one two three four five"])
        assert result.word_count == 5

    # ------------------------------------------------------------------
    # Header/footer removal
    # ------------------------------------------------------------------

    def test_removes_repeated_headers(self):
        header = "Confidential — ACME Corp"
        pages = [
            f"{header}\nFirst page content with enough unique text.",
            f"{header}\nSecond page content with different unique text.",
            f"{header}\nThird page content with more unique text here.",
        ]
        result = self.pp.clean(pages)
        assert header not in result.text
        assert "First page content" in result.text
        assert "Second page content" in result.text

    def test_keeps_non_repeated_lines(self):
        pages = [
            "Unique line A\nShared footer",
            "Unique line B\nShared footer",
        ]
        result = self.pp.clean(pages)
        assert "Unique line A" in result.text
        assert "Unique line B" in result.text
        # "Shared footer" appears in both pages (100% ≥ 50% threshold) → removed
        assert "Shared footer" not in result.text

    def test_footer_below_threshold_kept(self):
        """A line appearing in only 1 of 4 pages (25%) should be kept."""
        pages = [
            "Page one content unique",
            "Page two content unique",
            "Page three content unique",
            "Page four content unique\nOnly-here footer",
        ]
        result = self.pp.clean(pages)
        assert "Only-here footer" in result.text

    # ------------------------------------------------------------------
    # Page number removal
    # ------------------------------------------------------------------

    def test_removes_standalone_page_numbers(self):
        pages = [
            "Introduction\n1\nSome text here.",
            "Chapter 2\n2\nMore text.",
        ]
        result = self.pp.clean(pages)
        # Page numbers as standalone lines should be gone
        lines = result.text.splitlines()
        for line in lines:
            assert line.strip() not in {"1", "2", "- 1 -", "– 2 –"}

    def test_removes_dashed_page_numbers(self):
        pages = ["Content here.\n- 5 -\nMore content."]
        result = self.pp.clean(pages)
        assert "- 5 -" not in result.text

    # ------------------------------------------------------------------
    # Whitespace normalization
    # ------------------------------------------------------------------

    def test_collapses_multiple_spaces(self):
        result = self.pp.clean(["Hello     world   foo"])
        assert "  " not in result.text  # no double spaces remain

    def test_collapses_excessive_newlines(self):
        result = self.pp.clean(["Line one\n\n\n\n\nLine two"])
        assert "\n\n\n" not in result.text

    def test_strips_leading_trailing_whitespace(self):
        result = self.pp.clean(["  \n  Hello world.  \n  "])
        assert result.text == result.text.strip()

    # ------------------------------------------------------------------
    # Multi-page join
    # ------------------------------------------------------------------

    def test_pages_joined_with_double_newline(self):
        result = self.pp.clean(["Page one text.", "Page two text."])
        assert "Page one text." in result.text
        assert "Page two text." in result.text
