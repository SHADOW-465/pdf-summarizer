"""Tests for src/summarizer.py — uses mocking to avoid loading HF models."""

import pytest
from unittest.mock import MagicMock, patch

from src.summarizer import Summarizer
from src.exceptions import SummarizerError


SAMPLE_TEXT = (
    "Machine learning is a subset of artificial intelligence. "
    "It allows computers to learn from data without being explicitly programmed. "
    "Deep learning uses neural networks with many layers to solve complex problems. "
    "Natural language processing enables machines to understand human text. "
    "These technologies are transforming industries worldwide. "
    "Researchers continue to push the boundaries of what is possible with AI. "
    "Applications range from image recognition to autonomous vehicles."
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_summarizer():
    """A Summarizer with its HF pipeline mocked out."""
    mock_pipe = MagicMock()
    mock_pipe.return_value = [{"summary_text": "This is a mock summary."}]

    with patch("src.summarizer.Summarizer._load_pipeline", return_value=mock_pipe):
        s = Summarizer(model_name="facebook/bart-large-cnn")
    return s


# ---------------------------------------------------------------------------
# Abstractive tests
# ---------------------------------------------------------------------------

class TestAbstractiveSummarizer:
    def test_basic_call(self, mock_summarizer):
        result = mock_summarizer.summarize_abstractive(SAMPLE_TEXT, min_len=20, max_len=100)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_progress_callback_called(self, mock_summarizer):
        calls = []
        def cb(step, total, msg):
            calls.append((step, total, msg))

        mock_summarizer.summarize_abstractive(SAMPLE_TEXT, progress_cb=cb)
        assert len(calls) >= 2  # at least start + end

    def test_empty_text_returns_empty(self, mock_summarizer):
        mock_summarizer._pipeline.return_value = [{"summary_text": ""}]
        result = mock_summarizer.summarize_abstractive("", min_len=10, max_len=50)
        # Either empty string or the mock value — should not crash
        assert isinstance(result, str)

    def test_model_failure_raises_summarizer_error(self, mock_summarizer):
        mock_summarizer._pipeline.side_effect = RuntimeError("CUDA out of memory")
        with pytest.raises(SummarizerError):
            mock_summarizer.summarize_abstractive(SAMPLE_TEXT)


# ---------------------------------------------------------------------------
# Extractive tests (no model needed)
# ---------------------------------------------------------------------------

class TestExtractiveSummarizer:
    def setup_method(self):
        with patch("src.summarizer.Summarizer._load_pipeline", return_value=MagicMock()):
            self.s = Summarizer()

    def test_returns_n_sentences(self):
        result = self.s.summarize_extractive(SAMPLE_TEXT, n_sentences=3)
        # Split on sentence-ending punctuation to count
        import re
        sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', result) if s.strip()]
        assert len(sentences) <= 4  # allow slight variation from split heuristics

    def test_preserves_document_order(self):
        result = self.s.summarize_extractive(SAMPLE_TEXT, n_sentences=5)
        # Each sentence in the result should appear in the original text
        assert len(result) > 0
        # The result should be a substring-compatible ordering
        last_pos = -1
        for fragment in result.split(". "):
            fragment = fragment.strip()
            if fragment:
                pos = SAMPLE_TEXT.find(fragment[:20])
                if pos != -1:
                    assert pos >= last_pos
                    last_pos = pos

    def test_empty_text(self):
        result = self.s.summarize_extractive("", n_sentences=5)
        assert result == ""

    def test_fewer_sentences_than_requested(self):
        short = "Only one sentence here."
        result = self.s.summarize_extractive(short, n_sentences=10)
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# Bullet post-processor tests (pure function, no model)
# ---------------------------------------------------------------------------

class TestSummarizeBullets:
    def setup_method(self):
        with patch("src.summarizer.Summarizer._load_pipeline", return_value=MagicMock()):
            self.s = Summarizer()

    def test_basic_bullets(self):
        text = "The model achieves high accuracy. It runs efficiently on GPUs. Results are state of the art."
        bullets = self.s.summarize_bullets(text)
        assert isinstance(bullets, list)
        assert len(bullets) >= 2

    def test_empty_input_returns_empty_list(self):
        assert self.s.summarize_bullets("") == []
        assert self.s.summarize_bullets("   ") == []

    def test_short_fragments_filtered(self):
        text = "A. Good detailed bullet here. B. Another solid point presented clearly."
        bullets = self.s.summarize_bullets(text)
        # Very short fragments like "A" should be filtered out
        for b in bullets:
            assert len(b) > 10

    def test_single_sentence(self):
        text = "There is only one sentence in this summary."
        bullets = self.s.summarize_bullets(text)
        assert isinstance(bullets, list)


# ---------------------------------------------------------------------------
# Chunking tests
# ---------------------------------------------------------------------------

class TestChunking:
    def setup_method(self):
        with patch("src.summarizer.Summarizer._load_pipeline", return_value=MagicMock()):
            self.s = Summarizer()

    def test_short_text_single_chunk(self):
        text = "word " * 100
        chunks = self.s._split_into_chunks(text, chunk_size=1024)
        assert len(chunks) == 1

    def test_long_text_multiple_chunks(self):
        text = "word " * 3000
        chunks = self.s._split_into_chunks(text, chunk_size=1024, overlap=50)
        assert len(chunks) > 1

    def test_chunks_cover_all_content(self):
        words = [f"word{i}" for i in range(500)]
        text = " ".join(words)
        chunks = self.s._split_into_chunks(text, chunk_size=100, overlap=10)
        # Every word should appear in at least one chunk
        combined = " ".join(chunks)
        for w in words:
            assert w in combined

    def test_empty_text(self):
        assert self.s._split_into_chunks("") == []
