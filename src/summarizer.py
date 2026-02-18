"""Summarization module — abstractive, extractive, and bullet-point modes."""

from __future__ import annotations

import logging
import re
from typing import Callable, Optional

from .exceptions import SummarizerError

logger = logging.getLogger(__name__)

AVAILABLE_MODELS: list[str] = [
    "facebook/bart-large-cnn",
    "sshleifer/distilbart-cnn-12-6",
    "google/flan-t5-base",
]

# Internal chunking config (not exposed in UI)
DEFAULT_CHUNK_SIZE = 1024  # approximate token count
DEFAULT_CHUNK_OVERLAP = 50

ProgressCallback = Callable[[int, int, str], None]


def _noop_progress(step: int, total: int, message: str) -> None:
    logger.debug("Progress [%d/%d]: %s", step, total, message)


class Summarizer:
    """Wraps a HuggingFace summarization pipeline with three summary modes."""

    def __init__(self, model_name: str = "facebook/bart-large-cnn"):
        self.model_name = model_name
        self._pipeline = self._load_pipeline(model_name)

    @staticmethod
    def _load_pipeline(model_name: str):
        """Load (and cache on disk via HF_HOME) the summarization pipeline."""
        try:
            from transformers import pipeline as hf_pipeline

            pipe = hf_pipeline(
                "summarization",
                model=model_name,
                tokenizer=model_name,
            )
            logger.info("Loaded model '%s'", model_name)
            return pipe
        except Exception as exc:
            logger.error("Failed to load model '%s': %s", model_name, exc, exc_info=True)
            raise SummarizerError(f"Could not load model '{model_name}': {exc}") from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def summarize_abstractive(
        self,
        text: str,
        min_len: int = 50,
        max_len: int = 300,
        progress_cb: Optional[ProgressCallback] = None,
    ) -> str:
        """
        Generate an abstractive summary using the loaded HF model.

        Long texts are chunked; each chunk is summarized, then the partial
        summaries are merged with a second-pass summarization.

        Args:
            text: Cleaned input text.
            min_len: Minimum summary token length.
            max_len: Maximum summary token length per chunk.
            progress_cb: Optional callback(step, total, message).

        Returns:
            Final merged summary string.
        """
        cb = progress_cb or _noop_progress

        try:
            chunks = self._split_into_chunks(text)
            n = len(chunks)
            partial_summaries: list[str] = []

            cb(0, n + 1, f"Splitting text into {n} chunk(s)...")

            for i, chunk in enumerate(chunks):
                cb(i + 1, n + 1, f"Summarizing chunk {i + 1}/{n}...")
                result = self._pipeline(
                    chunk,
                    min_length=min(min_len, 30),
                    max_length=max_len,
                    do_sample=False,
                    truncation=True,
                )
                partial_summaries.append(result[0]["summary_text"])

            if len(partial_summaries) > 1:
                cb(n + 1, n + 1, "Merging chunk summaries...")
                merged_input = " ".join(partial_summaries)
                final_result = self._pipeline(
                    merged_input,
                    min_length=min_len,
                    max_length=max_len,
                    do_sample=False,
                    truncation=True,
                )
                summary = final_result[0]["summary_text"]
            else:
                cb(n + 1, n + 1, "Done.")
                summary = partial_summaries[0] if partial_summaries else ""

            logger.info("Abstractive summary: %d chars", len(summary))
            return summary

        except SummarizerError:
            raise
        except Exception as exc:
            logger.error("Abstractive summarization failed: %s", exc, exc_info=True)
            raise SummarizerError(f"Abstractive summarization failed: {exc}") from exc

    def summarize_extractive(self, text: str, n_sentences: int = 5) -> str:
        """
        Generate an extractive summary using TF-IDF sentence scoring.

        Selects the top-N highest-scoring sentences and returns them in
        their original document order.

        Args:
            text: Cleaned input text.
            n_sentences: Number of sentences to extract.

        Returns:
            Extracted sentences joined into a paragraph.
        """
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
        except ImportError:
            raise SummarizerError("scikit-learn is required for extractive summarization.")

        try:
            sentences = self._split_sentences(text)
            if not sentences:
                return ""

            n = min(n_sentences, len(sentences))

            # Build TF-IDF matrix (each sentence is a "document")
            vectorizer = TfidfVectorizer(stop_words="english")
            tfidf_matrix = vectorizer.fit_transform(sentences)

            # Score = sum of TF-IDF weights for each sentence
            scores = tfidf_matrix.sum(axis=1).A1  # numpy array

            # Pick top-N indices, preserve original order
            top_indices = sorted(
                sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n]
            )
            summary = " ".join(sentences[i] for i in top_indices)
            logger.info("Extractive summary: %d sentences, %d chars", n, len(summary))
            return summary

        except SummarizerError:
            raise
        except Exception as exc:
            logger.error("Extractive summarization failed: %s", exc, exc_info=True)
            raise SummarizerError(f"Extractive summarization failed: {exc}") from exc

    @staticmethod
    def summarize_bullets(abstractive_text: str) -> list[str]:
        """
        Convert an abstractive summary into a bullet-point list.

        Splits on sentence boundaries and formats each as a bullet.

        Args:
            abstractive_text: A paragraph-form abstractive summary.

        Returns:
            List of bullet strings (without leading "• ").
        """
        if not abstractive_text.strip():
            return []

        # Split on ". " or ".\n" and clean up
        raw = re.split(r"\.(?:\s+|\n)", abstractive_text)
        bullets = []
        for item in raw:
            item = item.strip().rstrip(".")
            if len(item) > 10:  # filter very short fragments
                bullets.append(item)
        return bullets

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _split_into_chunks(
        self,
        text: str,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> list[str]:
        """Split text into overlapping word-based chunks."""
        words = text.split()
        if not words:
            return []

        chunks: list[str] = []
        start = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunks.append(chunk)
            if end == len(words):
                break
            start = end - overlap  # slide with overlap

        return chunks

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences using simple regex heuristics."""
        # Split on ". ", "! ", "? " followed by uppercase
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)
        return [s.strip() for s in sentences if s.strip()]
