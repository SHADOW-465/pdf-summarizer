"""Custom exception hierarchy for the PDF Summarizer application."""


class PDFSummarizerError(Exception):
    """Base exception for all PDF Summarizer errors."""


class ExtractorError(PDFSummarizerError):
    """Raised when PDF text extraction fails."""


class PreprocessorError(PDFSummarizerError):
    """Raised when text preprocessing fails."""


class SummarizerError(PDFSummarizerError):
    """Raised when summarization fails."""


class ExporterError(PDFSummarizerError):
    """Raised when export generation fails."""
