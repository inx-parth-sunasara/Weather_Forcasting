"""Custom exceptions for weather forecasting pipeline."""

class PipelineError(Exception):
    """Base exception for all pipeline errors."""


class SourceUnavailableError(PipelineError):
    """Raised when neither primary nor fallback data source can provide the requested file."""


class IndexParseError(PipelineError):
    """Raised when a GRIB .idx sidecar file cannot be parsed or variable span is not found."""


class GribProcessingError(PipelineError):
    """Raised when GRIB file reading, variable extraction, or projection conversion fails."""


class StorageError(PipelineError):
    """Raised when saving outputs to local disk or remote S3 fails."""
