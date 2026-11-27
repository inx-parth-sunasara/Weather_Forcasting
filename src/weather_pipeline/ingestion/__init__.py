"""Ingestion tier: index parsing, byte-range downloading and validation."""

from .index_parser import GribIndexParser, IndexRecord
from .validator import GribValidator
from .download_manager import DownloadManager

__all__ = ["GribIndexParser", "IndexRecord", "GribValidator", "DownloadManager"]
