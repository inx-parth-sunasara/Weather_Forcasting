"""Data sources tier: interfaces and provider implementations."""

from .base import BaseDataSource
from .aws_s3 import AWSS3Source
from .noaa_nomads import NOAANOMADSSource
from .fallback import SourceManager

__all__ = ["BaseDataSource", "AWSS3Source", "NOAANOMADSSource", "SourceManager"]
