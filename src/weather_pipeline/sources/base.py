"""Abstract base class for weather data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple


class BaseDataSource(ABC):
    """Abstract data source for downloading weather data and index sidecars."""

    def __init__(self, name: str, base_url: str, timeout: int = 90, user_agent: str = "") -> None:
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.user_agent = user_agent

    @abstractmethod
    def build_file_url(self, relative_path: str) -> str:
        """Construct a complete remote URL for the given relative path."""
        pass

    @abstractmethod
    def check_availability(self, relative_path: str) -> bool:
        """Check whether the remote object exists and is accessible."""
        pass

    @abstractmethod
    def fetch_bytes(self, relative_path: str, byte_range: Optional[Tuple[int, Optional[int]]] = None) -> bytes:
        """Fetch either the whole object or a specific byte range."""
        pass
