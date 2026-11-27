"""Abstract base class for persistent storage."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class BaseStorageBackend(ABC):
    """Abstract interface for storing generated weather maps and animations."""

    @abstractmethod
    def save_artifact(self, local_source: Path, relative_destination: str) -> str:
        """Save a file to the storage backend. Returns public or storage URI."""
        pass

    @abstractmethod
    def exists(self, relative_destination: str) -> bool:
        """Check whether an artifact already exists in storage."""
        pass
