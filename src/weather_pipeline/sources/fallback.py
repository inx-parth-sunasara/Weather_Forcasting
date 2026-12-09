"""Source manager coordinating primary provider and fallback logic."""

from __future__ import annotations

import threading
import time
from typing import Dict, Optional, Tuple
from .base import BaseDataSource
from ..core.logging import get_logger
from ..core.exceptions import SourceUnavailableError

logger = get_logger(__name__)


class SourceManager:
    """Coordinates requests with primary data source and transparent fallback."""

    def __init__(
        self,
        primary: BaseDataSource,
        fallback: Optional[BaseDataSource] = None,
        max_retries: int = 3,
        backoff_factor: float = 2.0,
        per_source_max_concurrent: int = 4,
        min_interval_sec: float = 0.0,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.per_source_max_concurrent = max(1, int(per_source_max_concurrent))
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._rate_lock = threading.Lock()
        self._last_req_ts: Dict[str, float] = {}
        self._semaphores: Dict[str, threading.BoundedSemaphore] = {
            primary.name: threading.BoundedSemaphore(self.per_source_max_concurrent)
        }
        if fallback is not None:
            self._semaphores[fallback.name] = threading.BoundedSemaphore(self.per_source_max_concurrent)

    def _sem_for(self, source_name: str) -> threading.BoundedSemaphore:
        sem = self._semaphores.get(source_name)
        if sem is None:
            sem = threading.BoundedSemaphore(self.per_source_max_concurrent)
            self._semaphores[source_name] = sem
        return sem

    def _throttle(self, source_name: str) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with self._rate_lock:
            now = time.monotonic()
            last = self._last_req_ts.get(source_name, 0.0)
            wait = self.min_interval_sec - (now - last)
            if wait > 0:
                time.sleep(wait)
            self._last_req_ts[source_name] = time.monotonic()

    def _sleep_for_retry(self, attempt: int, exc: Exception) -> None:
        sleep_s = self.backoff_factor ** (attempt - 1)
        headers = getattr(exc, "headers", None) or getattr(getattr(exc, "response", None), "headers", None)
        if headers:
            ra = headers.get("Retry-After")
            if ra is not None:
                try:
                    sleep_s = max(sleep_s, min(float(ra), 60.0))
                except (TypeError, ValueError):
                    pass
        if sleep_s > 0:
            time.sleep(sleep_s)

    def get_source_by_name(self, source_name: str) -> BaseDataSource:
        if self.primary.name == source_name:
            return self.primary
        if self.fallback is not None and self.fallback.name == source_name:
            return self.fallback
        raise ValueError(f"Unknown source name: {source_name}")

    def check_availability(self, relative_path: str) -> Tuple[bool, Optional[str]]:
        """Check availability on primary, then fallback. Returns (is_available, source_name)."""
        with self._sem_for(self.primary.name):
            if self.primary.check_availability(relative_path):
                return True, self.primary.name
        if self.fallback is not None:
            with self._sem_for(self.fallback.name):
                if self.fallback.check_availability(relative_path):
                    return True, self.fallback.name
        return False, None

    def fetch_from_source(
        self,
        source_name: str,
        relative_path: str,
        byte_range: Optional[Tuple[int, Optional[int]]] = None,
    ) -> bytes:
        """Fetch directly from a pinned source with retries (ensuring idx/data consistency)."""
        source = self.get_source_by_name(source_name)
        sem = self._sem_for(source_name)
        last_err: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with sem:
                    self._throttle(source_name)
                    return source.fetch_bytes(relative_path, byte_range)
            except Exception as e:
                last_err = e
                logger.warning(
                    "Pinned source %s attempt %d/%d failed for %s: %s",
                    source_name,
                    attempt,
                    self.max_retries,
                    relative_path,
                    str(e),
                )
                if attempt < self.max_retries:
                    self._sleep_for_retry(attempt, e)
        raise SourceUnavailableError(
            f"Pinned source {source_name} failed for {relative_path}: {last_err}"
        )

    def fetch_with_fallback(
        self,
        relative_path: str,
        byte_range: Optional[Tuple[int, Optional[int]]] = None,
    ) -> tuple[bytes, str]:
        """Attempt primary fetch with retries; fallback to secondary on failure.
        
        Returns:
            Tuple of (payload_bytes, source_name_used)
        """
        prim_sem = self._sem_for(self.primary.name)
        for attempt in range(1, self.max_retries + 1):
            try:
                logger.info(
                    "Attempting primary source %s (try %d/%d) for %s",
                    self.primary.name,
                    attempt,
                    self.max_retries,
                    relative_path,
                )
                with prim_sem:
                    self._throttle(self.primary.name)
                    payload = self.primary.fetch_bytes(relative_path, byte_range)
                return payload, self.primary.name
            except Exception as e:
                logger.warning(
                    "Primary source %s attempt %d failed: %s",
                    self.primary.name,
                    attempt,
                    str(e),
                )
                if attempt < self.max_retries:
                    self._sleep_for_retry(attempt, e)

        if self.fallback is not None:
            logger.info("Failing over to secondary source: %s", self.fallback.name)
            fb_sem = self._sem_for(self.fallback.name)
            for attempt in range(1, self.max_retries + 1):
                try:
                    with fb_sem:
                        self._throttle(self.fallback.name)
                        payload = self.fallback.fetch_bytes(relative_path, byte_range)
                    logger.info("Fallback succeeded with %s", self.fallback.name)
                    return payload, self.fallback.name
                except Exception as e:
                    logger.warning(
                        "Fallback source %s attempt %d failed: %s",
                        self.fallback.name,
                        attempt,
                        str(e),
                    )
                    if attempt < self.max_retries:
                        self._sleep_for_retry(attempt, e)

        raise SourceUnavailableError(
            f"Failed to retrieve {relative_path} from both primary ({self.primary.name}) "
            f"and fallback ({getattr(self.fallback, 'name', 'None')})"
        )
