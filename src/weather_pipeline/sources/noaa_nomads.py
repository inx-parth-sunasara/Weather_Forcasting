"""NOAA NOMADS fallback data source with bounded pooled requests.Session and urllib fallback."""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.request
from typing import Any, Optional, Tuple

from .base import BaseDataSource
from ..core.constants import DEFAULT_USER_AGENT


class NOAANOMADSSource(BaseDataSource):
    """Data source for NOAA NOMADS HTTP server."""

    _RATE_LOCK = threading.Lock()
    _LAST_REQ_TS: float = 0.0

    def __init__(
        self,
        base_url: str,
        timeout: int = 90,
        user_agent: str = DEFAULT_USER_AGENT,
        pool_maxsize: int = 4,
        min_interval_sec: Optional[float] = None,
    ) -> None:
        super().__init__(name="noaa_nomads", base_url=base_url, timeout=timeout, user_agent=user_agent)
        self.pool_maxsize = pool_maxsize
        if min_interval_sec is None:
            import os
            min_interval_sec = float(os.environ.get("NOMADS_MIN_INTERVAL_SEC") or 0.5)
        self.min_interval_sec = max(0.0, float(min_interval_sec))
        self._session: Optional[Any] = None

    def _throttle(self) -> None:
        if self.min_interval_sec <= 0.0:
            return
        with NOAANOMADSSource._RATE_LOCK:
            now = time.monotonic()
            wait = self.min_interval_sec - (now - NOAANOMADSSource._LAST_REQ_TS)
            if wait > 0:
                time.sleep(wait)
            NOAANOMADSSource._LAST_REQ_TS = time.monotonic()

    def _get_session(self) -> Optional[Any]:
        if self._session is None:
            try:
                import requests
                from requests.adapters import HTTPAdapter

                sess = requests.Session()
                adapter = HTTPAdapter(pool_connections=self.pool_maxsize, pool_maxsize=self.pool_maxsize)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                sess.headers.update({"User-Agent": self.user_agent})
                self._session = sess
            except ImportError:
                self._session = False
        return self._session if self._session is not False else None

    def build_file_url(self, relative_path: str) -> str:
        return f"{self.base_url}/{relative_path.lstrip('/')}"

    def check_availability(self, relative_path: str) -> bool:
        self._throttle()
        url = self.build_file_url(relative_path)
        sess = self._get_session()
        if sess is not None:
            try:
                resp = sess.head(url, timeout=self.timeout, allow_redirects=True)
                return resp.status_code in (200, 206)
            except Exception:
                return False
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status in (200, 206)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            return False

    def fetch_bytes(self, relative_path: str, byte_range: Optional[Tuple[int, Optional[int]]] = None) -> bytes:
        url = self.build_file_url(relative_path)
        headers = {"User-Agent": self.user_agent}
        if byte_range is not None:
            start, end = byte_range
            headers["Range"] = f"bytes={start}-{end}" if end is not None else f"bytes={start}-"
        sess = self._get_session()
        if sess is not None:
            resp = sess.get(url, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.content
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()
