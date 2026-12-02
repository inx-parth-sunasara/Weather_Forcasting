"""AWS S3 Open Data source implementation with pooled requests.Session and urllib fallback."""

from __future__ import annotations

import urllib.error
import urllib.request
from typing import Any, Optional, Tuple

from .base import BaseDataSource
from ..core.constants import DEFAULT_USER_AGENT


class AWSS3Source(BaseDataSource):
    """Data source for AWS Open Data public buckets accessible via HTTPS."""

    def __init__(
        self,
        bucket_name: str,
        base_url: str | None = None,
        timeout: int = 90,
        user_agent: str = DEFAULT_USER_AGENT,
        pool_maxsize: int = 16,
    ) -> None:
        url = base_url or f"https://{bucket_name}.s3.amazonaws.com"
        super().__init__(name=f"aws_s3:{bucket_name}", base_url=url, timeout=timeout, user_agent=user_agent)
        self.bucket_name = bucket_name
        self.pool_maxsize = pool_maxsize
        self._session: Optional[Any] = None

    def _get_session(self) -> Optional[Any]:
        if self._session is None:
            import os
            from ..core.logging import get_logger

            log = get_logger(__name__)
            try:
                import requests
                from requests.adapters import HTTPAdapter

                sess = requests.Session()
                adapter = HTTPAdapter(pool_connections=self.pool_maxsize, pool_maxsize=self.pool_maxsize)
                sess.mount("https://", adapter)
                sess.mount("http://", adapter)
                sess.headers.update({"User-Agent": self.user_agent})
                self._session = sess
                log.info("%s HTTP transport: requests.Session (pool_maxsize=%d)", self.name, self.pool_maxsize)
            except ImportError:
                if os.environ.get("WEATHER_REQUIRE_REQUESTS") == "1":
                    raise RuntimeError("requests is required when WEATHER_REQUIRE_REQUESTS=1")
                log.warning("%s HTTP transport: urllib.request fallback (requests not installed)", self.name)
                self._session = False
        return self._session if self._session is not False else None

    def build_file_url(self, relative_path: str) -> str:
        return f"{self.base_url}/{relative_path.lstrip('/')}"

    def check_availability(self, relative_path: str) -> bool:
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
