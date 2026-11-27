"""NOAA NOMADS data source implementation."""

from __future__ import annotations

import urllib.request
import urllib.error
from typing import Optional, Tuple
from .base import BaseDataSource
from ..core.constants import DEFAULT_USER_AGENT


class NOAANOMADSSource(BaseDataSource):
    """Data source for operational NOAA NOMADS HTTP endpoints."""

    def __init__(
        self,
        base_url: str = "https://nomads.ncep.noaa.gov/pub/data/nccf/com",
        timeout: int = 90,
        user_agent: str = DEFAULT_USER_AGENT,
    ) -> None:
        super().__init__(name="noaa_nomads", base_url=base_url, timeout=timeout, user_agent=user_agent)

    def build_file_url(self, relative_path: str) -> str:
        return f"{self.base_url}/{relative_path.lstrip('/')}"

    def check_availability(self, relative_path: str) -> bool:
        url = self.build_file_url(relative_path)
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
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()
