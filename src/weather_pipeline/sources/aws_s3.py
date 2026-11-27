"""AWS S3 Open Data source implementation."""

from __future__ import annotations

import urllib.request
import urllib.error
from typing import Optional, Tuple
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
    ) -> None:
        url = base_url or f"https://{bucket_name}.s3.amazonaws.com"
        super().__init__(name=f"aws_s3:{bucket_name}", base_url=url, timeout=timeout, user_agent=user_agent)
        self.bucket_name = bucket_name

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
