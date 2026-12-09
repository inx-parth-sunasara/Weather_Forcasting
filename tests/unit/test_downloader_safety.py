"""Tests for downloader retry, backoff, Retry-After, rate-limit, and resume without re-downloading."""

from __future__ import annotations

import email.message
import ssl
import urllib.error
from pathlib import Path
from typing import Optional, Tuple

from weather_pipeline.ingestion.download_manager import DownloadManager
from weather_pipeline.sources.base import BaseDataSource
from weather_pipeline.sources.fallback import SourceManager


def _make_fake_grib(size: int = 128) -> bytes:
    body = b"X" * max(0, size - 8)
    return b"GRIB" + body + b"7777"


class _FakeFailingSource(BaseDataSource):
    def __init__(self, fail_first_n_data: int = 2) -> None:
        super().__init__(name="noaa_nomads", base_url="https://example.invalid")
        self.fail_first_n_data = fail_first_n_data
        self.idx_calls = 0
        self.data_calls = 0
        self.payload = _make_fake_grib(200)

    def build_file_url(self, relative_path: str) -> str:
        return f"{self.base_url}/{relative_path}"

    def check_availability(self, relative_path: str) -> bool:
        return True

    def fetch_bytes(self, relative_path: str, byte_range: Optional[Tuple[int, Optional[int]]] = None) -> bytes:
        if relative_path.endswith(".idx"):
            self.idx_calls += 1
            return (
                "1:0:d=2026120900:TMP:2 m above ground:0 hour fcst:\n"
                "2:200:d=2026120900:DPT:2 m above ground:0 hour fcst:\n"
            ).encode("utf-8")
        self.data_calls += 1
        if self.data_calls == 1:
            hdrs = email.message.Message()
            hdrs["Retry-After"] = "2.5"
            raise urllib.error.HTTPError(relative_path, 302, "Moved Temporarily", hdrs, None)
        if self.data_calls == 2:
            raise ssl.SSLError("TLSV1_ALERT_INTERNAL_ERROR")
        return self.payload


def test_downloader_retries_302_tls_with_retry_after_and_resumes_without_redownload(tmp_path: Path, monkeypatch) -> None:
    sleeps = []
    monkeypatch.setattr("weather_pipeline.sources.fallback.time.sleep", lambda s: sleeps.append(s))

    src = _FakeFailingSource(fail_first_n_data=2)
    sm = SourceManager(primary=src, fallback=None, max_retries=3, backoff_factor=0.005, min_interval_sec=0.0)
    dm = DownloadManager(source_manager=sm, raw_cache_dir=tmp_path)

    # Pre-populate TMP as already finished & valid GRIB2 -> must NOT be re-downloaded
    cache_dir = dm._get_hour_cache_dir("rrfs", "20261209", "00")
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp_fn = dm.build_cache_filename("rrfs", "20261209", "00", 0, "TMP", "2 m above ground", tag="TMP")
    (cache_dir / tmp_fn).write_bytes(_make_fake_grib(200))

    queries = [
        {"var": "TMP", "level": "2 m above ground", "tag": "TMP"},
        {"var": "DPT", "level": "2 m above ground", "tag": "DPT"},
    ]
    res = dm.download_hour_fields(
        model="rrfs",
        date="20261209",
        cycle="00",
        forecast_hour=0,
        relative_grib_path="rrfs.20261209/00/test.grib2",
        relative_idx_path="rrfs.20261209/00/test.grib2.idx",
        queries=queries,
    )
    assert ("TMP", "2 m above ground") in res
    assert ("DPT", "2 m above ground") in res
    assert src.idx_calls == 1
    assert src.data_calls == 3  # 2 failures (302 + TLS) then 1 success for DPT only; TMP skipped
    assert any(abs(s - 2.5) < 1e-6 for s in sleeps)  # Retry-After honored
