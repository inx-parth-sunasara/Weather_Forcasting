"""Validation utilities for downloaded GRIB messages."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from ..core.constants import GRIB_MAGIC_BYTES
from ..core.exceptions import GribProcessingError

GRIB_END_BYTES = b"7777"


class GribValidator:
    """Validates the integrity, format, and boundaries of downloaded GRIB slices."""

    @staticmethod
    def validate_bytes(
        payload: bytes,
        expected_length: Optional[int] = None,
        check_end_marker: bool = True,
    ) -> bool:
        if len(payload) < 16:
            raise GribProcessingError(f"Downloaded payload too short: {len(payload)} bytes")

        if not payload.startswith(GRIB_MAGIC_BYTES):
            raise GribProcessingError(
                f"Downloaded payload does not begin with 'GRIB' magic bytes (got: {payload[:8]!r})"
            )

        if check_end_marker and not payload.rstrip().endswith(GRIB_END_BYTES):
            raise GribProcessingError(
                f"Downloaded payload does not end with '7777' GRIB end marker (last 8 bytes: {payload[-8:]!r})"
            )

        if expected_length is not None and len(payload) != expected_length:
            raise GribProcessingError(
                f"Payload size mismatch: expected {expected_length} bytes, got {len(payload)} bytes"
            )

        return True

    @staticmethod
    def validate_file(path: Path, check_end_marker: bool = True) -> bool:
        if not path.exists():
            return False
        size = path.stat().st_size
        if size < 16:
            return False
        with open(path, "rb") as f:
            header = f.read(4)
            if header != GRIB_MAGIC_BYTES:
                return False
            if check_end_marker:
                f.seek(-4, 2)
                tail = f.read(4)
                if tail != GRIB_END_BYTES:
                    return False
        return True
