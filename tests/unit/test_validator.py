"""Unit tests for GRIB message validator."""

import pytest
from weather_pipeline.ingestion.validator import GribValidator
from weather_pipeline.core.exceptions import GribProcessingError


def test_validate_valid_grib_bytes():
    # Valid GRIB message starts with 'GRIB' and ends with '7777'
    payload = b"GRIB" + b"\x00" * 20 + b"7777"
    assert GribValidator.validate_bytes(payload, expected_length=len(payload)) is True


def test_validate_too_short():
    payload = b"GRIB7777"
    with pytest.raises(GribProcessingError, match="too short"):
        GribValidator.validate_bytes(payload)


def test_validate_missing_header():
    payload = b"HTML" + b"\x00" * 20 + b"7777"
    with pytest.raises(GribProcessingError, match="does not begin with 'GRIB'"):
        GribValidator.validate_bytes(payload)


def test_validate_missing_end_marker():
    payload = b"GRIB" + b"\x00" * 20 + b"8888"
    with pytest.raises(GribProcessingError, match="does not end with '7777'"):
        GribValidator.validate_bytes(payload)


def test_validate_length_mismatch():
    payload = b"GRIB" + b"\x00" * 20 + b"7777"
    with pytest.raises(GribProcessingError, match="Payload size mismatch"):
        GribValidator.validate_bytes(payload, expected_length=len(payload) + 10)
