"""Unit tests for GRIB index parser using real NOAA GFS and HRRR .idx fixtures."""

from pathlib import Path
import pytest
from weather_pipeline.ingestion.index_parser import GribIndexParser
from weather_pipeline.core.exceptions import IndexParseError

FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture
def gfs_idx_text() -> str:
    path = FIXTURES_DIR / "gfs_sample.idx"
    return path.read_text(encoding="utf-8")


@pytest.fixture
def hrrr_idx_text() -> str:
    path = FIXTURES_DIR / "hrrr_sample.idx"
    return path.read_text(encoding="utf-8")


def test_parse_real_gfs_index(gfs_idx_text):
    records = GribIndexParser.parse(gfs_idx_text)
    assert len(records) == 743
    assert records[0].var == "PRMSL"
    assert records[0].level == "mean sea level"


def test_find_gfs_tmp_2m(gfs_idx_text):
    records = GribIndexParser.parse(gfs_idx_text)
    start, end = GribIndexParser.find_byte_range(records, var="TMP", level="2 m above ground")
    assert start == 419295407
    assert end is not None
    assert end > start


def test_find_gfs_apcp_with_exact_accumulation(gfs_idx_text):
    records = GribIndexParser.parse(gfs_idx_text)
    # 6-12 hour acc
    start_6h, end_6h = GribIndexParser.find_byte_range(
        records, var="APCP", level="surface", ftime="6-12 hour acc fcst"
    )
    assert start_6h == 431112663

    # 0-12 hour acc
    start_tot, end_tot = GribIndexParser.find_byte_range(
        records, var="APCP", level="surface", ftime="0-12 hour acc fcst"
    )
    assert start_tot == 431476185
    assert start_6h != start_tot


def test_find_last_message_open_ended(gfs_idx_text):
    records = GribIndexParser.parse(gfs_idx_text)
    # Line 743 is VWSH
    start, end = GribIndexParser.find_byte_range(
        records, var="VWSH", level="PV=-2e-06 (Km^2/kg/s) surface"
    )
    assert start == 544580670
    assert end is None  # Open-ended range for the last message in file


def test_find_multiple_ranges_wind(gfs_idx_text):
    records = GribIndexParser.parse(gfs_idx_text)
    queries = [
        {"tag": "u_wind", "var": "UGRD", "level": "10 m above ground"},
        {"tag": "v_wind", "var": "VGRD", "level": "10 m above ground"},
    ]
    spans = GribIndexParser.find_multiple_ranges(records, queries)
    assert "u_wind" in spans and "v_wind" in spans
    assert spans["u_wind"][0] == 425737837
    assert spans["v_wind"][0] == 426698827


def test_find_real_hrrr_fields(hrrr_idx_text):
    records = GribIndexParser.parse(hrrr_idx_text)
    assert len(records) == 170

    # HRRR uses MSLMA for mean sea level pressure
    msl_start, msl_end = GribIndexParser.find_byte_range(
        records, var="MSLMA", level="mean sea level"
    )
    assert msl_start == 26559350

    # HRRR APCP
    apcp_start, apcp_end = GribIndexParser.find_byte_range(
        records, var="APCP", level="surface", ftime="0-1 hour acc fcst"
    )
    assert apcp_start == 59835804

    # Last line in HRRR is line 170 (SBT114)
    last_start, last_end = GribIndexParser.find_byte_range(
        records, var="SBT114", level="top of atmosphere"
    )
    assert last_start == 143784154
    assert last_end is None


def test_missing_field_raises_index_parse_error(gfs_idx_text):
    records = GribIndexParser.parse(gfs_idx_text)
    with pytest.raises(IndexParseError):
        GribIndexParser.find_byte_range(records, var="NON_EXISTENT_VAR", level="surface")


def test_exact_level_equality_not_substring():
    idx = "\n".join([
        "1:0:d=2026112400:TMP:12 m above ground:anl:",
        "2:100:d=2026112400:TMP:2 m above ground:anl:",
        "3:200:d=2026112400:PRMSL:mean sea level:anl:",
    ])
    records = GribIndexParser.parse(idx)
    start, end = GribIndexParser.find_byte_range(records, var="TMP", level="2 m above ground")
    assert start == 100
    assert end == 199


def test_skip_records_sharing_offset():
    idx = "\n".join([
        "1:1000:d=2026112400:UGRD:10 m above ground:anl:",
        "2:1000:d=2026112400:VGRD:10 m above ground:anl:",
        "3:2500:d=2026112400:TMP:2 m above ground:anl:",
    ])
    records = GribIndexParser.parse(idx)
    u_start, u_end = GribIndexParser.find_byte_range(records, var="UGRD", level="10 m above ground")
    v_start, v_end = GribIndexParser.find_byte_range(records, var="VGRD", level="10 m above ground")
    assert u_start == 1000 and u_end == 2499
    assert v_start == 1000 and v_end == 2499


def test_merge_byte_ranges():
    spans = {
        "a": (100, 199),
        "b": (200, 299),        # adjacent
        "c": (5000, 5999),      # within 64KB gap
        "d": (500000, 500999),  # separate
    }
    merged = GribIndexParser.merge_byte_ranges(spans, max_gap_bytes=65536)
    assert len(merged) == 2
    assert merged[0].start == 100 and merged[0].end == 5999
    assert len(merged[0].items) == 3
    assert merged[1].start == 500000 and merged[1].end == 500999
