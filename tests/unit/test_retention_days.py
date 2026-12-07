"""Unit tests for day-based retention, verified archive before delete, and latest protection."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from weather_pipeline.storage.local_storage import LocalStorageBackend
from weather_pipeline.storage.retention import RetentionManager


def test_hrrr_hourly_3_day_retention_and_gif_mp4_follow(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    base = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    ret_cfg = {"default_days": 3, "models": {"hrrr": {"days": 3}}, "incomplete_run_keep_hours": 24}

    # Create 80 hourly HRRR cycles for single, gif, and loop
    for i in range(80):
        dt = base - timedelta(hours=i)
        rid = dt.strftime("%Y%m%d_%Hz")
        for otype, fname in (("single", "f000.png"), ("gif", "loop.gif"), ("loop", "loop.mp4")):
            d = out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / otype / rid
            d.mkdir(parents=True, exist_ok=True)
            (d / fname).write_bytes(b"DATA" * 8)

    res = RetentionManager.cleanup_outputs(
        out_root, retention_cfg=ret_cfg, dry_run=False, archive_root=arch_root, now_dt=base
    )
    assert res["archive_failed"] == []
    # 73 cycles within [0..72h] kept across all 3 output types; 7 older cycles archived & deleted per type (21 total)
    assert len(res["kept_runs"]["hrrr"]["single"]) == 73
    assert len(res["kept_runs"]["hrrr"]["gif"]) == 73
    assert len(res["kept_runs"]["hrrr"]["loop"]) == 73
    assert len(res["deleted_dirs"]) == 21
    assert len(res["archived_dirs"]) == 21


def test_missing_or_corrupted_archive_blocks_deletion(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    base = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    ret_cfg = {"default_days": 3, "models": {"gfs": {"days": 3}}}

    old_dir = out_root / "gfs" / "temperature_2m" / "CONUS_mercator" / "single" / "20261125_00z"
    old_dir.mkdir(parents=True)
    (old_dir / "f000.png").write_bytes(b"PNG" * 10)

    # Simulate copy_fn that writes an empty/missing archive (no files copied)
    def broken_copy(_src: Path, dst: Path) -> None:
        dst.mkdir(parents=True, exist_ok=True)

    res = RetentionManager.cleanup_outputs(
        out_root, retention_cfg=ret_cfg, dry_run=False, archive_root=arch_root, now_dt=base, copy_fn=broken_copy
    )
    assert str(old_dir) in res["archive_failed"]
    assert res["deleted_dirs"] == []
    assert old_dir.exists() and (old_dir / "f000.png").exists()


def test_latest_pointer_cycle_is_never_deleted(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    base = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    ret_cfg = {"default_days": 3, "models": {"gfs": {"days": 3}}}

    old_dir = out_root / "gfs" / "temperature_2m" / "CONUS_mercator" / "single" / "20261120_00z"
    old_dir.mkdir(parents=True)
    (old_dir / "f000.png").write_bytes(b"PNG" * 10)
    LocalStorageBackend.write_latest_pointer(
        old_dir.parent / "latest.json",
        model="gfs", layer="temperature_2m", region="CONUS_mercator", output_type="single",
        run_id="20261120_00z", available_frames=["f000.png"],
    )

    res = RetentionManager.cleanup_outputs(
        out_root, retention_cfg=ret_cfg, dry_run=False, archive_root=arch_root, now_dt=base
    )
    assert res["deleted_dirs"] == []
    assert old_dir.exists()
