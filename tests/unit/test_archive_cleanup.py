"""Unit tests for ArchiveManager, verified cleanup, runs_index.json, lifecycle JSON, and HRRR cycles."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
import yaml

from weather_pipeline.scheduler.runner import SchedulerRunner
from weather_pipeline.storage.archive import ArchiveManager, write_model_runs_index

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_cycle_files(out_root: Path, model: str, layer: str, region: str, cycle: str, hours: list[int]) -> None:
    sdir = out_root / model / layer / region / "single" / cycle
    sdir.mkdir(parents=True, exist_ok=True)
    for h in hours:
        (sdir / f"f{h:03d}.png").write_bytes(b"PNGDATA" * 10)
    (sdir / "manifest.json").write_text(json.dumps({"run_id": cycle, "expected_frames": len(hours), "status": "complete"}))


def test_archive_then_prune_verifies_bytes_and_counts(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    raw_root = tmp_path / "raw"
    models_cfg = {"hrrr": {"cycles": {"00": {}, "06": {}, "12": {}, "18": {}}, "active_layers": ["temperature_2m"], "lifecycle": {"current_days": 1}}}
    settings_cfg = {"lifecycle": {"current_days": 1}, "archive": {"enabled": True, "include": ["png", "manifest"]}}
    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)

    # 5 cycles: keep_n = 1 * 4 = 4, and 20261201_00z is > 1 day old
    for cyc in ("20261201_00z", "20261201_18z", "20261202_00z", "20261202_06z", "20261202_12z"):
        _make_cycle_files(out_root, "hrrr", "temperature_2m", "CONUS_hrrr", cyc, [0, 6])

    rep = ArchiveManager.cleanup_and_archive(out_root, raw_root, arch_root, models_cfg, settings_cfg, now_dt=now)
    assert rep["models"]["hrrr"]["archived"] == ["20261201_00z"]
    assert not (out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261201_00z").exists()
    assert (arch_root / "hrrr" / "2026" / "12" / "01" / "20261201_00z" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261201_00z" / "f000.png").exists()


def test_archive_failure_keeps_cycle_in_current(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    raw_root = tmp_path / "raw"
    models_cfg = {"hrrr": {"cycles": {"00": {}, "06": {}, "12": {}, "18": {}}, "active_layers": ["temperature_2m"], "lifecycle": {"current_days": 1}}}
    settings_cfg = {"lifecycle": {"current_days": 1}, "archive": {"enabled": True}}
    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
    _make_cycle_files(out_root, "hrrr", "temperature_2m", "CONUS_hrrr", "20261127_00z", [0])

    def fail_arch(*_a: Any) -> None:
        raise RuntimeError("disk full")

    rep = ArchiveManager.cleanup_and_archive(out_root, raw_root, arch_root, models_cfg, settings_cfg, now_dt=now, archive_fn=fail_arch)
    assert rep["models"]["hrrr"]["archive_failed"] == ["20261127_00z"]
    assert (out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261127_00z").exists()


def test_orphan_cycle_archived_by_age(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    raw_root = tmp_path / "raw"
    models_cfg = {"hrrr": {"cycles": {"00": {}, "06": {}, "12": {}, "18": {}}, "active_layers": ["temperature_2m"], "lifecycle": {"current_days": 3}}}
    settings_cfg = {"lifecycle": {"current_days": 3}, "archive": {"enabled": True}}
    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
    _make_cycle_files(out_root, "hrrr", "temperature_2m", "CONUS_hrrr", "20261127_05z", [0])

    rep = ArchiveManager.cleanup_and_archive(out_root, raw_root, arch_root, models_cfg, settings_cfg, now_dt=now)
    assert "20261127_05z" in rep["models"]["hrrr"]["archived"]
    assert not (out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261127_05z").exists()


def test_latest_pointer_cycle_never_pruned(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    raw_root = tmp_path / "raw"
    models_cfg = {"hrrr": {"cycles": {"00": {}, "06": {}, "12": {}, "18": {}}, "active_layers": ["temperature_2m"], "lifecycle": {"current_days": 1}}}
    settings_cfg = {"lifecycle": {"current_days": 1}, "archive": {"enabled": True}}
    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
    _make_cycle_files(out_root, "hrrr", "temperature_2m", "CONUS_hrrr", "20261126_00z", [0])
    (out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "latest.json").write_text(json.dumps({"run_id": "20261126_00z"}))

    rep = ArchiveManager.cleanup_and_archive(out_root, raw_root, arch_root, models_cfg, settings_cfg, now_dt=now)
    assert rep["models"]["hrrr"]["archived"] == []
    assert (out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261126_00z").exists()


def test_dry_run_changes_nothing(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    raw_root = tmp_path / "raw"
    models_cfg = {"hrrr": {"cycles": {"00": {}, "06": {}, "12": {}, "18": {}}, "active_layers": ["temperature_2m"], "lifecycle": {"current_days": 1}}}
    settings_cfg = {"lifecycle": {"current_days": 1}, "archive": {"enabled": True}}
    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
    _make_cycle_files(out_root, "hrrr", "temperature_2m", "CONUS_hrrr", "20261126_00z", [0])

    rep = ArchiveManager.cleanup_and_archive(out_root, raw_root, arch_root, models_cfg, settings_cfg, dry_run=True, now_dt=now)
    assert len(rep["models"]["hrrr"]["plan"]) == 1
    assert (out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261126_00z").exists()
    assert not arch_root.exists()


def test_runs_index_content_newest_first(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    _make_cycle_files(out_root, "gfs", "temperature_2m", "CONUS_mercator", "20261201_18z", [0, 3])
    _make_cycle_files(out_root, "gfs", "temperature_2m", "CONUS_mercator", "20261202_00z", [0, 3, 6])
    (out_root / "gfs" / "temperature_2m" / "CONUS_mercator" / "single" / "latest.json").write_text(json.dumps({"run_id": "20261202_00z"}))

    idx_path = write_model_runs_index(out_root, "gfs", {"active_layers": ["temperature_2m"]})
    data = json.loads(idx_path.read_text())
    assert data["model"] == "gfs"
    assert data["latest_complete"] == "20261202_00z"
    assert [r["cycle"] for r in data["runs"]] == ["20261202_00z", "20261201_18z"]
    assert data["runs"][0]["frames_done"] == 3
    assert data["runs"][0]["status"] == "complete"


def test_raw_retention_deletes_old_gribs_keeps_hafs_samples(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    arch_root = tmp_path / "archive"
    raw_root = tmp_path / "raw"
    (raw_root / "gfs").mkdir(parents=True)
    (raw_root / "hafs_samples").mkdir(parents=True)
    old_f = raw_root / "gfs" / "old.grib2"
    new_f = raw_root / "gfs" / "new.grib2"
    samp_f = raw_root / "hafs_samples" / "sample.grib2"
    for f in (old_f, new_f, samp_f):
        f.write_bytes(b"GRIB")

    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
    old_ts = (now - timedelta(hours=60)).timestamp()
    new_ts = (now - timedelta(hours=10)).timestamp()
    os.utime(old_f, (old_ts, old_ts))
    os.utime(samp_f, (old_ts, old_ts))
    os.utime(new_f, (new_ts, new_ts))

    rep = ArchiveManager.cleanup_and_archive(out_root, raw_root, arch_root, {}, {}, retention_cfg={"raw_grib_keep_hours": 48}, now_dt=now)
    assert str(old_f) in rep["raw_deleted"]
    assert not old_f.exists()
    assert new_f.exists()
    assert samp_f.exists()


def test_backfill_cycles_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    for fname in ("settings.yaml", "models.yaml"):
        shutil.copy2(REPO_ROOT / "config" / fname, proj / "config" / fname)
    scfg = yaml.safe_load((proj / "config" / "settings.yaml").read_text())
    scfg["storage"]["local_base_path"] = str(tmp_path / "output")
    scfg["archive"]["local_base_path"] = str(tmp_path / "archive")
    scfg["scheduler"]["state_dir"] = str(tmp_path / "state")
    scfg["scheduler"]["heartbeat_file"] = str(tmp_path / "state" / "heartbeat.json")
    (proj / "config" / "settings.yaml").write_text(yaml.safe_dump(scfg, sort_keys=False))

    monkeypatch.setenv("BACKFILL_CYCLES", "1")
    seen_cycles = set()

    def fake_rl(**kw: Any) -> dict:
        seen_cycles.add(kw["cycle_override"])
        return {"status": "ok"}

    now = datetime(2026, 12, 2, 18, 0, tzinfo=timezone.utc)
    runner = SchedulerRunner(project_root=proj, now_fn=lambda: now, run_latest_fn=fake_rl, idx_checker=lambda m, c, h: True)
    runner.run_once(models=["hrrr"], profile="smoke", mode="full")
    assert len(seen_cycles) == 1


def test_s3_lifecycle_json_valid() -> None:
    p = REPO_ROOT / "deploy" / "s3_lifecycle.json"
    cfg = json.loads(p.read_text())
    rules = {r["ID"]: r for r in cfg["Rules"]}
    assert rules["archive-tiering-no-expiry"]["Transitions"] == [
        {"Days": 30, "StorageClass": "STANDARD_IA"},
        {"Days": 90, "StorageClass": "GLACIER_IR"},
    ]
    assert "Expiration" not in rules["archive-tiering-no-expiry"]
    assert rules["raw-grib-expire-2d"]["Expiration"] == {"Days": 2}
    assert rules["abort-incomplete-multipart-1d"]["AbortIncompleteMultipartUpload"] == {"DaysAfterInitiation": 1}


def test_hrrr_cycles_only_00_06_12_18() -> None:
    m = yaml.safe_load((REPO_ROOT / "config" / "models.yaml").read_text())["models"]["hrrr"]
    assert sorted(m["cycles"].keys()) == [f"{h:02d}" for h in range(24)]
    hbc = m["hours_by_cycle"]
    for major in ("00", "06", "12", "18"):
        assert hbc[major]["end"] == 48
    assert hbc["default_hourly"]["end"] == 18
