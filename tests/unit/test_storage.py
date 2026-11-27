"""Unit tests for LocalStorageBackend and atomic latest directory synchronization."""

import pytest
from pathlib import Path
from weather_pipeline.storage.local_storage import LocalStorageBackend


def test_atomic_sync_latest_directory(tmp_path: Path):
    source_dir = tmp_path / "run_20261124_06z"
    source_dir.mkdir()
    (source_dir / "f000.png").write_text("frame 0 content")
    (source_dir / "f003.png").write_text("frame 3 content")
    (source_dir / "manifest.json").write_text('{"run": "06z"}')

    latest_dir = tmp_path / "latest"
    latest_dir.mkdir()
    # Stale file from an older run that is NOT in the new run
    (latest_dir / "old_stale_f999.png").write_text("stale old frame")
    (latest_dir / "f000.png").write_text("old content")

    # Perform atomic sync
    LocalStorageBackend.sync_latest_directory(source_dir, latest_dir)

    # 1. Latest directory exists and contains exactly the new run files
    latest_files = sorted([p.name for p in latest_dir.iterdir()])
    assert latest_files == ["f000.png", "f003.png", "manifest.json"]

    # 2. Stale frame was purged
    assert not (latest_dir / "old_stale_f999.png").exists()

    # 3. File content is updated
    assert (latest_dir / "f000.png").read_text() == "frame 0 content"
    assert (latest_dir / "f003.png").read_text() == "frame 3 content"


def test_atomic_sync_nonexistent_source_raises(tmp_path: Path):
    nonexistent = tmp_path / "does_not_exist"
    latest_dir = tmp_path / "latest"

    with pytest.raises(FileNotFoundError):
        LocalStorageBackend.sync_latest_directory(nonexistent, latest_dir)


def test_write_latest_pointer(tmp_path: Path):
    import json
    ptr = tmp_path / "latest.json"
    LocalStorageBackend.write_latest_pointer(
        pointer_path=ptr,
        model="gfs",
        layer="temperature_2m",
        region="CONUS",
        output_type="single",
        run_id="20261125_00z",
        available_frames=["f000.png", "f003.png"],
        status="complete",
    )
    assert ptr.exists()
    data = json.loads(ptr.read_text())
    assert data["run_id"] == "20261125_00z"
    assert data["frame_count"] == 2
    assert data["status"] == "complete"


def test_retention_cleanup_outputs_and_raw(tmp_path: Path):
    import json, os, time
    from weather_pipeline.storage.retention import RetentionManager

    out_root = tmp_path / "output"
    ret_cfg = {
        "raw_grib_keep_hours": 6,
        "incomplete_run_keep_hours": 24,
        "models": {"gfs": {"single": 3, "gif": 2, "loop": 3}},
    }
    runs = ["20261121_00z", "20261122_00z", "20261123_00z", "20261124_00z", "20261125_00z"]
    for r in runs:
        d = out_root / "gfs" / "temperature_2m" / "CONUS" / "single" / r
        d.mkdir(parents=True)
        (d / "f000.png").write_text("x")

    # Protect 20261121_00z via latest.json even though it is oldest
    LocalStorageBackend.write_latest_pointer(
        out_root / "gfs" / "temperature_2m" / "CONUS" / "single" / "latest.json",
        model="gfs", layer="temperature_2m", region="CONUS", output_type="single",
        run_id="20261121_00z", available_frames=["f000.png"],
    )

    dry = RetentionManager.cleanup_outputs(out_root, retention_cfg=ret_cfg, dry_run=True)
    assert len(dry["deleted_dirs"]) == 1  # 20261122_00z only; 20261121_00z is protected!
    assert (out_root / "gfs/temperature_2m/CONUS/single/20261122_00z").exists()

    live = RetentionManager.cleanup_outputs(out_root, retention_cfg=ret_cfg, dry_run=False)
    assert len(live["deleted_dirs"]) == 1
    assert not (out_root / "gfs/temperature_2m/CONUS/single/20261122_00z").exists()
    assert (out_root / "gfs/temperature_2m/CONUS/single/20261121_00z").exists()  # protected!
    runs_json = out_root / "gfs/temperature_2m/CONUS/single/runs.json"
    assert runs_json.exists()
    rdata = json.loads(runs_json.read_text())
    assert rdata["run_count"] == 4

    raw_root = tmp_path / "raw" / "gfs" / "20261120" / "00z"
    raw_root.mkdir(parents=True)
    old_grib = raw_root / "old.grib2"
    old_grib.write_text("grib")
    old_time = time.time() - (8 * 3600)
    os.utime(old_grib, (old_time, old_time))

    raw_res = RetentionManager.cleanup_raw_cache(tmp_path / "raw", keep_hours=6, dry_run=False)
    assert raw_res["deleted_count"] == 1
    assert not old_grib.exists()
