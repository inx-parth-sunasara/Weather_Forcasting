"""Unit tests for run_latest orchestration: skip, failed build pointer safety, incomplete cycle."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from weather_pipeline.pipeline.latest_runner import (
    is_cycle_already_passed,
    resolve_latest_complete_cycle,
    update_pointers_if_valid,
)


def test_skip_when_cycle_already_passed(tmp_path):
    """Verify is_cycle_already_passed returns True only when all frames and segment QC exist."""
    run_id = "20261127_00z"
    sdir = tmp_path / "gfs" / "wind_10m_mslp" / "CONUS_mercator" / "single" / run_id
    gdir = tmp_path / "gfs" / "wind_10m_mslp" / "CONUS_mercator" / "gif" / run_id
    sdir.mkdir(parents=True)
    gdir.mkdir(parents=True)

    # Create dummy PNGs and GIF
    for h in [0, 3]:
        (sdir / f"f{h:03d}.png").write_bytes(b"PNG")
    gif_p = gdir / "wind_10m_mslp_f000-f003.gif"
    gif_p.write_bytes(b"GIF89a")

    manifest = {
        "summary": {
            "status": "complete",
            "frames_succeeded": 2,
            "frames_failed": 0,
            "qc_passed": True,
            "segments": [{"segment": "f000-f003", "file": gif_p.name, "frames": 2, "qc_passed": True}],
        }
    }
    (sdir / "manifest.json").write_text(json.dumps(manifest))
    assert is_cycle_already_passed(tmp_path, "gfs", "wind_10m_mslp", "CONUS_mercator", run_id, 2) is True

    # Missing frame -> False
    assert is_cycle_already_passed(tmp_path, "gfs", "wind_10m_mslp", "CONUS_mercator", run_id, 3) is False


def test_failed_build_keeps_old_pointer_and_never_regresses(tmp_path):
    """Failed QC must keep old latest.json pointer; older cycle must never overwrite newer latest.json."""
    old_id = "20261127_00z"
    new_id = "20261127_06z"
    older_id = "20261126_18z"
    ptr = tmp_path / "gfs" / "pwat" / "CONUS_mercator" / "single" / "latest.json"

    # Write initial valid pointer for 00z
    m_old = {"summary": {"qc_passed": True, "frames_succeeded": 1, "frames_failed": 0}}
    assert update_pointers_if_valid(tmp_path, "gfs", "pwat", "CONUS_mercator", old_id, ["f000.png"], [], m_old, True) is True
    assert json.loads(ptr.read_text())["run_id"] == old_id

    # Attempt failed build on 06z -> old pointer MUST stay intact
    m_fail = {"summary": {"qc_passed": False, "frames_succeeded": 1, "frames_failed": 1}}
    assert update_pointers_if_valid(tmp_path, "gfs", "pwat", "CONUS_mercator", new_id, ["f000.png"], [], m_fail, False) is False
    assert json.loads(ptr.read_text())["run_id"] == old_id

    # Attempt valid build on older cycle 18z -> must NOT regress pointer from 00z to 18z
    assert update_pointers_if_valid(tmp_path, "gfs", "pwat", "CONUS_mercator", older_id, ["f000.png"], [], m_old, True) is False
    assert json.loads(ptr.read_text())["run_id"] == old_id


def test_incomplete_cycle_rejected_and_falls_back_to_earlier_complete():
    """If latest candidate cycle is missing a boundary hour, resolver skips it and picks earlier complete cycle."""
    mock_src = MagicMock()

    def fake_avail(rel_idx: str):
        # 20261127 06z missing f048, while 20261127 00z has f000 and f048
        if "20261127/06" in rel_idx:
            return (not rel_idx.endswith("f048.idx"), "aws_s3")
        if "20261127/00" in rel_idx:
            return (True, "aws_s3")
        return (False, None)

    fake_idx = "1:0:d=2026112700:TMP:2 m above ground:0 hour fcst:\n2:100:d=2026112700:TMP:2 m above ground:48 hour fcst:"
    mock_src.check_availability.side_effect = fake_avail
    mock_src.fetch_with_fallback.return_value = (fake_idx.encode("utf-8"), "aws_s3")

    mcfg = {
        "latency_minutes": 0,
        "file_patterns": {"index": "gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{hour:03d}.idx"},
    }
    players = {
        "temperature_2m": {
            "kind": "temp_f", "var": "TMP", "level": "2 m above ground",
            "hours": {"gfs": {"values": [0, 48]}},
        }
    }
    d_str, cyc_str = resolve_latest_complete_cycle(
        model="gfs",
        model_cfg=mcfg,
        source_mgr=mock_src,
        hours_by_layer={"temperature_2m": [0, 48]},
        pipeline_layers=players,
        now_utc=datetime(2026, 11, 27, 8, 0, tzinfo=timezone.utc),
        lookback_days=1,
    )
    assert (d_str, cyc_str) == ("20261127", "00")


def test_overlap_lock_prevents_concurrent_runs(tmp_path):
    """Holding .run_latest.lock in a child process must prevent a second run_latest from starting."""
    import subprocess, sys, time
    from weather_pipeline.pipeline.latest_runner import run_latest

    lock_dir = tmp_path / "data" / "cache"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / ".run_latest.lock"

    proc = subprocess.Popen(
        [sys.executable, "-c",
         f"import fcntl, time; f=open({str(lock_path)!r}, 'w'); fcntl.flock(f.fileno(), fcntl.LOCK_EX|fcntl.LOCK_NB); print('LOCKED', flush=True); time.sleep(3)"],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "LOCKED"
    try:
        with pytest.raises(RuntimeError):
            run_latest(tmp_path, models=["gfs"], dry_run=True)
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_layer_and_model_failure_isolation(tmp_path):
    """One failing model or layer must not stop remaining models or layers."""
    import yaml
    from unittest.mock import patch
    from weather_pipeline.pipeline.latest_runner import run_latest

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    src_cfg = Path(__file__).resolve().parents[2] / "config"
    for fn in ("settings.yaml", "regions.yaml", "colortables.yaml", "branding.yaml"):
        (cfg_dir / fn).write_text((src_cfg / fn).read_text())

    # Configure models.yaml with gfs (mocked to fail) and hrrr (1 skipped + 1 failing + 1 succeeding layer)
    mcfg = yaml.safe_load((src_cfg / "models.yaml").read_text())
    mcfg["models"]["gfs"]["active_layers"] = ["temperature_2m"]
    mcfg["models"]["hrrr"]["active_layers"] = ["temperature_2m", "wind_10m_mslp", "dewpoint_2m"]
    (cfg_dir / "models.yaml").write_text(yaml.safe_dump(mcfg))
    (cfg_dir / "layers.yaml").write_text((src_cfg / "layers.yaml").read_text())

    t_sdir = tmp_path / "data" / "output" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261127_08z"
    t_gdir = tmp_path / "data" / "output" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "gif" / "20261127_08z"
    t_sdir.mkdir(parents=True)
    t_gdir.mkdir(parents=True)
    for h in range(19):
        (t_sdir / f"f{h:03d}.png").write_bytes(b"PNG")
    (t_gdir / "temperature_2m_f000-f018.gif").write_bytes(b"GIF89a")
    (t_sdir / "manifest.json").write_text(json.dumps({
        "summary": {
            "status": "complete", "frames_succeeded": 19, "frames_failed": 0, "qc_passed": True,
            "segments": [{"segment": "f000-f018", "selected_file": "temperature_2m_f000-f018.gif", "frames": 19, "qc_passed": True}],
        }
    }))

    def _fake_resolve(model, *a, **kw):
        if model == "gfs":
            raise RuntimeError("Simulated GFS source failure")
        return ("20261127", "08")

    def _fake_dl(self, model, date, cycle, forecast_hour, relative_grib_path, relative_idx_path, queries):
        out = {}
        d = self._get_hour_cache_dir(model, date, cycle)
        d.mkdir(parents=True, exist_ok=True)
        for q in queries:
            p = d / self.build_cache_filename(model, date, cycle, forecast_hour, q["var"], q["level"], tag=q.get("tag"))
            p.write_bytes(b"GRIB_STUB")
            out[(q["var"], q["level"])] = p
        return out

    def _fake_val_qc(model, lid, lcfg, hrs, downloaded, lat_b, lon_b):
        if lid == "wind_10m_mslp":
            raise RuntimeError("Simulated layer render/QC fail")
        return {"status": "PASS", "max_diff": 0.0, "points": 8}

    import numpy as np
    def _fake_read_msg(path, *a, **kw):
        arr = np.full((2, 2), 280.0, dtype=np.float32)
        lats = np.array([[30.0, 30.0], [31.0, 31.0]], dtype=np.float32)
        lons = np.array([[-100.0, -99.0], [-100.0, -99.0]], dtype=np.float32)
        return arr, lats, lons, {"valid_time": "2026-11-27 08z", "grid_proj": None}

    def _fake_render(*a, dest_path, **kw):
        Path(dest_path).write_bytes(b"PNG_STUB")

    def _fake_gif(frames, dest_path, *a, **kw):
        Path(dest_path).write_bytes(b"GIF89a_STUB")

    with patch("weather_pipeline.pipeline.latest_runner.resolve_latest_complete_cycle", side_effect=_fake_resolve), \
         patch("weather_pipeline.pipeline.latest_runner.DownloadManager.download_hour_fields", autospec=True, side_effect=_fake_dl), \
         patch("weather_pipeline.pipeline.latest_runner.run_independent_value_qc", side_effect=_fake_val_qc), \
         patch("weather_pipeline.pipeline.latest_runner.GribReader.read_message", side_effect=_fake_read_msg), \
         patch("weather_pipeline.pipeline.latest_runner.FastTemperatureRenderer.render_frame", side_effect=_fake_render), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.create_gif", side_effect=_fake_gif), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.validate_gif", return_value={"mean_diff": 0.5}):
        rep = run_latest(tmp_path, models=["gfs", "hrrr"], dry_run=False, in_process=True)

    res = {(r["model"], r["layer"]): r["status"] for r in rep["results"]}
    assert res[("gfs", "*")] == "FAILED"
    assert res[("hrrr", "temperature_2m")].startswith("SKIPPED")
    assert res[("hrrr", "wind_10m_mslp")] == "FAILED"
    assert res[("hrrr", "dewpoint_2m")] == "UPDATED"


def test_hafs_samples_protected_and_worker_env_isolation(tmp_path):
    """Verify data/raw/hafs_samples is never deleted by raw retention cleanup and worker init sets single-thread BLAS."""
    import os
    from weather_pipeline.storage.retention import RetentionManager
    from weather_pipeline.pipeline.latest_runner import _worker_init

    raw_dir = tmp_path / "raw"
    hafs_dir = raw_dir / "hafs_samples"
    gfs_dir = raw_dir / "gfs" / "20261127" / "00z"
    hafs_dir.mkdir(parents=True)
    gfs_dir.mkdir(parents=True)
    protected_file = hafs_dir / "97s.2026112706.hfsa.parent.atm.f000.grb2"
    expired_file = gfs_dir / "gfs_20261127_00z_f000_TMP_2_m.grib2"
    protected_file.write_bytes(b"GRIB_HAFS")
    expired_file.write_bytes(b"GRIB_OLD")
    old_ts = 1_000_000.0
    os.utime(protected_file, (old_ts, old_ts))
    os.utime(expired_file, (old_ts, old_ts))

    res = RetentionManager.cleanup_raw_cache(raw_dir, output_root=None, keep_hours=6.0, dry_run=False)
    assert protected_file.exists(), "hafs_samples must NEVER be deleted by retention cleanup"
    assert not expired_file.exists()
    assert res["deleted_count"] == 1

    _worker_init(omp_threads=1, project_root_str=str(tmp_path))
    assert os.environ["OMP_NUM_THREADS"] == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1"
    assert os.environ["MKL_NUM_THREADS"] == "1"


def test_nomads_fallback_cycle_and_download(tmp_path):
    """Verify NOMADS fallback works in both cycle resolution and byte-range download when AWS S3 fails."""
    from weather_pipeline.sources.fallback import SourceManager
    from weather_pipeline.ingestion.download_manager import DownloadManager
    from unittest.mock import patch

    aws_mock = MagicMock()
    aws_mock.name = "aws_s3:noaa-gfs-bdp-pds"
    aws_mock.check_availability.return_value = False
    aws_mock.fetch_bytes.side_effect = RuntimeError("S3 503")

    fake_idx = b"1:0:d=2026112700:TMP:2 m above ground:0 hour fcst:\n2:50:d=2026112700:DPT:2 m above ground:0 hour fcst:\n"
    nomads_mock = MagicMock()
    nomads_mock.name = "noaa_nomads"
    nomads_mock.check_availability.side_effect = lambda rel: "20261127/00" in rel
    nomads_mock.fetch_bytes.side_effect = lambda rel, rng=None: fake_idx if rel.endswith(".idx") else b"GRIB" + b"\x00" * 42 + b"7777"

    sm = SourceManager(primary=aws_mock, fallback=nomads_mock, max_retries=1, backoff_factor=0.0)
    mcfg = {"latency_minutes": 0, "file_patterns": {"index": "gfs.{date}/{cycle}/atmos/gfs.t{cycle}z.pgrb2.0p25.f{hour:03d}.idx"}}
    players = {"temperature_2m": {"kind": "temp_f", "var": "TMP", "level": "2 m above ground", "hours": {"gfs": {"values": [0]}}}}

    d_str, cyc_str = resolve_latest_complete_cycle(
        "gfs", mcfg, sm, {"temperature_2m": [0]}, players,
        now_utc=datetime(2026, 11, 27, 6, 0, tzinfo=timezone.utc), lookback_days=1,
    )
    assert (d_str, cyc_str) == ("20261127", "00")

    dm = DownloadManager(sm, tmp_path / "raw")
    with patch("weather_pipeline.ingestion.validator.GribValidator.validate_file", side_effect=lambda p: Path(p).exists() and Path(p).stat().st_size > 0):
        out = dm.download_hour_fields(
            "gfs", d_str, cyc_str, 0,
            f"gfs.{d_str}/{cyc_str}/atmos/gfs.t{cyc_str}z.pgrb2.0p25.f000",
            f"gfs.{d_str}/{cyc_str}/atmos/gfs.t{cyc_str}z.pgrb2.0p25.f000.idx",
            [{"var": "TMP", "level": "2 m above ground", "tag": "TMP"}],
        )
    assert ("TMP", "2 m above ground") in out
    assert out[("TMP", "2 m above ground")].read_bytes().startswith(b"GRIB")
    assert nomads_mock.fetch_bytes.call_count >= 2
