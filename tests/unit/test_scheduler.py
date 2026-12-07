"""Unit tests for SchedulerRunner, state resume, availability offset, backoff, HAFS idle, retention, and healthcheck."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

import pytest
import yaml

from scripts.healthcheck import check_heartbeat
from weather_pipeline.scheduler.runner import SchedulerRunner, enumerate_candidate_cycles
from weather_pipeline.scheduler.state import write_heartbeat
from weather_pipeline.sources.aws_s3 import AWSS3Source
from weather_pipeline.sources.noaa_nomads import NOAANOMADSSource

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_isolated_project(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    for fname in ("settings.yaml", "models.yaml"):
        shutil.copy2(REPO_ROOT / "config" / fname, proj / "config" / fname)
    # Point state_dir, heartbeat_file, local_base_path into tmp_path
    scfg = yaml.safe_load((proj / "config" / "settings.yaml").read_text())
    scfg["storage"]["local_base_path"] = str(tmp_path / "output")
    scfg["scheduler"]["state_dir"] = str(tmp_path / "state")
    scfg["scheduler"]["heartbeat_file"] = str(tmp_path / "state" / "heartbeat.json")
    (proj / "config" / "settings.yaml").write_text(yaml.safe_dump(scfg, sort_keys=False))
    return proj


def test_scheduler_availability_offset(tmp_path: Path) -> None:
    proj = _make_isolated_project(tmp_path)
    mcfg = yaml.safe_load((proj / "config" / "models.yaml").read_text())["models"]["gfs"]
    # 06:00Z cycle with offset 210m -> available at 09:30Z
    before = datetime(2026, 12, 2, 9, 29, tzinfo=timezone.utc)
    c_before = enumerate_candidate_cycles(mcfg, before, lookback_cycles=2)
    assert all(c[0] != "20261202_06z" for c in c_before)

    after = datetime(2026, 12, 2, 9, 31, tzinfo=timezone.utc)
    c_after = enumerate_candidate_cycles(mcfg, after, lookback_cycles=2)
    assert c_after[0][0] == "20261202_06z"


def test_scheduler_state_resume_and_idempotent_second_run(tmp_path: Path) -> None:
    proj = _make_isolated_project(tmp_path)
    calls: List[Dict[str, Any]] = []

    def fake_run_latest(**kwargs: Any) -> Dict[str, Any]:
        calls.append(kwargs)
        return {"status": "ok"}

    now = datetime(2026, 12, 2, 14, 0, tzinfo=timezone.utc)
    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now,
        run_latest_fn=fake_run_latest,
        idx_checker=lambda m, c, h: True,
    )
    res1 = runner.run_once(models=["hrrr"], profile="smoke", mode="full", cycles_override={"hrrr": ["20261202_12z"]})
    assert res1["models"]["hrrr"]["cycles"]["20261202_12z"] == "complete"
    # 3 hourly calls (no_gif=True) + 1 final cycle-complete GIF call (no_gif=False)
    assert len(calls) == 4
    assert calls[-1]["no_gif"] is False

    # Second run is completely idempotent (skips completed cycle)
    calls.clear()
    runner2 = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now,
        run_latest_fn=fake_run_latest,
        idx_checker=lambda m, c, h: True,
    )
    res2 = runner2.run_once(models=["hrrr"], profile="smoke", mode="full", cycles_override={"hrrr": ["20261202_12z"]})
    assert res2["models"]["hrrr"]["cycles"]["20261202_12z"] == "skipped_complete"
    assert calls == []


def test_scheduler_publish_only_on_complete_cycle(tmp_path: Path) -> None:
    proj = _make_isolated_project(tmp_path)
    calls: List[Dict[str, Any]] = []

    def fake_run_latest(**kwargs: Any) -> Dict[str, Any]:
        calls.append(kwargs)
        return {"status": "ok"}

    now = datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)
    # Only f000 and f006 available (f012 not yet available)
    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now,
        run_latest_fn=fake_run_latest,
        idx_checker=lambda m, c, h: h in (0, 6),
    )
    res = runner.run_once(models=["hrrr"], profile="smoke", mode="full", cycles_override={"hrrr": ["20261202_12z"]})
    assert "in_progress (2/3)" in res["models"]["hrrr"]["cycles"]["20261202_12z"]
    assert all(c["no_gif"] is True for c in calls)


def test_scheduler_backoff_and_max_attempts_failed(tmp_path: Path) -> None:
    proj = _make_isolated_project(tmp_path)
    clk = [datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)]

    def failing_runner(**kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError("boom")

    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: clk[0],
        run_latest_fn=failing_runner,
        idx_checker=lambda m, c, h: h == 0,
    )
    runner.run_once(models=["hrrr"], profile="smoke", mode="full", cycles_override={"hrrr": ["20261202_12z"]})
    ent = runner.state_store.get_entry("hrrr", "20261202_12z", 0, "temperature_2m")
    assert ent["attempts"] == 1
    assert ent["status"] == "pending"
    assert ent["next_retry_at"] is not None

    # Immediate re-run within backoff does NOT increment attempts
    runner.run_once(models=["hrrr"], profile="smoke", mode="full", cycles_override={"hrrr": ["20261202_12z"]})
    assert runner.state_store.get_entry("hrrr", "20261202_12z", 0, "temperature_2m")["attempts"] == 1

    # Advance clock 4 times past max_attempts (5) -> permanently failed
    for _ in range(4):
        clk[0] += timedelta(minutes=30)
        runner.run_once(models=["hrrr"], profile="smoke", mode="full", cycles_override={"hrrr": ["20261202_12z"]})
    ent_final = runner.state_store.get_entry("hrrr", "20261202_12z", 0, "temperature_2m")
    assert ent_final["attempts"] == 5
    assert ent_final["status"] == "failed"


def test_scheduler_hafs_no_active_storm_idle(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    proj = _make_isolated_project(tmp_path)
    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc),
        hafs_discoverer=lambda m, dt: [],
    )
    res = runner.run_once(models=["hafsa"], profile="smoke", mode="full")
    assert res["models"]["hafsa"]["status"] == "idle"
    assert runner.state_store.data["model_status"]["hafsa"]["status"] == "idle"
    out = capsys.readouterr().out
    assert '"event":"no_active_storm"' in out


def test_scheduler_retention_keeps_latest_pointer(tmp_path: Path) -> None:
    proj = _make_isolated_project(tmp_path)
    out_root = tmp_path / "output"
    tdir = out_root / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single"
    for cyc in ("20261128_00z", "20261128_06z", "20261201_00z", "20261201_12z", "20261202_00z", "20261202_06z"):
        (tdir / cyc).mkdir(parents=True)
        (tdir / cyc / "f000.png").write_bytes(b"PNG")
    # Point latest.json to the oldest cycle to prove it is never deleted
    (tdir / "latest.json").write_text(json.dumps({"run_id": "20261128_00z"}))

    runner = SchedulerRunner(project_root=proj)
    pruned = runner.prune_local_cycles("hrrr", out_root, dry_run=False)
    assert (tdir / "20261128_00z").exists()
    assert len(pruned) == 1
    assert not (tdir / "20261128_06z").exists()
    assert (proj / "data" / "archive" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / "20261128_06z" / "f000.png").exists()


def test_scheduler_healthcheck_ok_and_stale(tmp_path: Path) -> None:
    hb = tmp_path / "heartbeat.json"
    now = datetime(2026, 12, 2, 12, 0, tzinfo=timezone.utc)
    write_heartbeat(hb, now_dt=now)
    ok, msg_ok = check_heartbeat(hb, max_age_min=30.0, now_dt=now + timedelta(minutes=5))
    assert ok is True
    assert msg_ok.startswith("OK:")

    stale, msg_stale = check_heartbeat(hb, max_age_min=30.0, now_dt=now + timedelta(minutes=35))
    assert stale is False
    assert msg_stale.startswith("STALE:")


def test_pooled_session_config() -> None:
    s3 = AWSS3Source(bucket_name="noaa-gfs-bdp-pds")
    nom = NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov")
    assert s3.pool_maxsize == 16
    assert nom.pool_maxsize == 4
