"""Tests for Part 3: round-robin fairness, hourly+6h cadence planning, JobQueue, and restart-resume."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from weather_pipeline.queue.job_queue import JobQueue, JobSpec, LocalJobQueue, round_robin_interleave
from weather_pipeline.scheduler.runner import SchedulerRunner, enumerate_candidate_cycles


class FakeJobQueue(JobQueue):
    def __init__(self) -> None:
        self.enqueued: List[JobSpec] = []

    def backend_name(self) -> str:
        return "fake"

    def enqueue(self, job: JobSpec, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> JobSpec:
        self.enqueued.append(job)
        return job

    def wait_all(self, handles: Sequence[JobSpec], timeout_s: Optional[float] = None) -> List[Tuple[JobSpec, Any, Optional[BaseException]]]:
        return [(j, {"results": [{"layer": j.layer, "status": "UPDATED"}]}, None) for j in handles]


def test_round_robin_interleave_prevents_starvation() -> None:
    gfs_jobs = [JobSpec(f"g{i}", "frame", "gfs", "20261203_00z", "t2m", hour=i) for i in range(5)]
    hrrr_jobs = [JobSpec(f"h{i}", "frame", "hrrr", "20261203_00z", "t2m", hour=i) for i in range(2)]
    out = round_robin_interleave({"gfs": gfs_jobs, "hrrr": hrrr_jobs})
    assert [j.model for j in out[:4]] == ["gfs", "hrrr", "gfs", "hrrr"]
    assert [j.model for j in out[4:]] == ["gfs", "gfs", "gfs"]


def test_hourly_and_6hourly_models_planned_together_and_resume(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[2]
    # Copy config into tmp_path and inject a fake hourly model + 6-hourly model
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    for fname in ("settings.yaml", "models.yaml", "layers.yaml", "regions.yaml", "colortables.yaml", "branding.yaml"):
        src = proj / "config" / fname
        if src.exists():
            (cfg_dir / fname).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")

    hourly_cfg = {
        "cycles": [f"{h:02d}" for h in range(24)],
        "availability_offset_min": 30,
        "forecast_hours": {"start": 0, "end": 2, "step": 1},
        "active_layers": ["temperature_2m"],
    }
    six_h_cfg = {
        "cycles": {"00": {}, "06": {}, "12": {}, "18": {}},
        "availability_offset_min": 60,
        "forecast_hours": {"start": 0, "end": 6, "step": 3},
        "active_layers": ["temperature_2m"],
    }
    now = datetime(2026, 12, 3, 7, 15, tzinfo=timezone.utc)
    assert enumerate_candidate_cycles(hourly_cfg, now, lookback_cycles=1)[0][0] == "20261203_06z"
    assert enumerate_candidate_cycles(six_h_cfg, now, lookback_cycles=1)[0][0] == "20261203_06z"

    runner = SchedulerRunner(
        project_root=tmp_path,
        now_fn=lambda: now,
        idx_checker=lambda m, c, h: True,
    )
    runner.models_cfg = {"fake_hourly": hourly_cfg, "fake_6h": six_h_cfg}
    fq = FakeJobQueue()
    rep1 = runner.run_once(models=["fake_hourly", "fake_6h"], profile="full", mode="verify", job_queue=fq)
    assert rep1["enqueued_frames"] == 6  # 3 from fake_hourly + 3 from fake_6h
    assert [j.model for j in fq.enqueued[:2]] == ["fake_hourly", "fake_6h"]

    # Second run (restart-resume): all frames already published -> 0 enqueued
    fq2 = FakeJobQueue()
    rep2 = runner.run_once(models=["fake_hourly", "fake_6h"], profile="full", mode="verify", job_queue=fq2)
    assert rep2["enqueued_frames"] == 0


def test_local_job_queue_executes() -> None:
    q = LocalJobQueue(max_workers=2, use_threads=True)
    j = JobSpec("j1", "frame", "gfs", "20261203_00z", "t2m", hour=0)
    h = q.enqueue(j, lambda x: x * 2, 21)
    res = q.wait_all([h])
    assert res[0][1] == 42 and res[0][2] is None
    q.shutdown()


def test_sanitize_job_id_and_real_rq_job_validation() -> None:
    from unittest.mock import MagicMock
    from weather_pipeline.queue.job_queue import sanitize_job_id

    spec = JobSpec("frame:hrrr:20261203_06z:000:temperature_2m", "frame", "hrrr", "20261203_06z", "temperature_2m", hour=0)
    assert ":" not in spec.job_id
    assert spec.job_id == "frame_hrrr_20261203_06z_000_temperature_2m"
    assert spec.extra["raw_job_id"] == "frame:hrrr:20261203_06z:000:temperature_2m"
    assert sanitize_job_id("loop:gfs:20261203/00z:precip_3h") == "loop_gfs_20261203_00z_precip_3h"

    try:
        from rq.job import Job
        rq_job = Job.create(func=lambda: None, id=spec.job_id, connection=MagicMock())
        assert rq_job.id == spec.job_id
    except ImportError:
        pass
