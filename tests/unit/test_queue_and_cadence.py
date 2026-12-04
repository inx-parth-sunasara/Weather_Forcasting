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


def test_fake_clock_selects_latest_gfs_cycle_and_persists_state(tmp_path: Path) -> None:
    """At 2026-12-03 06:15 UTC, GFS must select 20261203_00z (not 20261202_06z) and save state immediately."""
    import json
    from datetime import datetime, timezone
    from weather_pipeline.scheduler.runner import SchedulerRunner, enumerate_candidate_cycles

    proj = Path(__file__).resolve().parents[2]
    (tmp_path / "config").mkdir()
    for fname in ("models.yaml", "settings.yaml"):
        (tmp_path / "config" / fname).write_text((proj / "config" / fname).read_text(encoding="utf-8"), encoding="utf-8")

    fake_now = datetime(2026, 12, 3, 6, 15, 0, tzinfo=timezone.utc)
    runner = SchedulerRunner(
        project_root=tmp_path,
        now_fn=lambda: fake_now,
        idx_checker=lambda m, c, h: True,
    )
    cands = enumerate_candidate_cycles(runner.models_cfg["gfs"], fake_now, lookback_cycles=1)
    assert [c[0] for c in cands] == ["20261203_00z"]

    # Seed stale incomplete 20261202_06z in state_store, then run_once at 06:15 UTC
    runner.state_store.set_entry("gfs", "20261202_06z", 0, "temperature_2m", status="failed", attempts=1, now_dt=fake_now)
    runner.state_store.save()

    fq = FakeJobQueue()
    rep = runner.run_once(models=["gfs"], profile="smoke", mode="verify", job_queue=fq)
    assert rep["enqueued_frames"] > 0
    assert all(j.cycle == "20261203_00z" for j in fq.enqueued)

    saved = json.loads((tmp_path / "data" / "state" / "scheduler_state.json").read_text(encoding="utf-8"))
    assert "20261203_00z" in saved.get("models", {}).get("gfs", {})


def test_celery_queue_dispatch_and_wait_all(monkeypatch) -> None:
    """CeleryQueue dispatches frame/loop jobs to dedicated queues and collects results."""
    import sys
    import types
    from weather_pipeline.queue.job_queue import CeleryQueue, build_job_queue

    fake_redis_mod = types.ModuleType("redis")
    fake_redis_mod.Redis = types.SimpleNamespace(from_url=lambda url: object())
    monkeypatch.setitem(sys.modules, "redis", fake_redis_mod)

    class _FakeAsyncResult:
        def __init__(self, result):
            self.result = result
            self.id = "fake-task-1"
        def ready(self):
            return True
        def successful(self):
            return True

    sent = []
    class _FakeApp:
        def send_task(self, name, args=None, kwargs=None, queue=None, task_id=None):
            sent.append((name, args, kwargs, queue, task_id))
            return _FakeAsyncResult({"results": [{"status": "PASS"}]})

    cq = CeleryQueue(redis_url="redis://localhost:6379/0", app=_FakeApp())
    assert cq.backend_name() == "celery"
    jf = JobSpec("frame:gfs:20261203_00z:000:temperature_2m", "frame", "gfs", "20261203_00z", "temperature_2m", hour=0, queue_name="render")
    jl = JobSpec("loop:gfs:20261203_00z:temperature_2m", "loop", "gfs", "20261203_00z", "temperature_2m", hours=[0, 3], queue_name="loop")
    h1 = cq.enqueue(jf, lambda: None, "root", "gfs", "20261203_00z", 0, "temperature_2m")
    h2 = cq.enqueue(jl, lambda: None, "root", "gfs", "20261203_00z", "temperature_2m", [0, 3])
    out = cq.wait_all([h1, h2])
    assert len(out) == 2 and all(exc is None for _, _, exc in out)
    assert sent[0][0] == "weather_pipeline.execute_frame_job" and sent[0][3] == "render"
    assert sent[1][0] == "weather_pipeline.execute_loop_job" and sent[1][3] == "loop"

    fake_celery_app_mod = types.ModuleType("weather_pipeline.queue.celery_app")
    fake_celery_app_mod.celery_app = types.SimpleNamespace(conf=types.SimpleNamespace(broker_url="", result_backend=""))
    monkeypatch.setitem(sys.modules, "weather_pipeline.queue.celery_app", fake_celery_app_mod)
    monkeypatch.setenv("QUEUE_BACKEND", "celery")
    q2 = build_job_queue({"queue": {"backend": "local", "redis_url": "redis://localhost:6379/0"}})
    assert isinstance(q2, CeleryQueue)


def test_scheduler_run_once_celery_uses_queue_path(monkeypatch, tmp_path: Path) -> None:
    """SchedulerRunner.run_once with QUEUE_BACKEND=celery must route via _run_once_via_queue, not sequential."""
    from weather_pipeline.scheduler.runner import SchedulerRunner

    proj = Path(__file__).resolve().parents[2]
    (tmp_path / "config").mkdir()
    for fname in ("models.yaml", "settings.yaml"):
        (tmp_path / "config" / fname).write_text((proj / "config" / fname).read_text(encoding="utf-8"), encoding="utf-8")

    runner = SchedulerRunner(project_root=tmp_path)
    called: Dict[str, Any] = {}

    def _fake_queue_run(**kwargs: Any) -> Dict[str, Any]:
        called["kwargs"] = kwargs
        return {"backend": "celery", "enqueued_frames": 0}

    monkeypatch.setenv("QUEUE_BACKEND", "celery")
    monkeypatch.setattr(runner, "_run_once_via_queue", _fake_queue_run)
    res = runner.run_once(models=["gfs"], profile="smoke", mode="verify")
    assert res["backend"] == "celery"
    assert "kwargs" in called and list(called["kwargs"]["models"]) == ["gfs"]
