"""Unit tests for real queue priority, safe superseding, append-only event reporting, and log crash/retry counting."""

from __future__ import annotations

import ast
import sys
import threading
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import patch

import pytest

from weather_pipeline.queue.job_queue import (
    CeleryQueue,
    JobSpec,
    LocalJobQueue,
    model_queue_priority,
)
from weather_pipeline.queue.tasks import (
    _tick_cycle_finalize,
    execute_download_hour_job,
    execute_finalize_cycle_job,
    execute_frame_job,
    execute_hour_batch_job,
    execute_loop_job,
    set_local_finalize_counter,
)
from weather_pipeline.scheduler.events import (
    append_event,
    format_events_report,
    scan_logs_for_kills_and_retries,
    summarize_events_and_logs,
)
from weather_pipeline.scheduler.runner import SchedulerRunner
from weather_pipeline.scheduler.state import SchedulerStateStore


def test_real_priority_hrrr_runs_next_after_current_gfs_job() -> None:
    """An HRRR job added while GFS jobs are already queued runs next after the active job finishes."""
    q = LocalJobQueue(max_workers=1, use_threads=True)
    started = threading.Event()
    release = threading.Event()
    order: List[str] = []

    def _run_first() -> str:
        started.set()
        release.wait(timeout=5.0)
        order.append("gfs-1")
        return "gfs-1"

    def _run_other(label: str) -> str:
        order.append(label)
        return label

    h1 = q.enqueue(JobSpec("gfs-1", "frame", "gfs", "20261214_00z", "temperature_2m", hour=0), _run_first)
    assert started.wait(timeout=2.0)

    # Queue GFS jobs first, then add HRRR job while GFS-2 and GFS-3 are already queued
    h2 = q.enqueue(JobSpec("gfs-2", "frame", "gfs", "20261214_00z", "temperature_2m", hour=3), _run_other, "gfs-2")
    h3 = q.enqueue(JobSpec("gfs-3", "frame", "gfs", "20261214_00z", "temperature_2m", hour=6), _run_other, "gfs-3")
    h4 = q.enqueue(JobSpec("hrrr-1", "frame", "hrrr", "20261214_01z", "temperature_2m", hour=0), _run_other, "hrrr-1")

    release.set()
    results = q.wait_all([h1, h2, h3, h4], timeout_s=5.0)
    q.shutdown()

    assert all(exc is None for _, _, exc in results)
    assert order == ["gfs-1", "hrrr-1", "gfs-2", "gfs-3"]


def test_celery_priority_config_and_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    """CeleryQueue forwards model priorities (hrrr=0, gfs=9) and celery_app configures Redis priority_steps."""
    fake_redis_mod = types.ModuleType("redis")
    fake_redis_mod.Redis = types.SimpleNamespace(from_url=lambda url: object())
    monkeypatch.setitem(sys.modules, "redis", fake_redis_mod)

    sent: List[Dict[str, Any]] = []

    class _FakeAsyncResult:
        id = "tid-1"
        result = {"status": "OK"}

        def ready(self) -> bool:
            return True

        def successful(self) -> bool:
            return True

    class _FakeApp:
        def send_task(self, name: str, **kwargs: Any) -> _FakeAsyncResult:
            sent.append({"name": name, **kwargs})
            return _FakeAsyncResult()

    cq = CeleryQueue(redis_url="redis://localhost:6379/0", app=_FakeApp())
    gfs_job = JobSpec("batch:gfs:20261214_00z:000", "batch", "gfs", "20261214_00z", "temperature_2m", hour=0)
    hrrr_job = JobSpec("batch:hrrr:20261214_01z:000", "batch", "hrrr", "20261214_01z", "temperature_2m", hour=0)
    cq.enqueue(gfs_job, lambda: None)
    cq.enqueue(hrrr_job, lambda: None)

    assert sent[0]["priority"] == model_queue_priority("gfs") == 9
    assert sent[1]["priority"] == model_queue_priority("hrrr") == 0
    assert sent[1]["priority"] < sent[0]["priority"]

    # Verify celery_app.py statically configures priority_steps and queue_order_strategy
    celery_src = (Path(__file__).resolve().parents[2] / "src" / "weather_pipeline" / "queue" / "celery_app.py").read_text(encoding="utf-8")
    tree = ast.parse(celery_src)
    assert "priority_steps" in celery_src
    assert "queue_order_strategy" in celery_src
    assert tree is not None


def test_superseding_keeps_actively_progressing_hrrr_f048(tmp_path: Path) -> None:
    """An actively progressing HRRR f048 cycle must NOT be dropped when a newer hourly cycle arrives."""
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    (proj / "config" / "settings.yaml").write_text(
        "scheduler:\n  models: ['hrrr']\n  poll_interval_min: 10\n  state_dir: './data/state'\n"
        "  supersede_stale_minutes: 60\nlifecycle:\n  backfill_cycles: 2\nqueue:\n  backend: 'local'\n",
        encoding="utf-8",
    )
    f048_list = list(range(0, 49))
    (proj / "config" / "models.yaml").write_text(
        "models:\n"
        "  hrrr:\n"
        "    availability_offset_min: 0\n"
        "    active_layers: ['temperature_2m']\n"
        "    forecast_hours: {start: 0, end: 48, step: 1}\n"
        f"    cycles:\n      '00': {{forecast_hours: {f048_list}}}\n      '01': {{forecast_hours: [0, 1]}}\n",
        encoding="utf-8",
    )

    now = datetime(2026, 12, 14, 2, 0, tzinfo=timezone.utc)
    store = SchedulerStateStore(proj / "data" / "state" / "scheduler_state.json")
    # Simulate 00z f048 already having published f000..f010 10 minutes ago
    for h in range(0, 11):
        store.set_entry("hrrr", "20261214_00z", h, "temperature_2m", status="published", attempts=1, now_dt=now - timedelta(minutes=10))
    store.save()

    enqueued: List[tuple[str, int]] = []

    class _RecQ:
        def backend_name(self) -> str:
            return "local"

        def enqueue(self, job: JobSpec, _fn: Any, *_a: Any, **_kw: Any) -> JobSpec:
            if job.job_type == "frame":
                enqueued.append((job.cycle, int(job.hour)))
            return job

        def wait_all(self, handles: List[JobSpec]) -> List[tuple[JobSpec, Any, None]]:
            return [(h, {"results": [{"status": "UPDATED"}]}, None) for h in handles]

    runner = SchedulerRunner(project_root=proj, now_fn=lambda: now, idx_checker=lambda m, c, h: True)
    res = runner.run_once(models=["hrrr"], profile="full", mode="full", job_queue=_RecQ(), no_video=True)

    assert res["models"]["hrrr"]["cycles"]["20261214_00z"] == "active_progress_kept"
    assert not store.is_cycle_superseded("hrrr", "20261214_00z")
    assert any(cyc == "20261214_00z" and hr == 48 for cyc, hr in enqueued)


def test_superseded_redis_jobs_do_not_run_or_break_finalize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Superseded jobs already in Redis must exit cleanly without running or breaking finalize."""
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    (proj / "config" / "settings.yaml").write_text(
        "storage:\n  backend: local\n  local_base_path: './data/output'\nscheduler:\n  state_dir: './data/state'\n",
        encoding="utf-8",
    )
    (proj / "config" / "models.yaml").write_text(
        "models:\n  hrrr:\n    default_region: CONUS_mercator\n",
        encoding="utf-8",
    )

    kv: Dict[str, Any] = {"superseded:hrrr:20261214_00z": b"1"}

    class _FakeRedisConn:
        def get(self, k: str) -> Any:
            return kv.get(k)

        def decrby(self, k: str, n: int) -> int:
            raise AssertionError("Should not decrement finalize counter for superseded cycle")

    fake_redis_mod = types.ModuleType("redis")
    fake_redis_mod.Redis = types.SimpleNamespace(from_url=lambda url: _FakeRedisConn())
    monkeypatch.setitem(sys.modules, "redis", fake_redis_mod)
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")

    with patch("weather_pipeline.pipeline.latest_runner.run_latest", side_effect=AssertionError("Must not run_latest")):
        r_dl = execute_download_hour_job(str(proj), "hrrr", "20261214_00z", 0, ["temperature_2m"])
        r_batch = execute_hour_batch_job(str(proj), "hrrr", "20261214_00z", 0, ["temperature_2m"])
        r_frame = execute_frame_job(str(proj), "hrrr", "20261214_00z", 0, "temperature_2m")
        r_loop = execute_loop_job(str(proj), "hrrr", "20261214_00z", "temperature_2m", [0, 1])
        r_fin = execute_finalize_cycle_job(
            str(proj), "hrrr", "20261214_00z",
            {"model_path": "hrrr", "region": "CONUS_mercator", "layers": {"temperature_2m": [0, 1]}},
        )
        set_local_finalize_counter("finalize_rem:hrrr:20261214_00z", 1)
        tick = _tick_cycle_finalize(
            str(proj), "hrrr", "20261214_00z",
            {"counter_key": "finalize_rem:hrrr:20261214_00z", "backend": "redis", "redis_url": "redis://localhost:6379/0"},
            "full", "full",
        )

    assert r_dl["status"] == "SUPERSEDED"
    assert r_batch["status"] == "SUPERSEDED"
    assert r_frame["status"] == "SUPERSEDED"
    assert r_loop["status"] == "SUPERSEDED"
    assert r_fin["status"] == "SUPERSEDED"
    assert r_fin["finalized"] is False
    assert tick is None


def test_append_only_events_and_log_kill_retry_report(tmp_path: Path) -> None:
    """Append-only events.jsonl preserves metrics after cleanup and counts SIGKILL/WorkerLostError/retries."""
    events_path = tmp_path / "data" / "output" / "reports" / "events.jsonl"
    t0 = datetime(2026, 12, 14, 1, 0, 0, tzinfo=timezone.utc)

    append_event(events_path, "data_available", model="hrrr", cycle="20261214_00z", now_dt=t0, available_hours_count=2)
    append_event(events_path, "job_start", job_type="download", model="hrrr", cycle="20261214_00z", hour=0, now_dt=t0 + timedelta(seconds=5))
    append_event(events_path, "job_end", job_type="download", model="hrrr", cycle="20261214_00z", hour=0, status="DOWNLOADED", download_s=2.5, raw_mb=14.25, now_dt=t0 + timedelta(seconds=8))
    append_event(events_path, "job_end", job_type="batch", model="hrrr", cycle="20261214_00z", hour=0, status="OK", decode_s=1.2, draw_s=3.4, png_count=2, png_mb=1.5, now_dt=t0 + timedelta(seconds=15))
    append_event(events_path, "job_end", job_type="loop", model="hrrr", cycle="20261214_00z", layer="temperature_2m", status="OK", encode_s=2.1, gif_count=1, gif_mb=3.2, mp4_count=1, mp4_mb=0.8, now_dt=t0 + timedelta(seconds=20))
    append_event(events_path, "failure", job_type="frame", model="hrrr", cycle="20261214_00z", hour=1, layer="dewpoint_2m", error="QC_FAILED", now_dt=t0 + timedelta(seconds=22))

    log_file = tmp_path / "data" / "output" / "reports" / "service_logs_test.log"
    log_file.write_text(
        "render-worker-1 | Process 'ForkPoolWorker-2' pid:42 exited with 'signal 9 (SIGKILL)'\n"
        "render-worker-1 | WorkerLostError: Worker exited prematurely: signal 9 (SIGKILL) Job: batch\n"
        "download-worker-1 | Task weather_pipeline.execute_download_hour_job[abc] retry: Retry: ConnectionError\n"
        "render-worker-1 | Task weather_pipeline.execute_hour_batch_job[def] raised retry: TimeoutError\n",
        encoding="utf-8",
    )

    summary = summarize_events_and_logs(events_path, [log_file])
    cyc = summary["cycles"]["hrrr:20261214_00z"]
    assert cyc["data_available_at"] == "2026-12-14T01:00:00Z"
    assert cyc["job_start_at"] == "2026-12-14T01:00:05Z"
    assert cyc["job_end_at"] == "2026-12-14T01:00:20Z"
    assert cyc["download_s"] == 2.5
    assert cyc["decode_s"] == 1.2
    assert cyc["draw_s"] == 3.4
    assert cyc["encode_s"] == 2.1
    assert cyc["raw_mb"] == 14.25
    assert cyc["png_count"] == 2 and cyc["png_mb"] == 1.5
    assert cyc["gif_count"] == 1 and cyc["gif_mb"] == 3.2
    assert cyc["mp4_count"] == 1 and cyc["mp4_mb"] == 0.8
    assert cyc["failure_count"] == 1

    ws = scan_logs_for_kills_and_retries([log_file])
    assert ws["sigkill_count"] == 2
    assert ws["worker_lost_count"] == 1
    assert ws["retry_count"] == 2

    txt = format_events_report(summary)
    assert "hrrr 20261214_00z" in txt
    assert "SIGKILL=2" in txt
    assert "WorkerLostError=1" in txt
    assert "task_retries=2" in txt
