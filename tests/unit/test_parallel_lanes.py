"""Part A: per-model scheduler lanes (own state + heartbeat), worker queue lanes, download->render chaining."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest

from weather_pipeline.queue.job_queue import (
    JobQueue,
    JobSpec,
    loop_queue_for_model,
    render_queue_for_model,
    worker_lane_for_model,
)
from weather_pipeline.scheduler.runner import SchedulerRunner, _queue_supports_is_done
from weather_pipeline.scheduler.state import (
    all_state_files,
    scheduler_lane_for_model,
    state_file_for_model,
)
from weather_pipeline.storage.archive import _load_active_cycles_from_state


def _proj(tmp_path: Path, models_yaml: str) -> Path:
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    (proj / "config" / "settings.yaml").write_text(
        "scheduler:\n  poll_interval_min: 5\n  state_dir: './data/state'\n"
        "  heartbeat_file: './data/state/heartbeat.json'\n"
        "lifecycle:\n  backfill_cycles: 1\nqueue:\n  backend: 'local'\n",
        encoding="utf-8",
    )
    (proj / "config" / "models.yaml").write_text(models_yaml, encoding="utf-8")
    return proj


def test_scheduler_lane_mapping_and_state_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert [scheduler_lane_for_model(m) for m in ("hrrr", "gfs", "rrfs", "hafsa", "hafsb/05s")] == [
        "hrrr", "gfs", "rrfs", "hafs", "hafs",
    ]
    monkeypatch.delenv("SCHEDULER_PER_MODEL_STATE", raising=False)
    assert state_file_for_model(tmp_path, "gfs").name == "scheduler_state.json"
    monkeypatch.setenv("SCHEDULER_PER_MODEL_STATE", "1")
    assert state_file_for_model(tmp_path, "gfs").name == "scheduler_state.gfs.json"
    assert state_file_for_model(tmp_path, "hafsb/06b").name == "scheduler_state.hafs.json"


def test_runner_lane_uses_own_state_and_heartbeat(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    proj = _proj(tmp_path, "models: {}\n")
    gfs = SchedulerRunner(project_root=proj, lane="gfs")
    hrrr = SchedulerRunner(project_root=proj, lane="hrrr")
    assert gfs.state_store.state_path.name == "scheduler_state.gfs.json"
    assert gfs.heartbeat_file.name == "heartbeat.gfs.json"
    assert hrrr.state_store.state_path != gfs.state_store.state_path
    assert hrrr.heartbeat_file != gfs.heartbeat_file
    gfs.check_models_in_lane(["gfs"])
    with pytest.raises(ValueError):
        gfs.check_models_in_lane(["hrrr"])
    with pytest.raises(ValueError):
        gfs.check_models_in_lane(None)
    SchedulerRunner(project_root=proj, lane="hafs").check_models_in_lane(["hafsa", "hafsb"])


def test_active_cycles_read_from_every_lane_file(tmp_path: Path) -> None:
    sd = tmp_path / "state"
    sd.mkdir()
    (sd / "scheduler_state.gfs.json").write_text(json.dumps({
        "models": {"gfs": {"20261216_00z": {}, "20261215_18z": {}}},
        # SchedulerStateStore key format "<model>:<cycle>"
        "complete_cycles": {"gfs:20261215_18z": {"completed_at": "x"}},
    }))
    (sd / "scheduler_state.hrrr.json").write_text(json.dumps({
        "models": {"hrrr": {"20261216_05z": {}}}, "complete_cycles": {},
    }))
    assert len(all_state_files(sd)) == 2
    active = _load_active_cycles_from_state(sd / "scheduler_state.gfs.json")
    assert ("gfs", "20261216_00z") in active
    assert ("hrrr", "20261216_05z") in active  # another lane's active cycle is still protected
    assert ("gfs", "20261215_18z") not in active  # completed cycle no longer protected forever


def test_worker_lane_queues(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RENDER_LANES", raising=False)
    assert render_queue_for_model("gfs") == "render" and loop_queue_for_model("hrrr") == "loop"
    monkeypatch.setenv("RENDER_LANES", "1")
    assert [worker_lane_for_model(m) for m in ("hrrr", "hafsa/05s", "hafsb", "gfs", "rrfs", "newmodel")] == [
        "fast", "fast", "fast", "bulk", "bulk", "bulk",
    ]
    assert render_queue_for_model("hrrr") == "render_fast"
    assert loop_queue_for_model("hafsb/06b") == "loop_fast"
    assert render_queue_for_model("gfs") == "render_bulk"
    assert loop_queue_for_model("rrfs") == "loop_bulk"
    # celery is not installed in the local venv: check the declared queues in the source.
    src = (Path(__file__).resolve().parents[2] / "src" / "weather_pipeline" / "queue" / "celery_app.py").read_text()
    for qn in ("download", "render_fast", "loop_fast", "render_bulk", "loop_bulk"):
        assert f'Queue("{qn}")' in src, qn


def test_celery_app_declares_lane_queues() -> None:
    pytest.importorskip("celery")
    from weather_pipeline.queue.celery_app import celery_app

    names = {q.name for q in celery_app.conf.task_queues}
    assert {"download", "render_fast", "loop_fast", "render_bulk", "loop_bulk"} <= names


class _ChainQueue(JobQueue):
    """Fake celery queue: download hour N is only 'done' after batch N-1 was already enqueued."""

    def __init__(self) -> None:
        self.events: List[str] = []
        self.batches: List[JobSpec] = []

    def backend_name(self) -> str:
        return "celery"

    def enqueue(self, job: JobSpec, fn: Any, *args: Any, **kwargs: Any) -> JobSpec:
        self.events.append(f"enqueue:{job.job_type}:{job.hour}:{job.queue_name}")
        if job.job_type == "frame":
            self.batches.append(job)
        return job

    def is_done(self, handle: JobSpec) -> bool:
        if handle.job_type != "download":
            return True
        prev_batch_enqueued = handle.hour == 0 or any(b.hour == handle.hour - 3 for b in self.batches)
        if prev_batch_enqueued:
            self.events.append(f"download_done:{handle.hour}")
        return prev_batch_enqueued

    def wait_all(self, handles: Sequence[JobSpec], timeout_s: Optional[float] = None) -> List[Tuple[JobSpec, Any, Optional[BaseException]]]:
        out = []
        for h in handles:
            if h.job_type == "download":
                raise AssertionError("downloads must not be awaited as a block")
            out.append((h, {"results": [{"layer": lid, "status": "UPDATED"} for lid in h.layer.split(",")]}, None))
        return out


def test_download_to_render_chaining_and_lane_routing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("RENDER_LANES", "1")
    monkeypatch.delenv("SCRATCH_DIR", raising=False)
    proj = _proj(
        tmp_path,
        "models:\n  gfs:\n    availability_offset_min: 0\n    active_layers: ['temperature_2m']\n"
        "    forecast_hours: {start: 0, end: 6, step: 3}\n    cycles: {'00': {}}\n",
    )
    now = datetime(2026, 12, 16, 6, 0, tzinfo=timezone.utc)
    runner = SchedulerRunner(project_root=proj, now_fn=lambda: now, idx_checker=lambda m, c, h: True, lane="gfs")
    q = _ChainQueue()
    assert _queue_supports_is_done(q)
    runner.run_once(models=["gfs"], profile="full", mode="full", job_queue=q, no_video=True)

    # Batch for f000 is enqueued before the f003 download is done, and so on (true chaining).
    ev = q.events
    assert ev.index("enqueue:frame:0:render_bulk") < ev.index("download_done:3")
    assert ev.index("enqueue:frame:3:render_bulk") < ev.index("download_done:6")
    assert [b.hour for b in q.batches] == [0, 3, 6]
    assert runner.state_store.state_path.name == "scheduler_state.gfs.json"
