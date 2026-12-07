"""Fake-clock tests for independent GFS/HRRR cycle selection, incremental HRRR hours, and round-robin enqueue."""

from __future__ import annotations

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, List, Tuple

import yaml

from weather_pipeline.scheduler.runner import SchedulerRunner

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup_sched_project(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    for fname in ("settings.yaml", "models.yaml", "layers.yaml", "colortables.yaml", "regions.yaml", "branding.yaml"):
        if (REPO_ROOT / "config" / fname).exists():
            shutil.copy2(REPO_ROOT / "config" / fname, proj / "config" / fname)
    scfg = yaml.safe_load((proj / "config" / "settings.yaml").read_text())
    scfg["storage"]["local_base_path"] = str(tmp_path / "output")
    scfg["scheduler"]["state_dir"] = str(tmp_path / "state")
    scfg["scheduler"]["heartbeat_file"] = str(tmp_path / "state" / "heartbeat.json")
    (proj / "config" / "settings.yaml").write_text(yaml.safe_dump(scfg, sort_keys=False))

    mdoc = yaml.safe_load((proj / "config" / "models.yaml").read_text())
    mdoc["models"]["gfs"]["active_layers"] = ["temperature_2m", "dewpoint_2m"]
    mdoc["models"]["gfs"]["cycles"]["00"]["forecast_hours"] = [0, 3, 6]
    mdoc["models"]["gfs"]["cycles"]["06"]["forecast_hours"] = [0, 3, 6]
    mdoc["models"]["hrrr"]["active_layers"] = ["temperature_2m", "dewpoint_2m"]
    mdoc["models"]["hrrr"]["cycles"]["06"]["forecast_hours"] = [0, 1, 2]
    (proj / "config" / "models.yaml").write_text(yaml.safe_dump(mdoc, sort_keys=False))
    return proj


class _RecordingQueue:
    def __init__(self, enqueued: List[Tuple[str, str, int, str]]) -> None:
        self.enqueued = enqueued

    def backend_name(self) -> str:
        return "local"

    def enqueue(self, job: Any, _fn: Any, *_args: Any, **_kwargs: Any) -> Any:
        if job.job_type == "frame":
            self.enqueued.append((job.model, job.cycle, int(job.hour), job.layer))
        return job

    def wait_all(self, handles: List[Any]) -> List[Tuple[Any, Any, Any]]:
        return [(h, {"results": [{"status": "UPDATED"}]}, None) for h in handles]


def test_no_new_idx_skips_model_and_checks_next(tmp_path: Path) -> None:
    proj = _setup_sched_project(tmp_path)
    enqueued: List[Tuple[str, str, int, str]] = []
    now = datetime(2026, 12, 4, 7, 0, tzinfo=timezone.utc)

    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now,
        idx_checker=lambda m, _cyc, h: (m == "hrrr" and h == 0),
    )
    res = runner.run_once(
        models=["gfs", "hrrr"],
        profile="full",
        mode="full",
        job_queue=_RecordingQueue(enqueued),
        no_video=True,
    )
    assert res["models"]["gfs"]["cycles"] == {}
    assert enqueued and all(m == "hrrr" for m, _, _, _ in enqueued)


def test_new_hrrr_hour_queues_only_new_frames(tmp_path: Path) -> None:
    proj = _setup_sched_project(tmp_path)
    enqueued: List[Tuple[str, str, int, str]] = []
    clock = [datetime(2026, 12, 4, 6, 50, tzinfo=timezone.utc)]
    avail_hours = [{0, 1}]

    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: clock[0],
        idx_checker=lambda _m, _cyc, h: h in avail_hours[0],
    )
    runner.run_once(models=["hrrr"], profile="full", mode="full", job_queue=_RecordingQueue(enqueued), no_video=True)
    assert sorted({h for _, _, h, _ in enqueued}) == [0, 1]

    # Advance fake clock by 15 min and make hour 2 available -> ONLY hour 2 frames queued
    enqueued.clear()
    clock[0] = clock[0] + timedelta(minutes=15)
    avail_hours[0] = {0, 1, 2}
    runner.run_once(models=["hrrr"], profile="full", mode="full", job_queue=_RecordingQueue(enqueued), no_video=True)
    assert sorted({h for _, _, h, _ in enqueued}) == [2]
    assert len(enqueued) == 2


def test_gfs_and_hrrr_independent_cycles_and_round_robin(tmp_path: Path) -> None:
    proj = _setup_sched_project(tmp_path)
    enqueued: List[Tuple[str, str, int, str]] = []
    # At 07:00 UTC: GFS 06z (offset 210m -> 09:30) NOT ready -> picks 00z; HRRR 06z (offset 45m -> 06:45) IS ready -> picks 06z
    now = datetime(2026, 12, 4, 7, 0, tzinfo=timezone.utc)

    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now,
        idx_checker=lambda _m, _cyc, _h: True,
    )
    runner.run_once(
        models=["gfs", "hrrr"],
        profile="full",
        mode="full",
        job_queue=_RecordingQueue(enqueued),
        no_video=True,
    )
    gfs_cycles = {c for m, c, _, _ in enqueued if m == "gfs"}
    hrrr_cycles = {c for m, c, _, _ in enqueued if m == "hrrr"}
    assert gfs_cycles == {"20261204_00z"}
    assert hrrr_cycles == {"20261204_06z"}
    models_seq = [m for m, _, _, _ in enqueued]
    assert models_seq[:4] == ["gfs", "hrrr", "gfs", "hrrr"]
