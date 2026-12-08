"""Fake-clock scheduler, loop trigger (85 vs 19 frames), and keep_runs=12 retention tests for RRFS."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

from weather_pipeline.pipeline.latest_runner import (
    _layer_level,
    get_model_layer_plan,
    load_pipeline_layers,
)
from weather_pipeline.core.config import load_config
from weather_pipeline.scheduler.runner import SchedulerRunner, get_profile_hours_and_layers
from weather_pipeline.storage.archive import ArchiveManager

REPO_ROOT = Path(__file__).resolve().parents[2]


def _setup_rrfs_proj(tmp_path: Path) -> Path:
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    for fname in ("settings.yaml", "models.yaml", "layers.yaml", "colortables.yaml", "regions.yaml", "branding.yaml"):
        if (REPO_ROOT / "config" / fname).exists():
            shutil.copy2(REPO_ROOT / "config" / fname, proj / "config" / fname)
    scfg = yaml.safe_load((proj / "config" / "settings.yaml").read_text())
    scfg["storage"]["local_base_path"] = str(tmp_path / "output")
    scfg["scheduler"]["state_dir"] = str(tmp_path / "state")
    scfg["scheduler"]["heartbeat_file"] = str(tmp_path / "state" / "heartbeat.json")
    scfg["archive"]["local_base_path"] = str(tmp_path / "archive")
    (proj / "config" / "settings.yaml").write_text(yaml.safe_dump(scfg, sort_keys=False))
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


def test_rrfs_long_vs_short_cycle_hours_and_offset(tmp_path: Path) -> None:
    proj = _setup_rrfs_proj(tmp_path)
    models_doc = yaml.safe_load((proj / "config" / "models.yaml").read_text())
    scfg = yaml.safe_load((proj / "config" / "settings.yaml").read_text())
    rrfs_cfg = models_doc["models"]["rrfs"]

    # Long cycles (00/06/12/18z) -> 85 frames; short cycles (03/09/15/21z) -> 19 frames
    for cyc in ("00", "06", "12", "18"):
        hrs, layers = get_profile_hours_and_layers("rrfs", rrfs_cfg, "full", scfg, cycle_id=f"20261208_{cyc}z")
        assert len(hrs) == 85 and hrs[0] == 0 and hrs[-1] == 84
        assert len(layers) == 13
    for cyc in ("03", "09", "15", "21"):
        hrs, _ = get_profile_hours_and_layers("rrfs", rrfs_cfg, "full", scfg, cycle_id=f"20261208_{cyc}z")
        assert len(hrs) == 19 and hrs[0] == 0 and hrs[-1] == 18

    # Fake-clock: at 01:10Z (+70m < availability_offset_min=75), 00z is not eligible -> picks 20261207_21z (19 frames)
    enqueued_short: List[Tuple[str, str, int, str]] = []
    now_t = datetime(2026, 12, 8, 1, 10, tzinfo=timezone.utc)
    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now_t,
        idx_checker=lambda m, _cyc, _h: m == "rrfs",
    )
    runner.run_once(models=["rrfs"], profile="full", mode="full", job_queue=_RecordingQueue(enqueued_short), no_video=True)
    t2m_short = [h for (m, c, h, l) in enqueued_short if m == "rrfs" and c == "20261207_21z" and l == "temperature_2m"]
    assert len(t2m_short) == 19 and sorted(t2m_short) == list(range(19))

    # Fake-clock advances to 01:15Z (+75m): 20261208_00z becomes eligible -> 85 frames
    enqueued_long: List[Tuple[str, str, int, str]] = []
    now_t2 = datetime(2026, 12, 8, 1, 15, tzinfo=timezone.utc)
    runner2 = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now_t2,
        idx_checker=lambda m, _cyc, _h: m == "rrfs",
    )
    runner2.run_once(models=["rrfs"], profile="full", mode="full", job_queue=_RecordingQueue(enqueued_long), no_video=True)
    t2m_long = [h for (m, c, h, l) in enqueued_long if m == "rrfs" and c == "20261208_00z" and l == "temperature_2m"]
    assert len(t2m_long) == 85 and sorted(t2m_long) == list(range(85))


def test_rrfs_loop_trigger_85_and_19_frames_and_cloud_level(tmp_path: Path) -> None:
    settings = load_config(REPO_ROOT / "config")
    pl = load_pipeline_layers(REPO_ROOT / "config")
    assert _layer_level(pl["cloud_cover_total"], "rrfs") == "entire atmosphere (considered as a single layer)"
    assert _layer_level(pl["cloud_cover_total"], "gfs") == "entire atmosphere"

    # Verify loop frame counts per layer for long (00z -> 85 frames, 84 for precip_1h) and short (03z -> 19 frames, 18 for precip_1h)
    _, hrs_long = get_model_layer_plan(settings, pl, "rrfs", cycle="00", profile="full")
    assert len(hrs_long["temperature_2m"]) == 85
    assert len(hrs_long["precip_1h"]) == 84

    _, hrs_short = get_model_layer_plan(settings, pl, "rrfs", cycle="03", profile="full")
    assert len(hrs_short["temperature_2m"]) == 19
    assert len(hrs_short["precip_1h"]) == 18


def test_rrfs_keep_runs_12_retention(tmp_path: Path) -> None:
    proj = _setup_rrfs_proj(tmp_path)
    scfg = yaml.safe_load((proj / "config" / "settings.yaml").read_text())
    mdoc = yaml.safe_load((proj / "config" / "models.yaml").read_text())
    out_root = Path(scfg["storage"]["local_base_path"])
    arch_root = Path(scfg["archive"]["local_base_path"])
    raw_root = tmp_path / "raw"
    raw_root.mkdir()

    # Create 15 synthetic RRFS runs (8/day across ~2 days)
    cycles = [
        "20261206_15z", "20261206_18z", "20261206_21z",
        "20261207_00z", "20261207_03z", "20261207_06z", "20261207_09z",
        "20261207_12z", "20261207_15z", "20261207_18z", "20261207_21z",
        "20261208_00z", "20261208_03z", "20261208_06z", "20261208_09z",
    ]
    base = out_root / "rrfs" / "temperature_2m" / "CONUS_mercator" / "single"
    for cid in cycles:
        cdir = base / cid
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "f000.png").write_bytes(b"PNG")
    (base / "latest.json").write_text('{"run_id": "20261208_09z"}')

    rep = ArchiveManager.cleanup_and_archive(
        output_root=out_root,
        raw_root=raw_root,
        archive_root=arch_root,
        models_cfg=mdoc["models"],
        settings_cfg=scfg,
        retention_cfg=mdoc.get("retention", {}),
        dry_run=True,
        now_dt=datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc),
    )
    rrfs_rep = rep["models"]["rrfs"]
    assert rrfs_rep["keep_n"] == 12
    assert len(rrfs_rep["plan"]) == 3
    assert {p["cycle"] for p in rrfs_rep["plan"]} == {"20261206_15z", "20261206_18z", "20261206_21z"}
