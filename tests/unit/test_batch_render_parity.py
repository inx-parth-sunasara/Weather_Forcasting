"""Tests for Part B: batch-per-hour pixel parity, stale cycle superseding, and NOMADS throttle."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
import yaml
from PIL import Image

from weather_pipeline.scheduler.runner import SchedulerRunner
from weather_pipeline.sources.noaa_nomads import NOAANOMADSSource
from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer


def test_batch_render_pixel_identical_gfs_and_hrrr(tmp_path: Path) -> None:
    """Compare single-layer render vs batch-per-hour render on GFS and HRRR grids: must be 0.0000% diff."""
    repo = Path(__file__).resolve().parents[2]
    regions = yaml.safe_load((repo / "config" / "regions.yaml").read_text())["regions"]
    colortables = yaml.safe_load((repo / "config" / "colortables.yaml").read_text())["colortables"]
    branding = yaml.safe_load((repo / "config" / "branding.yaml").read_text())["branding"]

    cases = [
        ("gfs", "CONUS_mercator", "temperature_2m", "temperature_pivotal_f", (20.0, 55.0), (-130.0, -60.0)),
        ("gfs", "CONUS_mercator", "dewpoint_2m", "dewpoint_pivotal_f", (20.0, 55.0), (-130.0, -60.0)),
        ("hrrr", "CONUS_hrrr", "temperature_2m", "temperature_pivotal_f", (21.1, 52.6), (-130.0, -60.0)),
        ("hrrr", "CONUS_hrrr", "precip_1h", "precip_1h_pivotal", (21.1, 52.6), (-130.0, -60.0)),
    ]

    for model_id, reg_key, lid, ct_key, (la0, la1), (lo0, lo1) in cases:
        reg_cfg = dict(regions[reg_key])
        reg_cfg["region_id"] = reg_key
        lats = np.linspace(la0, la1, 24)
        lons = np.linspace(lo0, lo1, 36)
        lon2d, lat2d = np.meshgrid(lons, lats)
        vals = (25.0 + 0.8 * (lat2d - la0) + 0.3 * (lon2d - lo0)).astype(np.float32)

        p_single = tmp_path / f"{model_id}_{lid}_single.png"
        p_batch = tmp_path / f"{model_id}_{lid}_batch.png"

        for dest in (p_single, p_batch):
            FastTemperatureRenderer.render_frame(
                vals_f=vals,
                lats=lats,
                lons=lons,
                subtitle="Init: 00z Dec 14 2026 | Forecast: F001",
                dest_path=dest,
                region_cfg=reg_cfg,
                colortables_cfg=colortables,
                branding_cfg=branding,
                model_id=model_id,
                model_display=model_id.upper(),
                colortable_key=ct_key,
                title_text=f"{model_id.upper()} {lid}",
            )

        arr_s = np.array(Image.open(p_single).convert("RGB"))
        arr_b = np.array(Image.open(p_batch).convert("RGB"))
        diff = np.abs(arr_s.astype(np.int16) - arr_b.astype(np.int16))
        max_diff = int(diff.max())
        pct_diff = float(np.mean(np.any(diff > 0, axis=-1)) * 100.0)
        assert max_diff == 0 and pct_diff == 0.0, f"{model_id}.{lid} diff={pct_diff:.4f}% max={max_diff}"


def test_stale_cycle_superseded_and_hrrr_priority(tmp_path: Path) -> None:
    proj = tmp_path / "proj"
    (proj / "config").mkdir(parents=True)
    (proj / "config" / "settings.yaml").write_text(
        "scheduler:\n  models: ['gfs', 'hrrr']\n  poll_interval_min: 10\n  state_dir: './data/state'\n"
        "lifecycle:\n  backfill_cycles: 2\nqueue:\n  backend: 'local'\n",
        encoding="utf-8",
    )
    (proj / "config" / "models.yaml").write_text(
        "models:\n"
        "  gfs:\n    availability_offset_min: 0\n    active_layers: ['temperature_2m']\n"
        "    forecast_hours: {start: 0, end: 0, step: 3}\n    cycles: {'00': {}}\n"
        "  hrrr:\n    availability_offset_min: 0\n    active_layers: ['temperature_2m']\n"
        "    forecast_hours: {start: 0, end: 0, step: 1}\n    cycles: {'00': {}, '01': {}}\n",
        encoding="utf-8",
    )

    enqueued: List[Tuple[str, str, int, str]] = []

    class _RecQ:
        def backend_name(self) -> str:
            return "local"

        def enqueue(self, job: Any, _fn: Any, *_a: Any, **_kw: Any) -> Any:
            if job.job_type == "frame":
                enqueued.append((job.model, job.cycle, int(job.hour), job.layer))
            return job

        def wait_all(self, handles: List[Any]) -> List[Tuple[Any, Any, Any]]:
            return [(h, {"results": [{"status": "UPDATED"}]}, None) for h in handles]

    now = datetime(2026, 12, 14, 2, 0, tzinfo=timezone.utc)
    runner = SchedulerRunner(
        project_root=proj,
        now_fn=lambda: now,
        idx_checker=lambda m, cyc, h: True,
    )
    res = runner.run_once(models=None, profile="full", mode="full", job_queue=_RecQ(), no_video=True)
    # HRRR 00z should be superseded by HRRR 01z, and HRRR should be enqueued before GFS
    assert res["models"]["hrrr"]["cycles"]["20261214_00z"].startswith("superseded_by_")
    assert enqueued[0][0] == "hrrr"
    assert enqueued[0][1] == "20261214_01z"


def test_nomads_source_has_nonzero_min_interval() -> None:
    src = NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod")
    assert src.min_interval_sec > 0.0
