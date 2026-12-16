"""Tests for config-driven forecast ranges, --plan, idempotent skip, and verify-vs-full isolation."""

from __future__ import annotations

import json
from pathlib import Path

from weather_pipeline.core.config import load_config
from weather_pipeline.ingestion.cycle_resolver import CycleResolver
from weather_pipeline.pipeline.latest_runner import (
    build_execution_plan,
    is_cycle_already_passed,
    load_pipeline_layers,
    update_pointers_if_valid,
)

ROOT = Path(__file__).resolve().parents[1]


def test_gfs_hour_list_and_layer_overrides():
    cfg = load_config(ROOT / "config")
    layers = load_pipeline_layers(ROOT / "config")
    gfs_cfg = cfg.models["gfs"]

    hrs_temp = CycleResolver.get_hours_for_model(gfs_cfg, cycle="00", layer_id="temperature_2m", layer_cfg=layers["temperature_2m"], model_name="gfs")
    # Pivotal layout: 3-hourly f000-f240 (81) then 6-hourly f246-f384 (24) = 105 frames
    assert len(hrs_temp) == 105
    assert hrs_temp[0] == 0 and hrs_temp[-1] == 384
    assert [h for h in hrs_temp if h <= 240] == list(range(0, 241, 3))
    assert [h for h in hrs_temp if h > 240] == list(range(246, 385, 6))

    hrs_p6 = CycleResolver.get_hours_for_model(gfs_cfg, cycle="00", layer_id="precip_6h", layer_cfg=layers["precip_6h"], model_name="gfs")
    assert hrs_p6[0] == 6 and hrs_p6[-1] == 384

    hrs_p120 = CycleResolver.get_hours_for_model(gfs_cfg, cycle="00", layer_id="precip_120h", layer_cfg=layers["precip_120h"], model_name="gfs")
    assert hrs_p120[0] == 120 and hrs_p120[-1] == 384


def test_hrrr_synoptic_vs_non_synoptic_hours():
    cfg = load_config(ROOT / "config")
    layers = load_pipeline_layers(ROOT / "config")
    hrrr_cfg = cfg.models["hrrr"]

    for syn in ("00", "06", "12", "18"):
        hrs = CycleResolver.get_hours_for_model(hrrr_cfg, cycle=syn, layer_id="temperature_2m", layer_cfg=layers["temperature_2m"], model_name="hrrr")
        assert len(hrs) == 49
        assert hrs[0] == 0 and hrs[-1] == 48

    hrs_04 = CycleResolver.get_hours_for_model(hrrr_cfg, cycle="04", layer_id="temperature_2m", layer_cfg=layers["temperature_2m"], model_name="hrrr")
    assert len(hrs_04) == 19
    assert hrs_04[0] == 0 and hrs_04[-1] == 18

    hrs_p1 = CycleResolver.get_hours_for_model(hrrr_cfg, cycle="00", layer_id="precip_1h", layer_cfg=layers["precip_1h"], model_name="hrrr")
    assert hrs_p1[0] == 1 and hrs_p1[-1] == 48


def test_hafs_hour_list_and_max_hour_clamp():
    cfg = load_config(ROOT / "config")
    for m in ("hafsa", "hafsb"):
        hrs = CycleResolver.get_hours_for_model(cfg.models[m], model_name=m)
        assert len(hrs) == 43
        assert hrs[0] == 0 and hrs[-1] == 126

    hrs_clamped = CycleResolver.get_hours_for_model(cfg.models["gfs"], max_hour=12, model_name="gfs")
    assert hrs_clamped == [0, 3, 6, 9, 12]


def test_plan_only_returns_counts():
    plan = build_execution_plan(ROOT, models=["gfs", "hrrr", "hafsa"], mode="full")
    assert plan["plan_only"] is True
    assert plan["total_pngs"] > 0
    assert plan["est_cpu_s"] > 0


def test_idempotent_skip_and_verify_vs_full_isolation(tmp_path: Path):
    run_id = "20261130_00z"
    sdir = tmp_path / "gfs" / "temperature_2m" / "CONUS_mercator" / "single" / run_id
    sdir.mkdir(parents=True, exist_ok=True)
    for h in (0, 3):
        (sdir / f"f{h:03d}.png").write_bytes(b"fake")
    manifest = {"summary": {"status": "complete", "qc_passed": True, "frames_succeeded": 2}}
    (sdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Verify idempotent skip detects completed cycle
    assert is_cycle_already_passed(tmp_path, "gfs", "temperature_2m", "CONUS_mercator", run_id, 2) is True

    # Full mode advances latest.json only when all_qc_passed=True
    assert update_pointers_if_valid(tmp_path, "gfs", "temperature_2m", "CONUS_mercator", run_id, ["f000.png", "f003.png"], [], manifest, False) is False
    assert not (sdir.parent / "latest.json").exists()

    assert update_pointers_if_valid(tmp_path, "gfs", "temperature_2m", "CONUS_mercator", run_id, ["f000.png", "f003.png"], [], manifest, True) is True
    assert (sdir.parent / "latest.json").exists()


def test_plan_hafs_per_storm_multiplier():
    p1 = build_execution_plan(ROOT, models=["hafsa"], mode="full", max_storms=1)
    p3 = build_execution_plan(ROOT, models=["hafsa"], mode="full", max_storms=3)
    assert p3["total_pngs"] == 3 * p1["total_pngs"]
    assert abs(p3["est_dl_mb"] - 3 * p1["est_dl_mb"]) <= 0.3
    assert p1["rows"][0]["dl_basis"] == "measured_raw_grib"
    assert p1["rows"][0]["cpu_basis"] == "assumed_benchmark"


def test_progressive_partial_cycle_then_complete(tmp_path: Path, monkeypatch):
    """Simulate partial cycle (0..12h) -> partial manifest & no latest.json; then full -> skips earlier & advances latest.json."""
    from datetime import datetime, timezone
    from PIL import Image
    import weather_pipeline.pipeline.latest_runner as lr

    run_date = "20261130"
    run_cyc = "00"
    run_id = f"{run_date}_{run_cyc}z"
    available_hours = {0, 3, 6, 9, 12}
    rendered_calls = []

    def fake_check_avail(self, rel_path: str):
        for h in range(0, 25, 3):
            if f"f{h:03d}" in rel_path:
                return (h in available_hours), "mock"
        return False, "mock"

    def fake_download_hour(self, model, date, cycle, forecast_hour, relative_grib_path, relative_idx_path, queries):
        out = {}
        cdir = self._get_hour_cache_dir(model, date, cycle)
        cdir.mkdir(parents=True, exist_ok=True)
        for q in queries:
            p = cdir / f"mock_f{forecast_hour:03d}_{q['var']}.grib2"
            p.write_bytes(b"grib")
            out[(q["var"], q["level"])] = p
        return out

    def fake_render_task(job):
        rendered_calls.append(job["hour"])
        dest = Path(job["dest_png"])
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Create valid PNG >= 50KB with std > 5.0
        import numpy as np
        arr = np.random.RandomState(job["hour"]).randint(0, 255, (650, 950, 3), dtype=np.uint8)
        Image.fromarray(arr).save(dest)
        return {"model": job["model"], "layer": job["layer"], "hour": job["hour"], "dest_png": str(dest), "grid_bounds": {}, "elapsed_s": 0.01, "pid": 1}

    def fake_vqc_task(job):
        return {"model": job["model"], "layer": job["layer"], "value_qc": {"status": "PASS", "frames_checked": len(job["hrs"]), "points_compared": 8, "max_diff": 0.0, "tolerance": 0.001, "per_frame_diffs": {}}, "elapsed_s": 0.01, "pid": 1}

    def fake_gif_task(job):
        gdir = Path(job["gdir"])
        gdir.mkdir(parents=True, exist_ok=True)
        gname = f"{job['layer']}_{job['segment']}.gif"
        (gdir / gname).write_bytes(b"GIF89a")
        return {"model": job["model"], "layer": job["layer"], "seg_idx": job["seg_idx"], "selected_name": gname, "seg_meta": {"segment": job["segment"], "selected_file": gname, "qc_passed": True}, "qc_ok": True, "elapsed_s": 0.01, "pid": 1}

    monkeypatch.setattr(lr.SourceManager, "check_availability", fake_check_avail)
    monkeypatch.setattr(lr.DownloadManager, "download_hour_fields", fake_download_hour)
    monkeypatch.setattr(lr, "_prebuild_static_overlays", lambda *a, **kw: 0.0)
    monkeypatch.setattr(lr, "_render_frame_task", fake_render_task)
    monkeypatch.setattr(lr, "_value_qc_task", fake_vqc_task)
    monkeypatch.setattr(lr, "_gif_segment_task", fake_gif_task)

    # Mock GFS hour plan to 0..24 step 3 (9 frames) so test runs fast
    orig_plan = lr.get_model_layer_plan
    def fake_plan(settings, pipeline_layers, model, cycle=None, max_hour=None, layers_filter=None):
        active, _ = orig_plan(settings, pipeline_layers, model, cycle=cycle, max_hour=24, layers_filter=layers_filter)
        return active, {lid: [0, 3, 6, 9, 12, 15, 18, 21, 24] for lid in active}
    monkeypatch.setattr(lr, "get_model_layer_plan", fake_plan)

    out_root = tmp_path / "output"
    raw_root = tmp_path / "raw"
    now = datetime(2026, 11, 30, 6, 0, tzinfo=timezone.utc)

    # 1. Partial cycle: only 0..12h available
    rep1 = lr.run_latest(
        ROOT, models=["gfs"], layers=["temperature_2m"], now_utc=now,
        output_root=out_root, raw_cache_dir=raw_root, in_process=True,
        mode="full", progressive=True, cycle_override="00",
    )
    assert rep1["results"][0]["status"] == "PARTIAL"
    assert sorted(rendered_calls) == [0, 3, 6, 9, 12]
    sdir = out_root / "gfs" / "temperature_2m" / "CONUS_mercator" / "single" / run_id
    m1 = json.loads((sdir / "manifest.json").read_text())
    assert m1["summary"]["status"] == "partial"
    assert m1["summary"]["frames_succeeded"] == 5
    assert m1["summary"]["frames_expected"] == 9
    assert not (sdir.parent / "latest.json").exists()

    # 2. Rest of cycle arrives: 15..24h now available; earlier 0..12h must be skipped
    rendered_calls.clear()
    available_hours.update({15, 18, 21, 24})
    rep2 = lr.run_latest(
        ROOT, models=["gfs"], layers=["temperature_2m"], now_utc=now,
        output_root=out_root, raw_cache_dir=raw_root, in_process=True,
        mode="full", progressive=True, cycle_override="00",
    )
    assert rep2["results"][0]["status"] == "UPDATED"
    assert sorted(rendered_calls) == [15, 18, 21, 24]
    m2 = json.loads((sdir / "manifest.json").read_text())
    assert m2["summary"]["status"] == "complete"
    assert m2["summary"]["frames_succeeded"] == 9
    assert (sdir.parent / "latest.json").exists()
    ptr = json.loads((sdir.parent / "latest.json").read_text())
    assert ptr["run_id"] == run_id



def test_gfs_scheduler_hours_and_segments_match_105_frame_layout():
    import yaml

    from weather_pipeline.ingestion.cycle_resolver import expand_hour_spec
    from weather_pipeline.scheduler.runner import get_profile_hours_and_layers

    cfg = load_config(ROOT / "config")
    gfs_cfg = cfg.models["gfs"]
    settings_cfg = yaml.safe_load((ROOT / "config" / "settings.yaml").read_text())
    hours, _ = get_profile_hours_and_layers("gfs", gfs_cfg, "full", settings_cfg, cycle_id="20261216_00z")
    assert len(hours) == 105 and 243 not in hours and 246 in hours

    # Every frame belongs to exactly one animation segment, and target_frames match.
    hrs_set = set(hours)
    covered = []
    for seg in gfs_cfg["forecast_schedule"]["animation_segments"]:
        seg_hrs = [h for h in range(seg["start_hour"], seg["end_hour"] + 1, seg["step"]) if h in hrs_set]
        assert len(seg_hrs) == seg["target_frames"], seg["name"]
        covered.extend(seg_hrs)
    assert sorted(covered) == hours

    # Layer override clips a ranged spec (precip_6h starts at f006).
    assert expand_hour_spec({**gfs_cfg["forecast_hours"], "start": 6})[:2] == [6, 9]
