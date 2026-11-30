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
    assert len(hrs_temp) == 129
    assert hrs_temp[0] == 0 and hrs_temp[-1] == 384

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
