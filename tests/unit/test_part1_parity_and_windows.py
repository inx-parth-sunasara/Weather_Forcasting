"""Tests for Part 1: overlay self-check, windowed accumulation hours, night DSWRF, and absent-field skips."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from weather_pipeline.core.config import load_config
from weather_pipeline.pipeline.latest_runner import get_model_layer_plan, load_pipeline_layers
from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer, verify_projection_and_overlays


def test_verify_projection_and_overlays_passes() -> None:
    proj = Path(__file__).resolve().parents[2]
    settings = load_config(proj / "config")
    res = verify_projection_and_overlays(settings.regions)
    assert res["boundary_pixels"] >= 200
    for req in ("states", "coastline", "countries", "lakes"):
        assert res["geoms"][req] > 0


def test_windowed_layers_never_render_before_window_in_hours_override() -> None:
    proj = Path(__file__).resolve().parents[2]
    settings = load_config(proj / "config")
    pl = load_pipeline_layers(proj / "config")

    _, hbl_f003 = get_model_layer_plan(settings, pl, "gfs", cycle="06", hours_override=[3])
    assert hbl_f003.get("precip_3h") == [3]
    for later_lid in ("precip_6h", "precip_12h", "precip_24h", "precip_48h", "precip_120h"):
        if later_lid in hbl_f003:
            assert hbl_f003[later_lid] == [], f"{later_lid} rendered at f003!"

    _, hbl_f000 = get_model_layer_plan(settings, pl, "gfs", cycle="06", hours_override=[0])
    if "dswrf_sfc" in hbl_f000:
        assert hbl_f000["dswrf_sfc"] == []

    _, hrrr_f000 = get_model_layer_plan(settings, pl, "hrrr", cycle="06", hours_override=[0])
    if "precip_1h" in hrrr_f000:
        assert hrrr_f000["precip_1h"] == []


def test_all_zero_night_dswrf_does_not_fail_banding_qc(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[2]
    settings = load_config(proj / "config")
    pl = load_pipeline_layers(proj / "config")
    lcfg = pl["dswrf_sfc"]
    reg_cfg = settings.regions["CONUS_mercator"]

    lats = np.linspace(15.0, 60.0, 20)
    lons = np.linspace(-135.0, -55.0, 30)
    vals = np.zeros((20, 30), dtype=np.float64)
    out = tmp_path / "dswrf_night.png"
    FastTemperatureRenderer.render_frame(
        vals_f=vals,
        lats=lats,
        lons=lons,
        subtitle="Valid Night Zero",
        dest_path=out,
        region_cfg=reg_cfg,
        colortables_cfg=settings.colortables,
        branding_cfg=settings.branding,
        model_id="gfs",
        model_display="GFS",
        colortable_key=lcfg["colortable"],
        title_text=lcfg["title"].format(model_display="GFS"),
        cbar_ticks=lcfg["cbar_ticks"],
        cbar_label=lcfg["cbar_label"],
        allow_uniform=False,
        sparse=False,
    )
    assert out.exists() and out.stat().st_size > 10000
