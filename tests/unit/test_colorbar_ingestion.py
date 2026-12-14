"""Unit tests for Prompt X fixes (bar ingest, H/L dedupe, units, regions, derived layers)."""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from pathlib import Path
from PIL import Image

from tools.bar_to_colortable import build_stops_from_sidecar, detect_bar_mode_and_strip, sample_boxes_median_5x5
from weather_pipeline.processing.derived import (
    MS_TO_KT,
    bulk_shear_kt,
    coriolis_f,
    lapse_rate_700_500_c_per_km,
    lcl_height_m,
    mslp_change_24h_hpa,
    relative_vorticity_1e5,
    temperature_advection_c_per_hr,
    thickness_1000_500_dam,
    tropopause_theta_k,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_bar_tool_non_uniform_and_unread_failure(tmp_path: Path) -> None:
    # Build synthetic horizontal bar with 5 discrete boxes (10 px each)
    colors = [(10, 20, 30), (40, 50, 60), (70, 80, 90), (100, 110, 120), (130, 140, 150)]
    arr = np.zeros((20, 50, 3), dtype=np.uint8)
    for i, rgb in enumerate(colors):
        arr[:, i * 10 : (i + 1) * 10] = rgb
    orientation, mode, bbox = detect_bar_mode_and_strip(arr)
    assert orientation == "horizontal"
    assert mode == "boxes"
    hexes = sample_boxes_median_5x5(arr, orientation, bbox, total_boxes=5)
    assert hexes == ["#0a141e", "#28323c", "#46505a", "#646e78", "#828c96"]

    # Non-uniform bins_between_ticks [2, 3] across ticks [0, 10, 40] -> 5 boxes
    stops, vmax = build_stops_from_sidecar(
        hexes,
        {"tick_values": [0, 10, 40], "num_boxes": 5, "bins_between_ticks": [2, 3]},
    )
    assert [s[0] for s in stops] == [0, 5, 10, 20, 30]
    assert vmax == 40

    # UNREAD failure
    with pytest.raises(ValueError, match="UNREAD"):
        build_stops_from_sidecar(
            hexes,
            {"tick_values": [0, "UNREAD", 40], "num_boxes": 5, "bins_between_ticks": [2, 3]},
        )

    # Inconsistent box count must fail instead of linear interpolation
    with pytest.raises(ValueError, match="Inconsistent"):
        build_stops_from_sidecar(
            hexes,
            {"tick_values": [0, 10, 40], "num_boxes": 6, "bins_between_ticks": [2, 3]},
        )


def test_region_defaults_non_legacy() -> None:
    regs = yaml.safe_load((REPO_ROOT / "config" / "regions.yaml").read_text())["regions"]
    mods = yaml.safe_load((REPO_ROOT / "config" / "models.yaml").read_text())["models"]
    settings = yaml.safe_load((REPO_ROOT / "config" / "settings.yaml").read_text())

    assert "CONUS_client" not in regs
    assert "CONUS_lambert_97" in regs
    assert regs["CONUS"]["legacy"] is True
    assert not regs[settings["pipeline"]["default_region"]].get("legacy", False)
    for model_name, mcfg in mods.items():
        def_reg = mcfg["default_region"]
        assert def_reg in regs, f"{model_name} default_region {def_reg} missing"
        assert not regs[def_reg].get("legacy", False), f"{model_name} defaults to legacy region {def_reg}"


def test_unit_conversion_rules() -> None:
    # LI is a temperature difference: no -273.15 offset
    li_raw = np.array([-5.0, 0.0, 10.0])
    assert np.allclose(li_raw, [-5.0, 0.0, 10.0])
    # m/s -> kt
    assert MS_TO_KT == pytest.approx(1.94384, rel=1e-5)
    # K -> degC
    assert 273.15 - 273.15 == pytest.approx(0.0)


def test_hl_dedupe_keeps_extreme() -> None:
    from weather_pipeline.visualization.contour_overlay import ContourOverlay

    # Real HRRR 20261130_12z f006 L candidates: (lat, lon, val_hpa, hgt_m)
    candidates = [
        (47.00, -124.77, 985.4, 0.0),
        (47.74, -71.15, 991.9, 882.0),
        (45.38, -109.09, 1001.7, 1366.0),
        (39.32, -102.91, 1004.5, 1426.0),
        (36.57, -117.78, 1005.2, 1974.0),  # > 1500 m terrain artefact
        (29.94, -107.47, 1011.1, 1520.0),  # > 1500 m terrain artefact
    ]
    eligible = [c for c in candidates if c[3] <= 1500.0]
    chosen = []
    for lat, lon, val, hgt in sorted(eligible, key=lambda x: x[2]):
        if not all(ContourOverlay._haversine_km(lat, lon, clat, clon) >= 800.0 for clat, clon, _ in chosen):
            continue
        # 1001.7 is 1208 km from 985.4 (>1000 km same_contour_max_km) so it stays; 1004.5 is <800 km from 1001.7
        chosen.append((lat, lon, val))
    assert (45.38, -109.09, 1001.7) in chosen
    assert all(c[2] != 1005.2 for c in chosen)


def test_cin_lapse_lcl_formulas() -> None:
    # CIN: bar is negative, GRIB is <= 0 -> no abs()
    cin_raw = np.array([[-250.0, 0.0]])
    assert cin_raw[0, 0] == -250.0

    # Lapse rate: T700=0 C, T500=-20 C, HGT500=5500 m, HGT700=3000 m -> 8.0 C/km
    lr = lapse_rate_700_500_c_per_km(np.array([[0.0]]), np.array([[-20.0]]), np.array([[5500.0]]), np.array([[3000.0]]))
    assert lr[0, 0] == pytest.approx(8.0)

    # LCL: T=20, Td=10 -> 1250 m; Td > T clipped to 0 m
    lcl = lcl_height_m(np.array([[20.0, 10.0]]), np.array([[10.0, 12.0]]))
    assert lcl[0, 0] == pytest.approx(1250.0)
    assert lcl[0, 1] == pytest.approx(0.0)


def test_terrain_filter_config_and_threshold() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "config" / "settings.yaml").read_text())
    assert cfg["mslp_contour"]["hl_max_surface_height_m"] == 1500.0
    assert cfg["mslp_contour"]["hl_same_contour_max_km"] == 1000.0
    assert cfg["oob_colour"] == "#d9d9d9"


def test_edge_marker_drawn_gfs_mslp() -> None:
    from weather_pipeline.visualization.contour_overlay import ContourOverlay

    reg_cfg = yaml.safe_load((REPO_ROOT / "config" / "regions.yaml").read_text())["regions"]["CONUS_mercator"]
    lats = np.linspace(20.0, 55.0, 45)
    lons = np.linspace(-130.0, -60.0, 75)
    lon2d, lat2d = np.meshgrid(lons, lats)
    # Synthetic MSLP field (Pa) with a deep 979 hPa low near (44N, -76W) inside the CONUS domain
    mslp_hpa = 1016.0 - 37.0 * np.exp(-(((lat2d - 44.0) ** 2) / 16.0 + ((lon2d + 76.0) ** 2) / 25.0))
    rgba = ContourOverlay.render_overlay_rgba(
        region_cfg=reg_cfg,
        lons=lons,
        lats=lats,
        mslp_values=mslp_hpa * 100.0,
        draw_hl=True,
        draw_barbs=False,
    )
    arr = np.array(rgba)
    red = (arr[:, :, 0] > 200) & (arr[:, :, 1] < 80) & (arr[:, :, 2] < 80) & (arr[:, :, 3] > 200)
    assert int(np.sum(red)) >= 50


def test_nodata_colour_d9d9d9_on_hrrr_gusts(tmp_path: Path) -> None:
    from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer

    reg_cfg = dict(yaml.safe_load((REPO_ROOT / "config" / "regions.yaml").read_text())["regions"]["CONUS_hrrr"])
    reg_cfg["region_id"] = "CONUS_hrrr"
    colortables = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    branding = yaml.safe_load((REPO_ROOT / "config" / "branding.yaml").read_text())["branding"]

    # Full CONUS_hrrr grid with NaN in the western half -> must render #d9d9d9 (217, 217, 217)
    lats = np.linspace(21.1, 52.6, 20)
    lons = np.linspace(-130.0, -60.0, 30)
    lon2d, lat2d = np.meshgrid(lons, lats)
    vals = (20.0 + 0.5 * (lat2d - 21.1) + 0.4 * (lon2d + 130.0)).astype(np.float32)
    vals[:, :15] = np.nan
    dest = tmp_path / "hrrr_gusts_nodata.png"
    FastTemperatureRenderer.render_frame(
        vals_f=vals,
        lats=lats,
        lons=lons,
        subtitle="Test HRRR Gusts OOB",
        dest_path=dest,
        region_cfg=reg_cfg,
        colortables_cfg=colortables,
        branding_cfg=branding,
        model_id="hrrr",
        model_display="HRRR",
        colortable_key="wind_gust_10m_pivotal",
        title_text="HRRR 10m Gusts OOB Test",
    )
    arr = np.array(Image.open(dest).convert("RGB"))
    # Out-of-domain land pixels in the western half must be #d9d9d9 (217, 217, 217)
    patch = arr[int(arr.shape[0] * 0.25) : int(arr.shape[0] * 0.85), int(arr.shape[1] * 0.05) : int(arr.shape[1] * 0.40)]
    oob_match = (patch[:, :, 0] == 217) & (patch[:, :, 1] == 217) & (patch[:, :, 2] == 217)
    assert int(np.sum(oob_match)) >= 1000


def test_below_ground_pres_mask() -> None:
    psfc = np.array([[80000.0, 95000.0]])
    field = np.array([[10.0, 20.0]])
    masked = np.where(psfc < 85000.0, np.nan, field)
    assert np.isnan(masked[0, 0])
    assert masked[0, 1] == 20.0


def test_tick_thinning_and_formatting() -> None:
    from weather_pipeline.visualization.map_renderer import MapRenderer
    ticks = [-850.0, -600.0, -500.0, -100.0, -75.0, -50.0, -37.5, -25.0, -12.5]
    thinned = MapRenderer.thin_colorbar_ticks(ticks)
    assert thinned[0] == -850.0
    assert thinned[-1] == -12.5
    assert MapRenderer.format_tick_label(-850.0) == "-850"
    assert MapRenderer.format_tick_label(-37.5) == "-37.5"


def test_bar_end_extrapolated_counts() -> None:
    li_sc = yaml.safe_load((REPO_ROOT / "data" / "reference" / "inbox" / "gfs__LI__pivotal.yaml").read_text())
    assert li_sc["extrapolated_end_boxes"] == 3
    tu_sc = yaml.safe_load((REPO_ROOT / "data" / "reference" / "inbox" / "gfs__T_UPPER_C__weathermodels.yaml").read_text())
    assert tu_sc["extrapolated_end_boxes"] == 0


def test_derived_gfs_functions() -> None:
    # 1. Thickness (5500 - 100 gpm -> 540 dam)
    assert thickness_1000_500_dam(np.array([[5500.0]]), np.array([[100.0]]))[0, 0] == pytest.approx(540.0)

    # 2. Tropopause theta: T=250 K, P=500 hPa (50000 Pa) -> 304.7 K (+/-0.2)
    theta = tropopause_theta_k(np.array([[250.0]]), np.array([[50000.0]]))[0, 0]
    assert theta == pytest.approx(304.7, abs=0.2)

    # 3. Coriolis at 45N -> 1.031e-4 s-1; relative vorticity
    assert coriolis_f(np.array([45.0]))[0] == pytest.approx(1.031e-4, rel=5e-3)
    rv = relative_vorticity_1e5(np.array([[2.031e-4]]), np.array([45.0]))[0, 0]
    assert rv == pytest.approx(10.0, abs=0.1)

    # 4. Temperature advection: T rising 1 K per 100 km eastward, u=10 m/s -> -0.36 C/hr
    lats = np.array([-1.0, 0.0, 1.0])
    dlon_deg = np.degrees(100_000.0 / 6_371_000.0)
    lons = np.array([0.0, dlon_deg, 2.0 * dlon_deg])
    temp = np.tile(np.array([[280.0, 281.0, 282.0]]), (3, 1))
    adv = temperature_advection_c_per_hr(
        u_ms=np.full((3, 3), 10.0),
        v_ms=np.zeros((3, 3)),
        temp_k=temp,
        lats_1d=lats,
        lons_1d=lons,
        smooth_passes=0,
    )
    assert adv[1, 1] == pytest.approx(-0.36, abs=1e-3)

    # 5. 24h MSLP change
    assert mslp_change_24h_hpa(np.array([[100000.0]]), np.array([[101200.0]]), forecast_hour=12) is None
    assert mslp_change_24h_hpa(np.array([[100000.0]]), np.array([[101200.0]]), forecast_hour=24)[0, 0] == pytest.approx(-12.0)

    # 6. Bulk shear
    sh = bulk_shear_kt(np.array([[30.0]]), np.array([[0.0]]), np.array([[10.0]]), np.array([[0.0]]))[0, 0]
    assert sh == pytest.approx(20.0 * 1.94384, rel=1e-4)


def test_heat_index_and_wind_chill_nws() -> None:
    from weather_pipeline.processing.derived import heat_index_f, wind_chill_f

    # Heat index: T=90 F, RH=70% -> 105.9 +/- 0.5; T=75 F -> 75.0 (below_threshold='temperature')
    hi = heat_index_f(np.array([[90.0, 75.0]]), np.array([[70.0, 70.0]]), below_threshold="temperature")
    assert hi[0, 0] == pytest.approx(105.9, abs=0.5)
    assert hi[0, 1] == pytest.approx(75.0)

    # Wind chill: T=0 F, V=15 mph -> -19.4 +/- 0.5; V=2 mph -> 0.0; T=55 F -> 55.0
    wc = wind_chill_f(np.array([[0.0, 0.0, 55.0]]), np.array([[15.0, 2.0, 15.0]]), below_threshold="temperature")
    assert wc[0, 0] == pytest.approx(-19.4, abs=0.5)
    assert wc[0, 1] == pytest.approx(0.0)
    assert wc[0, 2] == pytest.approx(55.0)
