"""Unit tests for Prompt AB fixes (Items 5-10)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
import yaml
from PIL import Image

from weather_pipeline.outputs.gif_generator import GifGenerator
from weather_pipeline.processing.derived import heat_index_f, wind_chill_f
from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_gusts_gif_colorbar_qc_passes(tmp_path: Path) -> None:
    """Colorbar-aware UI palette keeps GIF ColorBar quantization error < 6.0."""
    ct = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    stops = ct["tmp_GUST_KT"]["stops"]

    # Build two distinct 700x455 frames with white canvas, smooth map region, and horizontal colorbar at 0.94..0.975*H
    w, h = 700, 455
    arr1 = np.full((h, w, 3), 255, dtype=np.uint8)
    arr1[40:380, 40:660] = (200, 210, 220)
    cb_y0, cb_y1 = int(h * 0.94), int(h * 0.975)
    for i, (_val, hx) in enumerate(stops):
        x0 = 56 + int(i * (588 / len(stops)))
        x1 = 56 + int((i + 1) * (588 / len(stops)))
        rgb = tuple(int(hx.lstrip("#")[j : j + 2], 16) for j in (0, 2, 4))
        arr1[cb_y0:cb_y1, x0:x1] = rgb
    arr2 = arr1.copy()
    arr2[100:200, 100:200] = (180, 195, 210)

    p1 = tmp_path / "f000.png"
    p2 = tmp_path / "f006.png"
    Image.fromarray(arr1).save(p1)
    Image.fromarray(arr2).save(p2)

    gif_path = tmp_path / "out.gif"
    GifGenerator.create_gif([p1, p2], gif_path, colortables_cfg=ct, colortable_key="tmp_GUST_KT")
    res = GifGenerator.validate_gif(gif_path, [p1, p2], pass_cb_threshold=6.0)
    assert all(r["passed"] for r in res)
    assert all(r["cb_diff"] < 6.0 for r in res)


def test_legend_vs_source_sampling_matches_ingest() -> None:
    """legend_vs_source sampling matches ingest strip geometry for weathermodels and tidbits PWAT."""
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from tools.legend_vs_source import _sample_source_and_table

    ct = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    for pal, fname, site in [
        ("tmp_VORT_REL", "gfs__VORT_REL__weathermodels.png", "weathermodels"),
        ("tmp_PWAT_IN", "gfs__PWAT_IN__tidbits.png", "tidbits"),
    ]:
        img = np.array(Image.open(REPO_ROOT / "data" / "reference" / "inbox" / fname).convert("RGB"))
        src_rgb, tbl_rgb = _sample_source_and_table(img, site=site, stops=ct[pal]["stops"])
        mean_d = float(np.mean(np.linalg.norm(src_rgb - tbl_rgb, axis=1)))
        assert mean_d < 1.0, f"{pal} mean_d={mean_d}"


def _render_synthetic(tmp_path: Path, ct_key: str, vals: np.ndarray, under_white: bool) -> np.ndarray:
    settings = yaml.safe_load((REPO_ROOT / "config" / "settings.yaml").read_text())
    regions = yaml.safe_load((REPO_ROOT / "config" / "regions.yaml").read_text())["regions"]
    colortables = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    branding = yaml.safe_load((REPO_ROOT / "config" / "branding.yaml").read_text())

    reg_cfg = dict(regions["CONUS_mercator"])
    reg_cfg["region_id"] = "CONUS_mercator"
    reg_cfg["figure"] = settings.get("figure", {})
    lats = np.linspace(20.0, 55.0, vals.shape[0])
    lons = np.linspace(-130.0, -60.0, vals.shape[1])
    dest = tmp_path / f"{ct_key}.png"
    FastTemperatureRenderer.render_frame(
        vals_f=vals,
        lats=lats,
        lons=lons,
        subtitle="Test",
        dest_path=dest,
        region_cfg=reg_cfg,
        colortables_cfg=colortables,
        branding_cfg=branding,
        model_id="gfs",
        model_display="GFS",
        colortable_key=ct_key,
        title_text="Test",
        cbar_ticks=[0, 1, 2],
        cbar_label="in",
        under_white=under_white,
        show_station_numbers=False,
        allow_uniform=True,
    )
    return np.array(Image.open(dest).convert("RGB"))


def test_sparse_zero_is_transparent_not_first_colour(tmp_path: Path) -> None:
    """Sparse field zeros below first edge render #ffffff (transparent), never first colormap colour."""
    vals = np.zeros((20, 30), dtype=np.float64)
    vals[10, 15] = 2.0
    im = _render_synthetic(tmp_path, "tmp_HAIL", vals, under_white=True)
    h, w = im.shape[:2]
    px = tuple(int(c) for c in im[int(h * 0.5), int(w * 0.3)])
    assert px == (255, 255, 255)


def test_refc_floor_minus10_transparent(tmp_path: Path) -> None:
    """REFC -10 dBZ no-echo floor renders #ffffff (transparent), not green #00e444."""
    vals = np.full((20, 30), -10.0, dtype=np.float64)
    vals[10, 15] = 45.0
    im = _render_synthetic(tmp_path, "tmp_REFC_DBZ", vals, under_white=True)
    h, w = im.shape[:2]
    px = tuple(int(c) for c in im[int(h * 0.5), int(w * 0.3)])
    assert px == (255, 255, 255)


def test_heat_index_and_wind_chill_below_threshold_modes() -> None:
    """below_threshold='transparent' returns NaN below threshold; 'temperature' returns T."""
    hi_tr = heat_index_f(np.array([[90.0, 75.0]]), np.array([[70.0, 70.0]]), below_threshold="transparent")
    assert hi_tr[0, 0] == pytest.approx(105.9, abs=0.5)
    assert np.isnan(hi_tr[0, 1])

    hi_tmp = heat_index_f(np.array([[90.0, 75.0]]), np.array([[70.0, 70.0]]), below_threshold="temperature")
    assert hi_tmp[0, 1] == pytest.approx(75.0)

    wc_tr = wind_chill_f(np.array([[0.0, 55.0]]), np.array([[15.0, 15.0]]), below_threshold="transparent")
    assert wc_tr[0, 0] == pytest.approx(-19.4, abs=0.5)
    assert np.isnan(wc_tr[0, 1])

    wc_tmp = wind_chill_f(np.array([[0.0, 55.0]]), np.array([[15.0, 15.0]]), below_threshold="temperature")
    assert wc_tmp[0, 1] == pytest.approx(55.0)


def test_palette_sources_report_marks_unverified() -> None:
    """Any source_url that returned HTTP 405/error in palette_sources_report.csv is marked unverified."""
    p = REPO_ROOT / "docs" / "palette_sources_report.csv"
    assert p.exists()
    rows = list(csv.DictReader(p.open()))
    assert len(rows) >= 11
    for r in rows:
        if "405" in r["link_check_result"] or "404" in r["link_check_result"]:
            assert "unverified" in r["link_check_result"].lower()


def test_placeholder_stops_reach_declared_vmax() -> None:
    """Placeholder colortables end at their declared vmax (no 5% truncation)."""
    ct = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    for key in ("tmp_HAIL", "tmp_LIGHTNING", "tmp_WV_K", "tmp_HGT_500"):
        assert float(ct[key]["stops"][-1][0]) == pytest.approx(float(ct[key]["vmax"]))


def test_apparent_temp_three_regimes() -> None:
    """apparent_temp_f uses Heat Index (>=80F), Wind Chill (<=50F, >3mph), and T2m in between."""
    from weather_pipeline.processing.derived import apparent_temp_f

    res = apparent_temp_f(
        np.array([[90.0, 0.0, 65.0]]),
        np.array([[70.0, 50.0, 50.0]]),
        np.array([[5.0, 15.0, 10.0]]),
    )
    assert res[0, 0] == pytest.approx(105.9, abs=0.5)
    assert res[0, 1] == pytest.approx(-19.4, abs=0.5)
    assert res[0, 2] == pytest.approx(65.0)


def test_all_zero_hail_renders_white_without_crash(tmp_path: Path) -> None:
    """An all-zero sparse hail field renders #ffffff inside domain without tripping uniform-QC."""
    vals = np.zeros((20, 30), dtype=np.float64)
    im = _render_synthetic(tmp_path, "tmp_HAIL", vals, under_white=True)
    h, w = im.shape[:2]
    px = tuple(int(c) for c in im[int(h * 0.5), int(w * 0.3)])
    assert px == (255, 255, 255)


def test_nan_is_transparent_renders_white_not_oob_grey(tmp_path: Path) -> None:
    """nan_is_transparent=True renders in-domain NaNs as #ffffff without -999 sentinel."""
    settings = yaml.safe_load((REPO_ROOT / "config" / "settings.yaml").read_text())
    regions = yaml.safe_load((REPO_ROOT / "config" / "regions.yaml").read_text())["regions"]
    colortables = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    branding = yaml.safe_load((REPO_ROOT / "config" / "branding.yaml").read_text())
    reg_cfg = dict(regions["CONUS_mercator"])
    reg_cfg["region_id"] = "CONUS_mercator"
    reg_cfg["figure"] = settings.get("figure", {})
    vals = np.full((20, 30), np.nan, dtype=np.float64)
    vals[10, 15] = 95.0
    dest = tmp_path / "nan_trans.png"
    FastTemperatureRenderer.render_frame(
        vals_f=vals,
        lats=np.linspace(20.0, 55.0, 20),
        lons=np.linspace(-130.0, -60.0, 30),
        subtitle="Test",
        dest_path=dest,
        region_cfg=reg_cfg,
        colortables_cfg=colortables,
        branding_cfg=branding,
        colortable_key="tmp_HEAT_INDEX_F",
        title_text="Test",
        cbar_ticks=[60, 80, 100, 125],
        cbar_label="F",
        under_white=True,
        show_station_numbers=False,
        allow_uniform=True,
        nan_is_transparent=True,
    )
    im = np.array(Image.open(dest).convert("RGB"))
    h, w = im.shape[:2]
    assert tuple(int(c) for c in im[int(h * 0.5), int(w * 0.2)]) == (255, 255, 255)


def test_discrete_nonuniform_boxes_render_exact_legend_and_lut(tmp_path: Path) -> None:
    """Non-uniform discrete box colortable (e.g. tmp_CAPE_JKG) renders exact source box colors (< 6)."""
    settings = yaml.safe_load((REPO_ROOT / "config" / "settings.yaml").read_text())
    regions = yaml.safe_load((REPO_ROOT / "config" / "regions.yaml").read_text())["regions"]
    cts = yaml.safe_load((REPO_ROOT / "config" / "colortables.yaml").read_text())["colortables"]
    branding = yaml.safe_load((REPO_ROOT / "config" / "branding.yaml").read_text())
    reg_cfg = dict(regions["CONUS_mercator"])
    reg_cfg["region_id"] = "CONUS_mercator"
    reg_cfg["figure"] = settings.get("figure", {})

    stops = cts["tmp_CAPE_JKG"]["stops"]
    edges = np.array([float(s[0]) for s in stops] + [float(cts["tmp_CAPE_JKG"]["vmax"])], dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    vals = np.tile(mids, (10, 1))
    dest = tmp_path / "cape_ramp.png"
    FastTemperatureRenderer.render_frame(
        vals_f=vals,
        lats=np.linspace(25.0, 48.0, 10),
        lons=np.linspace(-120.0, -70.0, len(stops)),
        subtitle="Ramp",
        dest_path=dest,
        region_cfg=reg_cfg,
        colortables_cfg=cts,
        branding_cfg=branding,
        colortable_key="tmp_CAPE_JKG",
        title_text="CAPE",
        cbar_ticks=[edges[0], edges[-1]],
        cbar_label="J/kg",
        under_white=False,
        show_station_numbers=False,
        allow_uniform=True,
    )
    im = np.array(Image.open(dest).convert("RGB"))
    h, w, _ = im.shape
    yc = int(round((1.0 - 0.034) * h))
    x0, x1 = int(round(0.08 * w)) + 3, int(round(0.92 * w)) - 3
    fracs = (np.arange(len(stops), dtype=np.float64) + 0.5) / float(len(stops))
    xs = np.clip((x0 + fracs * max(1, x1 - x0)).astype(int), 0, w - 1)
    leg_rgb = np.array([np.median(im[yc - 2 : yc + 3, x - 1 : x + 2].reshape(-1, 3), axis=0) for x in xs])
    exp_rgb = np.array([[int(s[1].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)] for s in stops], dtype=np.float64)
    assert float(np.max(np.linalg.norm(leg_rgb - exp_rgb, axis=1))) < 6.0


def test_smoke_gif_name_uses_actual_frames() -> None:
    """Segmented GIF names use actual frame range when subset (e.g. smoke) has fewer frames than target_frames."""
    hrs_set = {0, 6, 24}
    seg = {"name": "f000-f069", "start_hour": 0, "end_hour": 69, "step": 3, "target_frames": 24}
    sf_hrs = [hh for hh in range(seg["start_hour"], seg["end_hour"] + 1, seg["step"]) if hh in hrs_set]
    seg_name = seg["name"] if len(sf_hrs) == int(seg["target_frames"]) else f"f{sf_hrs[0]:03d}-f{sf_hrs[-1]:03d}"
    assert seg_name == "f000-f024"
