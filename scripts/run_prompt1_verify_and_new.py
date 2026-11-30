#!/usr/bin/env python3
"""Prompt 1: Verify/fix yesterday's 11 layers, apply larger H/L + Gaussian isobars, add QPF windows & Heat Index."""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import xarray as xr
import yaml
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("XDG_DATA_HOME", str(PROJECT_ROOT / ".local-share"))
os.environ.setdefault("CARTOPY_DATA_DIR", str(PROJECT_ROOT / ".local-share" / "cartopy"))

from weather_pipeline.core.config import load_config
from weather_pipeline.sources.aws_s3 import AWSS3Source
from weather_pipeline.sources.noaa_nomads import NOAANOMADSSource
from weather_pipeline.sources.fallback import SourceManager
from weather_pipeline.ingestion.download_manager import DownloadManager
from weather_pipeline.processing.grib_reader import GribReader
from weather_pipeline.processing.unit_converter import UnitConverter
from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer
from weather_pipeline.visualization.contour_overlay import ContourOverlay
from weather_pipeline.outputs.gif_generator import GifGenerator

from weather_pipeline.core.config import load_config as _load_cfg
from weather_pipeline.ingestion.cycle_resolver import CycleResolver as _CR

DATE = "20261126"
CYCLE = "06"
HOURS = _CR.get_hours_for_model(_load_cfg(PROJECT_ROOT / "config").models["gfs"], cycle=CYCLE)
PROGRESS_PATH = PROJECT_ROOT / "data" / "review" / "progress.md"


def apcp_total_ftime(h: int) -> str:
    if h >= 24 and h % 24 == 0:
        return f"0-{h // 24} day acc fcst"
    return f"0-{h} hour acc fcst"


def make_subtitle(meta: Dict[str, Any], hour: int) -> str:
    init_dt = meta.get("analDate")
    valid_date = meta.get("validityDate")
    valid_time = meta.get("validityTime")
    init_str = f"{init_dt:%Hz %b %d %Y}" if isinstance(init_dt, datetime) else f"{CYCLE}z Nov 26 2026"
    if valid_date and valid_time is not None:
        valid_dt = datetime.strptime(f"{int(valid_date)}{int(valid_time):04d}", "%Y%m%d%H%M")
        valid_str = f"{valid_dt:%Hz %b %d %Y}"
    else:
        valid_str = init_str
    return f"Init: {init_str}   valid: {valid_str}   Forecast Hour: [{hour}]"


def check_xarray_vs_reader(grib_path: Path, lat_bounds, lon_bounds) -> float:
    vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(grib_path, 1, lat_bounds=lat_bounds, lon_bounds=lon_bounds)
    ds = xr.open_dataset(grib_path, engine="cfgrib")
    vname = list(ds.data_vars)[0]
    da = ds[vname]
    lat_1d = lats_gr[:, 0] if lats_gr.ndim == 2 else lats_gr
    lon_1d = lons_gr[0, :] if lons_gr.ndim == 2 else lons_gr
    test_pts = [(40.0, -100.0), (35.0, -90.0), (45.0, -115.0), (30.0, -82.0)]
    max_diff = 0.0
    for tlat, tlon in test_pts:
        i = int(np.argmin(np.abs(lat_1d - tlat)))
        j = int(np.argmin(np.abs(lon_1d - tlon)))
        v_gr = float(vals_gr[i, j])
        xr_lon = tlon % 360.0 if float(da.longitude.min()) >= 0 else tlon
        v_xr = float(da.sel(latitude=lat_1d[i], longitude=xr_lon, method="nearest").values)
        max_diff = max(max_diff, abs(v_gr - v_xr))
    ds.close()
    return max_diff


def compute_palette_metrics(sample_png: Path, colortables_cfg: Dict[str, Any], colortable_key: str) -> Tuple[float, float, float]:
    """Return (bar_vs_table_mean, map_vs_bar_mean, map_vs_bar_median)."""
    cfg = colortables_cfg[colortable_key]
    rgbs = []
    if "stops" in cfg and cfg["stops"]:
        # Interpolate 256 levels across stops for continuous colortables
        stops = sorted(cfg["stops"], key=lambda s: float(s[0]))
        vals = np.array([float(s[0]) for s in stops])
        cols = np.array([[int(s[1].lstrip("#")[i:i+2], 16) for i in (0, 2, 4)] for s in stops], dtype=np.float32)
        grid = np.linspace(vals[0], vals[-1], 256)
        r = np.interp(grid, vals, cols[:, 0])
        g = np.interp(grid, vals, cols[:, 1])
        b = np.interp(grid, vals, cols[:, 2])
        pal = np.stack([r, g, b], axis=1)
    else:
        for h in cfg.get("colors", []):
            h = h.lstrip("#")
            rgbs.append([int(h[i:i+2], 16) for i in (0, 2, 4)])
        pal = np.array(rgbs, dtype=np.float32)

    im = np.array(Image.open(sample_png).convert("RGB"), dtype=np.float32)
    H, W, _ = im.shape
    # Sample interior of colorbar strip (avoiding top/bottom black border)
    cb_strip = im[int(H * 0.957):int(H * 0.962), int(W * 0.12):int(W * 0.88)].reshape(-1, 3)
    cb_dists = np.min(np.linalg.norm(cb_strip[:, None, :] - pal[None, :, :], axis=-1), axis=-1)
    bar_vs_tbl = float(np.mean(cb_dists))

    # Map interior excluding black lines/text and pure white
    mp = im[int(H * 0.12):int(H * 0.88), int(W * 0.10):int(W * 0.90)].reshape(-1, 3)
    mask = ~((mp.max(axis=1) < 80) | (mp.min(axis=1) > 250))
    mp_f = mp[mask]
    if len(mp_f) > 0:
        mp_dists = np.min(np.linalg.norm(mp_f[::5, None, :] - pal[None, :, :], axis=-1), axis=-1)
        m_mean, m_med = float(np.mean(mp_dists)), float(np.median(mp_dists))
    else:
        m_mean, m_med = 0.0, 0.0
    return bar_vs_tbl, m_mean, m_med


def compute_nws_heat_index_f(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """NWS Rothfusz Heat Index (°F); returns temp_f where T < 80°F or HI < T."""
    t = np.asarray(temp_f, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)

    hi_simple = 0.5 * (t + 61.0 + ((t - 68.0) * 1.2) + (rh * 0.094))
    avg_hi = 0.5 * (hi_simple + t)

    hi_full = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 0.00683783 * (t ** 2)
        - 0.05481717 * (rh ** 2)
        + 0.00122874 * (t ** 2) * rh
        + 0.00085282 * t * (rh ** 2)
        - 0.00000199 * (t ** 2) * (rh ** 2)
    )

    # Low-RH adjustment: RH < 13% and 80 <= T <= 112
    low_rh = (rh < 13.0) & (t >= 80.0) & (t <= 112.0)
    adj_low = ((13.0 - rh) / 4.0) * np.sqrt(np.maximum(0.0, (17.0 - np.abs(t - 95.0)) / 17.0))
    hi_full = np.where(low_rh, hi_full - adj_low, hi_full)

    # High-RH adjustment: RH > 85% and 80 <= T <= 87
    high_rh = (rh > 85.0) & (t >= 80.0) & (t <= 87.0)
    adj_high = ((rh - 85.0) / 10.0) * ((87.0 - t) / 5.0)
    hi_full = np.where(high_rh, hi_full + adj_high, hi_full)

    # Apply Rothfusz when avg_hi >= 80 and t >= 80, else simple where t >= 80; below 80°F return air temp
    hi_80 = np.where(avg_hi >= 80.0, hi_full, hi_simple)
    hi = np.where(t >= 80.0, np.maximum(t, hi_80), t)
    return hi


def main():
    settings = load_config(PROJECT_ROOT / "config")
    reg = settings.regions["CONUS_mercator"]
    branding = settings.branding
    bounds = reg["bounds"]
    pad = 25.0
    lat_b = (max(-90.0, bounds["lat_min"] - pad), min(90.0, bounds["lat_max"] + pad))
    lon_b = (bounds["lon_min"] - pad, bounds["lon_max"] + pad)

    gfs_cfg = settings.models["gfs"]
    source_mgr = SourceManager(
        primary=AWSS3Source(bucket_name="noaa-gfs-bdp-pds"),
        fallback=NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"),
    )
    dm = DownloadManager(source_manager=source_mgr, raw_cache_dir=PROJECT_ROOT / "data" / "raw")

    # Download exact 0-h APCP_TOTAL (using proper day/hour label) + RH 2m for f000..f048 + f120 APCP_TOTAL
    print("=== Downloading exact APCP_TOTAL and RH 2m fields ===")
    apcp_total_paths: Dict[int, Path] = {}
    rh2m_paths: Dict[int, Path] = {}

    for h in HOURS:
        grib_rel = gfs_cfg["file_patterns"]["grib"].format(date=DATE, cycle=CYCLE, hour=h)
        idx_rel = gfs_cfg["file_patterns"]["index"].format(date=DATE, cycle=CYCLE, hour=h)
        qs = [{"var": "RH", "level": "2 m above ground", "tag": "RH"}]
        if h > 0:
            qs.append({"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(h), "tag": "APCP_TOTAL"})
        res = dm.download_hour_fields(
            model="gfs", date=DATE, cycle=CYCLE, forecast_hour=h,
            relative_grib_path=grib_rel, relative_idx_path=idx_rel, queries=qs,
        )
        rh2m_paths[h] = res[("RH", "2 m above ground")]
        if h > 0:
            apcp_total_paths[h] = res[("APCP", "surface")]

    # f120 APCP_TOTAL
    grib_120 = gfs_cfg["file_patterns"]["grib"].format(date=DATE, cycle=CYCLE, hour=120)
    idx_120 = gfs_cfg["file_patterns"]["index"].format(date=DATE, cycle=CYCLE, hour=120)
    res_120 = dm.download_hour_fields(
        model="gfs", date=DATE, cycle=CYCLE, forecast_hour=120,
        relative_grib_path=grib_120, relative_idx_path=idx_120,
        queries=[{"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(120), "tag": "APCP_TOTAL"}],
    )
    apcp_total_paths[120] = res_120[("APCP", "surface")]
    print("Downloads complete.")

    def raw_path(h: int, var_tag: str, level_tok: str) -> Path:
        return PROJECT_ROOT / "data" / "raw" / "gfs" / DATE / f"{CYCLE}z" / f"gfs_{DATE}_{CYCLE}z_f{h:03d}_{var_tag}_{level_tok}.grib2"

    # Initialize clean progress.md
    PROGRESS_PATH.write_text(
        "# Prompt 1 Verification & Layer Build Report (20261126_06z, CONUS_mercator)\n\n"
        "| Layer | PNGs | GIF & QC | xarray diff | Palette Source | Bar vs Tbl | Map vs Bar (mean / med) |\n"
        "| :--- | :---: | :--- | :---: | :--- | :---: | :---: |\n"
    )

    def record_row(layer_id: str, frames: List[Path], gif_path: Optional[Path], qc_res: str,
                   diff_str: str, ck: str, sample_frame: Path):
        bar_tbl, m_mean, m_med = compute_palette_metrics(sample_frame, settings.colortables, ck)
        gif_str = f"{gif_path.stat().st_size / 1048576:.2f} MB ({qc_res})" if gif_path and gif_path.exists() else f"None ({qc_res})"
        line = f"| `{layer_id}` | {len(frames)} | {gif_str} | {diff_str} | `{ck}` | {bar_tbl:.2f} | {m_mean:.2f} / {m_med:.2f} |"
        with PROGRESS_PATH.open("a") as f:
            f.write(line + "\n")
        print(line)

    def render_and_gif(layer_id: str, hours_list: List[int], title_text: str, ck: str,
                       cbar_ticks: List[float], cbar_label: str, under_white: bool,
                       compute_fn, val_check_path: Optional[Path], allow_uniform_f000: bool = False):
        single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / layer_id / "CONUS_mercator" / "single" / f"{DATE}_{CYCLE}z"
        gif_path = PROJECT_ROOT / "data" / "output" / "gfs" / layer_id / "CONUS_mercator" / "gif" / f"{DATE}_{CYCLE}z" / f"{layer_id}_f{hours_list[0]:03d}-f{hours_list[-1]:03d}.gif"
        single_dir.mkdir(parents=True, exist_ok=True)
        diff_str = "N/A (derived)"
        if val_check_path and val_check_path.exists():
            diff_str = f"{check_xarray_vs_reader(val_check_path, lat_b, lon_b):.6f}"
        frames = []
        for h in hours_list:
            vals, lats, lons, meta, vec_im = compute_fn(h)
            dest = single_dir / f"f{h:03d}.png"
            FastTemperatureRenderer.render_frame(
                vals_f=vals, lats=lats, lons=lons, subtitle=make_subtitle(meta, h), dest_path=dest,
                region_cfg=reg, colortables_cfg=settings.colortables, branding_cfg=branding,
                model_id="gfs", model_display="GFS 0.25°", colortable_key=ck,
                title_text=title_text, cbar_ticks=cbar_ticks, cbar_label=cbar_label,
                under_white=under_white, vector_overlay_im=vec_im,
                show_station_numbers=False, allow_uniform=(allow_uniform_f000 and h == 0),
            )
            frames.append(dest)
        qc_res = "N/A"
        if len(frames) > 1:
            GifGenerator.create_gif(frames, gif_path, colortables_cfg=settings.colortables, colortable_key=ck, target_width=1400)
            try:
                GifGenerator.validate_gif(gif_path, frames, pass_mean_threshold=4.0, pass_cb_threshold=6.0)
                qc_res = "PASS"
            except Exception as e:
                qc_res = f"FAIL ({e})"
        else:
            gif_path = None
        sample_f = frames[min(8, len(frames) - 1)]
        record_row(layer_id, frames, gif_path, qc_res, diff_str, ck, sample_f)
        return frames

    # 1A. Re-render wind_10m_mslp with larger H/L + Gaussian smoothed isobars + fixed GIF
    def fn_wind10m(h):
        u, lats, lons, meta = GribReader.read_message(raw_path(h, "UGRD", "10_m_above_ground"), 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(raw_path(h, "VGRD", "10_m_above_ground"), 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(raw_path(h, "PRMSL", "mean_sea_level"), 1, lat_b, lon_b)
        vec = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, mslp_values=mslp, u_wind=u, v_wind=v, draw_hl=True, barb_step=12)
        return np.sqrt(u**2 + v**2) * 1.94384, lats, lons, meta, vec

    render_and_gif("wind_10m_mslp", HOURS, "GFS 0.25° MSLP [mb] & 10M WIND [kt]", "wind_10m_pivotal",
                   list(range(10, 61, 5)), "kt", True, fn_wind10m, raw_path(6, "UGRD", "10_m_above_ground"))

    # Create 2x Great Lakes crop of wind_10m_mslp f024
    w24 = Image.open(PROJECT_ROOT / "data/output/gfs/wind_10m_mslp/CONUS_mercator/single/20261126_06z/f024.png")
    W, H = w24.size
    crop_box = (int(W * 0.48), int(H * 0.22), int(W * 0.78), int(H * 0.56))
    gl_crop = w24.crop(crop_box)
    gl_2x = gl_crop.resize((gl_crop.width * 2, gl_crop.height * 2), Image.Resampling.LANCZOS)
    gl_2x.save(PROJECT_ROOT / "data/review/wind_10m_great_lakes_2x.png")

    # 1B. Verify existing RH & Cloud Cover layers (already passed QC, just record metrics)
    for lid, ck, vfile in [
        ("rh_850mb", "client_rh_850", raw_path(6, "RH", "850_mb")),
        ("rh_700mb", "client_rh_850", raw_path(6, "RH", "700_mb")),
        ("rh_500mb", "client_rh_850", raw_path(6, "RH", "500_mb")),
        ("rh_700_300_mean", "client_rh_850", None),
        ("cloud_cover_total", "client_cloud_cover", raw_path(6, "TCDC", "entire_atmosphere")),
    ]:
        sdir = PROJECT_ROOT / "data/output/gfs" / lid / "CONUS_mercator/single/20261126_06z"
        frames = sorted(sdir.glob("f*.png"))
        gpath = PROJECT_ROOT / "data/output/gfs" / lid / "CONUS_mercator/gif/20261126_06z" / f"{lid}_f000-f048.gif"
        GifGenerator.validate_gif(gpath, frames, pass_mean_threshold=4.0, pass_cb_threshold=6.0)
        diff_s = f"{check_xarray_vs_reader(vfile, lat_b, lon_b):.6f}" if vfile else "N/A (derived)"
        record_row(lid, frames, gpath, "PASS", diff_s, ck, sdir / "f024.png")

    # 1C. Re-generate GIFs for wind_200mb, wind_300mb (with fixed GIF palette) and re-render pwat (Gaussian isobars)
    for lvl in [200, 300]:
        lid = f"wind_{lvl}mb"
        sdir = PROJECT_ROOT / "data/output/gfs" / lid / "CONUS_mercator/single/20261126_06z"
        frames = sorted(sdir.glob("f*.png"))
        gpath = PROJECT_ROOT / "data/output/gfs" / lid / "CONUS_mercator/gif/20261126_06z" / f"{lid}_f000-f048.gif"
        GifGenerator.create_gif(frames, gpath, colortables_cfg=settings.colortables, colortable_key="wind_upper_pivotal", target_width=1400)
        GifGenerator.validate_gif(gpath, frames, pass_mean_threshold=4.0, pass_cb_threshold=6.0)
        diff_s = f"{check_xarray_vs_reader(raw_path(6, 'UGRD', f'{lvl}_mb'), lat_b, lon_b):.6f}"
        record_row(lid, frames, gpath, "PASS", diff_s, "wind_upper_pivotal", sdir / "f024.png")

    def fn_pwat(h):
        pw, lats, lons, meta = GribReader.read_message(raw_path(h, "PWAT", "entire_atmosphere_considered_as_a_single_layer"), 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(raw_path(h, "PRMSL", "mean_sea_level"), 1, lat_b, lon_b)
        vec = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, mslp_values=mslp)
        return pw / 25.4, lats, lons, meta, vec

    render_and_gif("pwat", HOURS, "GFS 0.25° PRECIPITABLE WATER [in] & MSLP [mb]", "pwat_pivotal",
                   [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], "in", False,
                   fn_pwat, raw_path(6, "PWAT", "entire_atmosphere_considered_as_a_single_layer"))

    # 1D + Item 4: True cumulative precip_total and QPF windows (3h, 6h, 12h, 24h, 48h, 120h)
    qpf_ticks = [0.01, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0]

    def read_apcp_total_in(h):
        if h == 0:
            u, lats, lons, meta = GribReader.read_message(raw_path(0, "PRMSL", "mean_sea_level"), 1, lat_b, lon_b)
            return np.zeros_like(u), lats, lons, meta
        ap, lats, lons, meta = GribReader.read_message(apcp_total_paths[h], 1, lat_b, lon_b)
        return np.clip(ap / 25.4, 0, None), lats, lons, meta

    render_and_gif("precip_total", HOURS, "GFS 0.25° TOTAL PRECIPITATION [in]", "qpf_pivotal",
                   qpf_ticks, "in", True, lambda h: (*read_apcp_total_in(h), None),
                   apcp_total_paths[24], allow_uniform_f000=True)

    for w in [3, 6, 12, 24, 48]:
        lid = f"precip_{w}h"
        hrs_w = [h for h in HOURS if h >= w]
        def make_qpf_w(win):
            def fn(h):
                cur, lats, lons, meta = read_apcp_total_in(h)
                if h == win:
                    return cur, lats, lons, meta, None
                prev, _, _, _ = read_apcp_total_in(h - win)
                return np.clip(cur - prev, 0, None), lats, lons, meta, None
            return fn
        render_and_gif(lid, hrs_w, f"GFS 0.25° {w}-H PRECIPITATION [in]", "qpf_pivotal",
                       qpf_ticks, "in", True, make_qpf_w(w), None)

    # 120-h QPF (f120 only)
    def fn_120(h):
        cur, lats, lons, meta = read_apcp_total_in(120)
        return cur, lats, lons, meta, None

    render_and_gif("precip_120h", [120], "GFS 0.25° 120-H PRECIPITATION [in]", "qpf_pivotal",
                   qpf_ticks, "in", True, fn_120, apcp_total_paths[120])

    # Item 5: Heat Index (f000..f048)
    def fn_heat_index(h):
        t_k, lats, lons, meta = GribReader.read_message(raw_path(h, "TMP", "2_m_above_ground"), 1, lat_b, lon_b)
        rh, _, _, _ = GribReader.read_message(rh2m_paths[h], 1, lat_b, lon_b)
        t_f = UnitConverter.kelvin_to_fahrenheit(t_k)
        hi_f = compute_nws_heat_index_f(t_f, rh)
        return hi_f, lats, lons, meta, None

    render_and_gif("heat_index", HOURS, "GFS 0.25° 2M HEAT INDEX [°F]", "temperature",
                   list(range(-30, 121, 10)), "°F", False, fn_heat_index, rh2m_paths[24])

    # Item 6: Regenerate contact sheet today_layers_f000.png with all built layers
    print("=== Regenerating contact sheet ===")
    sample_layers = [
        ("temperature_2m", "f024"), ("dewpoint_2m", "f024"), ("heat_index", "f024"),
        ("wind_10m_mslp", "f024"), ("rh_850mb", "f024"), ("rh_700mb", "f024"),
        ("rh_500mb", "f024"), ("rh_700_300_mean", "f024"), ("cloud_cover_total", "f024"),
        ("wind_200mb", "f024"), ("wind_300mb", "f024"), ("pwat", "f024"),
        ("precip_total", "f024"), ("precip_3h", "f024"), ("precip_6h", "f024"),
        ("precip_12h", "f024"), ("precip_24h", "f024"), ("precip_48h", "f048"),
        ("precip_120h", "f120"),
    ]
    thumbs = []
    tw, th = 700, 480
    for lid, ftag in sample_layers:
        p = PROJECT_ROOT / "data/output/gfs" / lid / "CONUS_mercator/single/20261126_06z" / f"{ftag}.png"
        if p.exists():
            im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, 260, 26], fill=(20, 20, 20))
            d.text((8, 6), f"{lid} ({ftag})", fill=(255, 255, 255))
            thumbs.append(im)
    cols = 4
    rows = (len(thumbs) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (245, 245, 245))
    for idx, im in enumerate(thumbs):
        r, c = divmod(idx, cols)
        sheet.paste(im, (c * tw, r * th))
    sheet.save(PROJECT_ROOT / "data/review/today_layers_f000.png")
    print(f"Contact sheet saved with {len(thumbs)} layers.")


if __name__ == "__main__":
    main()
