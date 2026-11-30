#!/usr/bin/env python3
"""Prompt 2: HRRR Kickoff (f00..f18) on CONUS_hrrr with pyproj Lambert mapping and xarray verification."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import xarray as xr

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
from weather_pipeline.ingestion.cycle_resolver import CycleResolver, HOURLY_CYCLES
from weather_pipeline.ingestion.download_manager import DownloadManager
from weather_pipeline.processing.grib_reader import GribReader
from weather_pipeline.processing.unit_converter import UnitConverter
from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer
from weather_pipeline.visualization.contour_overlay import ContourOverlay
from weather_pipeline.outputs.gif_generator import GifGenerator

PROGRESS_PATH = PROJECT_ROOT / "data" / "review" / "progress.md"
_HRRR_CFG = load_config(PROJECT_ROOT / "config").models["hrrr"]
HOURS = CycleResolver.get_hours_for_model(_HRRR_CFG)


def make_subtitle(meta: Dict[str, Any], hour: int, cycle: str) -> str:
    init_dt = meta.get("analDate")
    valid_date = meta.get("validityDate")
    valid_time = meta.get("validityTime")
    init_str = f"{init_dt:%Hz %b %d %Y}" if isinstance(init_dt, datetime) else f"{cycle}z"
    if valid_date and valid_time is not None:
        valid_dt = datetime.strptime(f"{int(valid_date)}{int(valid_time):04d}", "%Y%m%d%H%M")
        valid_str = f"{valid_dt:%Hz %b %d %Y}"
    else:
        valid_str = init_str
    return f"Init: {init_str}   valid: {valid_str}   Forecast Hour: [{hour}]"


def check_xarray_vs_reader_2d(grib_path: Path) -> float:
    """Compare GribReader values vs xarray/cfgrib at 4 grid indices on 2D Lambert grid."""
    vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(grib_path, 1)
    ds = xr.open_dataset(grib_path, engine="cfgrib")
    vname = list(ds.data_vars)[0]
    da = ds[vname].values
    H, W = vals_gr.shape
    pts = [(H // 4, W // 4), (H // 2, W // 2), (3 * H // 4, W // 3), (H // 3, 2 * W // 3)]
    max_diff = max(abs(float(vals_gr[i, j]) - float(da[i, j])) for i, j in pts)
    ds.close()
    return max_diff


def append_progress(line: str) -> None:
    with PROGRESS_PATH.open("a") as f:
        f.write(line + "\n")


def main() -> None:
    t_start = time.perf_counter()
    settings = load_config(PROJECT_ROOT / "config")
    hrrr_cfg = settings.models["hrrr"]
    reg_name = hrrr_cfg.get("default_region", "CONUS_hrrr")
    reg = settings.regions[reg_name]
    branding = settings.branding

    source_mgr = SourceManager(
        primary=AWSS3Source(bucket_name=hrrr_cfg["sources"]["primary"]["bucket"]),
        fallback=NOAANOMADSSource(base_url=hrrr_cfg["sources"]["fallback"]["base_url"]),
    )
    idx_pattern = hrrr_cfg["file_patterns"]["index"]
    date_str, cycle_str, src_used = CycleResolver.find_latest_cycle(
        source_mgr=source_mgr,
        idx_pattern=idx_pattern,
        require_hour=max(HOURS) if HOURS else None,
        lookback_days=1,
        cycles=HOURLY_CYCLES,
        latency_minutes=int(hrrr_cfg.get("latency_minutes", 50)),
        model_cfg=hrrr_cfg,
    )
    print(f"Resolved HRRR cycle: {date_str}_{cycle_str}z from {src_used} (region={reg_name})")

    dm = DownloadManager(source_manager=source_mgr, raw_cache_dir=PROJECT_ROOT / "data" / "raw")

    base_queries = [
        {"var": "TMP", "level": "2 m above ground", "tag": "TMP"},
        {"var": "DPT", "level": "2 m above ground", "tag": "DPT"},
        {"var": "UGRD", "level": "10 m above ground", "tag": "UGRD"},
        {"var": "VGRD", "level": "10 m above ground", "tag": "VGRD"},
        {"var": "MSLMA", "level": "mean sea level", "tag": "MSLMA"},
        {"var": "PWAT", "level": "entire atmosphere (considered as a single layer)", "tag": "PWAT"},
    ]

    hour_paths: Dict[int, Dict[Tuple[str, str], Path]] = {}
    for h in HOURS:
        grib_rel = hrrr_cfg["file_patterns"]["grib"].format(date=date_str, cycle=cycle_str, hour=h)
        idx_rel = hrrr_cfg["file_patterns"]["index"].format(date=date_str, cycle=cycle_str, hour=h)
        qs = list(base_queries)
        if h >= 1:
            qs.append({"var": "APCP", "level": "surface", "ftime": f"{h-1}-{h} hour acc fcst", "tag": "APCP_1H"})
        hour_paths[h] = dm.download_hour_fields(
            model="hrrr", date=date_str, cycle=cycle_str, forecast_hour=h,
            relative_grib_path=grib_rel, relative_idx_path=idx_rel, queries=qs,
        )
        print(f"Downloaded/cached HRRR f{h:02d} ({len(hour_paths[h])} fields)")

    append_progress(f"\n## HRRR Kickoff ({date_str}_{cycle_str}z, {reg_name}, f000-f018)\n")
    append_progress("| Layer | PNGs | GIF & QC | xarray diff | Palette | Render s/frame |")
    append_progress("| :--- | :---: | :--- | :---: | :--- | :---: |")

    def run_hrrr_layer(
        layer_id: str,
        hours_list: List[int],
        title_text: str,
        ck: str,
        cbar_ticks: List[float],
        cbar_label: str,
        under_white: bool,
        compute_fn,
        val_check_key: Tuple[str, str],
        show_nums: bool = False,
    ):
        sdir = PROJECT_ROOT / "data" / "output" / "hrrr" / layer_id / reg_name / "single" / f"{date_str}_{cycle_str}z"
        gpath = PROJECT_ROOT / "data" / "output" / "hrrr" / layer_id / reg_name / "gif" / f"{date_str}_{cycle_str}z" / f"{layer_id}_f{hours_list[0]:03d}-f{hours_list[-1]:03d}.gif"
        sdir.mkdir(parents=True, exist_ok=True)
        diff_val = check_xarray_vs_reader_2d(hour_paths[6][val_check_key])

        frames = []
        times = []
        for h in hours_list:
            vals, lats, lons, meta, vec_im = compute_fn(h)
            dest = sdir / f"f{h:03d}.png"
            _, m = FastTemperatureRenderer.render_frame(
                vals_f=vals, lats=lats, lons=lons,
                subtitle=make_subtitle(meta, h, cycle_str), dest_path=dest,
                region_cfg=reg, colortables_cfg=settings.colortables, branding_cfg=branding,
                model_id="hrrr", model_display="HRRR 3km", colortable_key=ck,
                title_text=title_text, cbar_ticks=cbar_ticks, cbar_label=cbar_label,
                under_white=under_white, vector_overlay_im=vec_im,
                show_station_numbers=show_nums, grid_proj=meta.get("grid_proj"),
            )
            frames.append(dest)
            times.append(m["render_s"])

        GifGenerator.create_gif(frames, gpath, colortables_cfg=settings.colortables, colortable_key=ck, target_width=1400)
        qc_res = "PASS"
        try:
            GifGenerator.validate_gif(gpath, frames, pass_mean_threshold=4.0, pass_cb_threshold=6.0)
        except Exception as e:
            qc_res = f"WARN ({e})"

        avg_s = float(np.mean(times))
        gif_mb = gpath.stat().st_size / 1048576.0
        row = f"| `{layer_id}` | {len(frames)} | {gif_mb:.2f} MB ({qc_res}) | {diff_val:.6f} | `{ck}` | {avg_s:.2f}s |"
        append_progress(row)
        print(row)

    # 1. HRRR 2m Temperature
    def fn_tmp(h):
        k, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", "2 m above ground")], 1)
        return UnitConverter.kelvin_to_fahrenheit(k), lats, lons, meta, None

    run_hrrr_layer("temperature_2m", HOURS, "HRRR 3km 2M TEMPERATURE [°F]", "temperature",
                   list(range(-30, 121, 10)), "°F", False, fn_tmp, ("TMP", "2 m above ground"), show_nums=True)

    # 2. HRRR 2m Dew Point
    def fn_dpt(h):
        k, lats, lons, meta = GribReader.read_message(hour_paths[h][("DPT", "2 m above ground")], 1)
        return UnitConverter.kelvin_to_fahrenheit(k), lats, lons, meta, None

    run_hrrr_layer("dewpoint_2m", HOURS, "HRRR 3km 2M DEW POINT [°F]", "dewpoint_pivotal_sampled",
                   list(range(-20, 81, 10)), "°F", False, fn_dpt, ("DPT", "2 m above ground"), show_nums=True)

    # 3. HRRR 10m Wind + MSLMA
    def fn_wind(h):
        u, lats, lons, meta = GribReader.read_message(hour_paths[h][("UGRD", "10 m above ground")], 1)
        v, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", "10 m above ground")], 1)
        mslp, _, _, _ = GribReader.read_message(hour_paths[h][("MSLMA", "mean sea level")], 1)
        vec = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, mslp_values=mslp, u_wind=u, v_wind=v,
                                                 draw_hl=True, barb_step=50, smooth_sigma=6.0, grid_proj=meta.get("grid_proj"))
        return np.sqrt(u**2 + v**2) * 1.94384, lats, lons, meta, vec

    run_hrrr_layer("wind_10m_mslp", HOURS, "HRRR 3km MSLP [mb] & 10M WIND [kt]", "wind_10m_pivotal",
                   list(range(10, 61, 5)), "kt", True, fn_wind, ("UGRD", "10 m above ground"))

    # 4. HRRR 1-h Precipitation (f01..f18)
    def fn_qpf1h(h):
        ap, lats, lons, meta = GribReader.read_message(hour_paths[h][("APCP", "surface")], 1)
        return np.clip(ap / 25.4, 0, None), lats, lons, meta, None

    run_hrrr_layer("precip_1h", HOURS[1:], "HRRR 3km 1-H PRECIPITATION [in]", "qpf_pivotal",
                   [0.01, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0], "in", True,
                   fn_qpf1h, ("APCP", "surface"))

    # 5. HRRR PWAT
    def fn_pwat(h):
        pw, lats, lons, meta = GribReader.read_message(hour_paths[h][("PWAT", "entire atmosphere (considered as a single layer)")], 1)
        mslp, _, _, _ = GribReader.read_message(hour_paths[h][("MSLMA", "mean sea level")], 1)
        vec = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, mslp_values=mslp, smooth_sigma=6.0)
        return pw / 25.4, lats, lons, meta, vec

    run_hrrr_layer("pwat", HOURS, "HRRR 3km PRECIPITABLE WATER [in] & MSLP [mb]", "pwat_pivotal",
                   [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], "in", False,
                   fn_pwat, ("PWAT", "entire atmosphere (considered as a single layer)"))

    append_progress("| `reflectivity` | Skipped | None | — | — | No Pivotal HRRR reflectivity screenshot uploaded |")
    total_s = time.perf_counter() - t_start
    print(f"HRRR Kickoff complete in {total_s:.1f}s")


if __name__ == "__main__":
    main()
