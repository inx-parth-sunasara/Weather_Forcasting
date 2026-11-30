#!/usr/bin/env python3
"""Build f000..f048 (17 frames) + GIF + QC for today's GFS layers on CONUS_mercator."""

from __future__ import annotations

import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

import numpy as np
import xarray as xr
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

QUERIES_COMMON = [
    ("PRMSL", "mean sea level"),
    ("UGRD", "10 m above ground"),
    ("VGRD", "10 m above ground"),
    ("RH", "850 mb"),
    ("RH", "700 mb"),
    ("RH", "500 mb"),
    ("RH", "400 mb"),
    ("RH", "300 mb"),
    ("TCDC", "entire atmosphere"),
    ("UGRD", "200 mb"),
    ("VGRD", "200 mb"),
    ("HGT", "200 mb"),
    ("UGRD", "300 mb"),
    ("VGRD", "300 mb"),
    ("HGT", "300 mb"),
    ("PWAT", "entire atmosphere (considered as a single layer)"),
    ("TMP", "2 m above ground"),
    ("DPT", "2 m above ground"),
]


def download_all_fields() -> Dict[int, Dict[Tuple[str, str], Path]]:
    settings = load_config(PROJECT_ROOT / "config")
    gfs_cfg = settings.models["gfs"]
    source_mgr = SourceManager(
        primary=AWSS3Source(bucket_name="noaa-gfs-bdp-pds"),
        fallback=NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod"),
    )
    dm = DownloadManager(source_manager=source_mgr, raw_cache_dir=PROJECT_ROOT / "data" / "raw")

    hour_paths: Dict[int, Dict[Tuple[str, str], Path]] = {}
    for h in HOURS:
        grib_rel = gfs_cfg["file_patterns"]["grib"].format(date=DATE, cycle=CYCLE, hour=h)
        idx_rel = gfs_cfg["file_patterns"]["index"].format(date=DATE, cycle=CYCLE, hour=h)
        q_dicts = [{"var": var, "level": lvl, "tag": var} for var, lvl in QUERIES_COMMON]
        if h > 0:
            q_dicts.append({"var": "APCP", "level": "surface", "tag": "APCP", "ftime_contains": f"0-{h} hour acc fcst"})
        hour_paths[h] = dm.download_hour_fields(
            model="gfs", date=DATE, cycle=CYCLE, forecast_hour=h,
            relative_grib_path=grib_rel, relative_idx_path=idx_rel,
            queries=q_dicts,
        )
        print(f"Downloaded/cached f{h:03d} ({len(hour_paths[h])} fields)")
    return hour_paths


def check_xarray_vs_reader(grib_path: Path, lat_bounds, lon_bounds) -> float:
    """Compare GribReader values vs xarray/cfgrib at 4 test points; return max abs diff."""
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
        # xarray lon might be 0..360
        xr_lon = tlon % 360.0 if float(da.longitude.min()) >= 0 else tlon
        v_xr = float(da.sel(latitude=lat_1d[i], longitude=xr_lon, method="nearest").values)
        max_diff = max(max_diff, abs(v_gr - v_xr))
    ds.close()
    return max_diff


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


def append_progress(md_line: str) -> None:
    p = PROJECT_ROOT / "data" / "review" / "progress.md"
    if not p.exists():
        p.write_text("# Today's Layer Build Progress (20261126_06z, CONUS_mercator, f000-f048)\n\n"
                     "| Layer | Status | Palette Source | Bar Range | Value Check (xarray diff) | Render s/frame | GIF Size | QC |\n"
                     "| :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: |\n")
    with p.open("a") as f:
        f.write(md_line + "\n")


def main():
    settings = load_config(PROJECT_ROOT / "config")
    reg = settings.regions["CONUS_mercator"]
    branding = settings.branding
    bounds = reg["bounds"]
    pad = 25.0
    lat_b = (max(-90.0, bounds["lat_min"] - pad), min(90.0, bounds["lat_max"] + pad))
    lon_b = (bounds["lon_min"] - pad, bounds["lon_max"] + pad)

    print("=== Step 1: Downloading/Verifying GRIB fields for f000..f048 ===")
    hour_paths = download_all_fields()

    built_f000: List[Tuple[str, Path]] = []

    def run_layer(
        layer_id: str,
        title_text: str,
        colortable_key: str,
        cbar_ticks: List[float],
        cbar_label: str,
        under_white: bool,
        compute_fn,
        val_check_key: Optional[Tuple[str, str]] = None,
        allow_uniform_f000: bool = False,
        qc_mean_thresh: float = 4.0,
    ):
        print(f"\n=== Building {layer_id} ===")
        single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / layer_id / "CONUS_mercator" / "single" / f"{DATE}_{CYCLE}z"
        gif_path = PROJECT_ROOT / "data" / "output" / "gfs" / layer_id / "CONUS_mercator" / "gif" / f"{DATE}_{CYCLE}z" / f"{layer_id}_f000-f048.gif"
        single_dir.mkdir(parents=True, exist_ok=True)

        diff_str = "N/A (derived)"
        if val_check_key and val_check_key in hour_paths[6]:
            try:
                d = check_xarray_vs_reader(hour_paths[6][val_check_key], lat_b, lon_b)
                diff_str = f"{d:.6f}"
            except Exception as e:
                diff_str = f"err:{e}"

        frames: List[Path] = []
        render_times: List[float] = []
        for h in HOURS:
            vals, lats, lons, meta, vec_im = compute_fn(h, hour_paths[h])
            dest_png = single_dir / f"f{h:03d}.png"
            sub = make_subtitle(meta, h)
            _, metrics = FastTemperatureRenderer.render_frame(
                vals_f=vals, lats=lats, lons=lons, subtitle=sub, dest_path=dest_png,
                region_cfg=reg, colortables_cfg=settings.colortables, branding_cfg=branding,
                model_id="gfs", model_display="GFS 0.25°", colortable_key=colortable_key,
                title_text=title_text, cbar_ticks=cbar_ticks, cbar_label=cbar_label,
                under_white=under_white, vector_overlay_im=vec_im,
                show_station_numbers=False, allow_uniform=(allow_uniform_f000 and h == 0),
            )
            frames.append(dest_png)
            render_times.append(metrics["render_s"])

        avg_ren = float(np.mean(render_times))
        GifGenerator.create_gif(
            frame_paths=frames, dest_path=gif_path, colortables_cfg=settings.colortables,
            colortable_key=colortable_key, target_width=1400,
        )
        gif_mb = gif_path.stat().st_size / (1024.0 * 1024.0)
        qc_res = "PASS"
        try:
            GifGenerator.validate_gif(gif_path, frames, pass_mean_threshold=qc_mean_thresh, pass_cb_threshold=6.0)
        except Exception as e:
            qc_res = f"WARN ({e})"

        built_f000.append((layer_id, frames[0]))
        append_progress(f"| `{layer_id}` | Built (17f) | `{colortable_key}` | {cbar_ticks[0]}..{cbar_ticks[-1]} {cbar_label} | {diff_str} | {avg_ren:.2f}s | {gif_mb:.2f} MB | {qc_res} |")
        print(f"Finished {layer_id}: avg_ren={avg_ren:.2f}s, GIF={gif_mb:.2f} MB, QC={qc_res}")

    # 1. MSLP + 10 m Wind
    def compute_wind10m(h, paths):
        u, lats, lons, meta = GribReader.read_message(paths[("UGRD", "10 m above ground")], 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(paths[("VGRD", "10 m above ground")], 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(paths[("PRMSL", "mean sea level")], 1, lat_b, lon_b)
        spd_kt = np.sqrt(u**2 + v**2) * 1.94384
        vec_im = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, mslp_values=mslp, u_wind=u, v_wind=v, draw_hl=True, barb_step=12)
        return spd_kt, lats, lons, meta, vec_im

    run_layer("wind_10m_mslp", "GFS 0.25° MSLP [mb] & 10M WIND [kt]", "wind_10m_pivotal",
              list(range(10, 61, 5)), "kt", True, compute_wind10m, ("UGRD", "10 m above ground"))

    # 2. 10 m Wind Gust -> SKIP
    append_progress("| `wind_10m_gust` | Skipped | None | — | — | — | — | Locked on Pivotal Plus (no colorbar SS) |")

    # 3. Client-palette layers: 850, 700, 500 mb RH, 700-300 mb mean RH, Total Cloud Cover
    for lvl in [850, 700, 500]:
        def make_rh_fn(lv):
            def fn(h, paths):
                rh, lats, lons, meta = GribReader.read_message(paths[("RH", f"{lv} mb")], 1, lat_b, lon_b)
                return np.clip(rh, 0, 100), lats, lons, meta, None
            return fn
        run_layer(f"rh_{lvl}mb", f"GFS 0.25° {lvl} MB RELATIVE HUMIDITY [%]", "client_rh_850",
                  list(range(0, 101, 10)), "%", False, make_rh_fn(lvl), ("RH", f"{lvl} mb"))

    def compute_rh_mean(h, paths):
        r700, lats, lons, meta = GribReader.read_message(paths[("RH", "700 mb")], 1, lat_b, lon_b)
        r500, _, _, _ = GribReader.read_message(paths[("RH", "500 mb")], 1, lat_b, lon_b)
        r400, _, _, _ = GribReader.read_message(paths[("RH", "400 mb")], 1, lat_b, lon_b)
        r300, _, _, _ = GribReader.read_message(paths[("RH", "300 mb")], 1, lat_b, lon_b)
        return np.clip((r700 + r500 + r400 + r300) / 4.0, 0, 100), lats, lons, meta, None

    run_layer("rh_700_300_mean", "GFS 0.25° 700-300 MB MEAN RH [%]", "client_rh_850",
              list(range(0, 101, 10)), "%", False, compute_rh_mean, None)

    def compute_tcdc(h, paths):
        tcdc, lats, lons, meta = GribReader.read_message(paths[("TCDC", "entire atmosphere")], 1, lat_b, lon_b)
        return np.clip(tcdc, 0, 100), lats, lons, meta, None

    run_layer("cloud_cover_total", "GFS 0.25° TOTAL CLOUD COVER [%]", "client_cloud_cover",
              list(range(0, 101, 10)), "%", False, compute_tcdc, ("TCDC", "entire atmosphere"))

    # 4. 200 mb & 300 mb winds (50-170 kt)
    for lvl in [200, 300]:
        def make_upper_wind_fn(lv):
            def fn(h, paths):
                u, lats, lons, meta = GribReader.read_message(paths[(f"UGRD", f"{lv} mb")], 1, lat_b, lon_b)
                v, _, _, _ = GribReader.read_message(paths[(f"VGRD", f"{lv} mb")], 1, lat_b, lon_b)
                hgt, _, _, _ = GribReader.read_message(paths[(f"HGT", f"{lv} mb")], 1, lat_b, lon_b)
                spd_kt = np.sqrt(u**2 + v**2) * 1.94384
                vec_im = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, height_values=hgt, height_interval=12.0, u_wind=u, v_wind=v, barb_step=12)
                return spd_kt, lats, lons, meta, vec_im
            return fn
        run_layer(f"wind_{lvl}mb", f"GFS 0.25° {lvl} MB HEIGHT [dam] & WIND [kt]", "wind_upper_pivotal",
                  list(range(50, 171, 10)), "kt", True, make_upper_wind_fn(lvl), ("UGRD", f"{lvl} mb"))

    append_progress("| `wind_250mb` / `500mb` / `850mb` | Skipped | None | — | — | — | — | No Pivotal colorbar SS proving 250/500/850 mb wind scale |")

    # 5. PWAT
    def compute_pwat(h, paths):
        pw, lats, lons, meta = GribReader.read_message(paths[("PWAT", "entire atmosphere (considered as a single layer)")], 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(paths[("PRMSL", "mean sea level")], 1, lat_b, lon_b)
        pw_in = pw / 25.4
        vec_im = ContourOverlay.render_overlay_rgba(reg, lons=lons, lats=lats, mslp_values=mslp)
        return pw_in, lats, lons, meta, vec_im

    run_layer("pwat", "GFS 0.25° PRECIPITABLE WATER [in] & MSLP [mb]", "pwat_pivotal",
              [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0], "in", False, compute_pwat,
              ("PWAT", "entire atmosphere (considered as a single layer)"))

    # 6. Total Precipitation & 6-h Precipitation
    def compute_total_qpf(h, paths):
        if h == 0:
            # Zero field matching shape
            u, lats, lons, meta = GribReader.read_message(paths[("PRMSL", "mean sea level")], 1, lat_b, lon_b)
            return np.zeros_like(u), lats, lons, meta, None
        apcp, lats, lons, meta = GribReader.read_message(paths[("APCP", "surface")], 1, lat_b, lon_b)
        return np.clip(apcp / 25.4, 0, None), lats, lons, meta, None

    run_layer("precip_total", "GFS 0.25° TOTAL PRECIPITATION [in]", "qpf_pivotal",
              [0.01, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0], "in", True, compute_total_qpf,
              ("APCP", "surface"), allow_uniform_f000=True)

    def compute_6h_qpf(h, paths):
        if h == 0:
            u, lats, lons, meta = GribReader.read_message(paths[("PRMSL", "mean sea level")], 1, lat_b, lon_b)
            return np.zeros_like(u), lats, lons, meta, None
        cur, lats, lons, meta = GribReader.read_message(paths[("APCP", "surface")], 1, lat_b, lon_b)
        if h <= 6:
            return np.clip(cur / 25.4, 0, None), lats, lons, meta, None
        prev, _, _, _ = GribReader.read_message(hour_paths[h - 6][("APCP", "surface")], 1, lat_b, lon_b)
        return np.clip((cur - prev) / 25.4, 0, None), lats, lons, meta, None

    run_layer("precip_6h", "GFS 0.25° 6-H PRECIPITATION [in]", "qpf_pivotal",
              [0.01, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0], "in", True, compute_6h_qpf,
              None, allow_uniform_f000=True)

    # 7. Build Contact Sheet (today_layers_f000.png)
    print("\n=== Building Contact Sheet ===")
    n = len(built_f000)
    cols = 3
    rows = (n + cols - 1) // cols
    tw, th = 700, 492
    sheet = Image.new("RGB", (cols * tw + 40, rows * (th + 40) + 40), (245, 247, 250))
    draw = ImageDraw.Draw(sheet)
    for idx, (lid, p) in enumerate(built_f000):
        r, c = divmod(idx, cols)
        x = 10 + c * (tw + 10)
        y = 10 + r * (th + 40)
        im = Image.open(p).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(im, (x, y + 25))
        draw.text((x + 10, y + 4), lid, fill=(20, 30, 45))
    cs_out = PROJECT_ROOT / "data" / "review" / "today_layers_f000.png"
    sheet.save(cs_out)
    print("Contact sheet saved:", cs_out)


if __name__ == "__main__":
    main()
