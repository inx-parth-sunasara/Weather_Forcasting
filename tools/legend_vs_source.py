#!/usr/bin/env python3
"""Compare source color-bar crops in data/reference/inbox/ against colortables.yaml and rendered legends."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
COLORTABLES_PATH = REPO_ROOT / "config" / "colortables.yaml"
PALETTE_SOURCES_PATH = REPO_ROOT / "config" / "palette_sources.yaml"
INBOX_DIR = REPO_ROOT / "data" / "reference" / "inbox"
REVIEW_DIR = REPO_ROOT / "data" / "review"

# Map tmp_<family> -> representative verify frame relative path under data/review/
PALETTE_TO_FRAME: Dict[str, str] = {
    "tmp_T_UPPER_C": "hrrr/temp_850mb/CONUS_hrrr/single/20261130_12z/f006.png",
    "tmp_GUST_KT": "hrrr/gusts_10m/CONUS_hrrr/single/20261130_12z/f006.png",
    "tmp_CAPE_JKG": "hrrr/cape_sfc/CONUS_hrrr/single/20261130_12z/f006.png",
    "tmp_SNOW_DEPTH_IN": "hrrr/snow_depth/CONUS_hrrr/single/20261130_12z/f006.png",
    "tmp_SMOKE": "hrrr/smoke_colmd/CONUS_hrrr/single/20261130_12z/f006.png",
    "tmp_IR_K": "hrrr/ir_sat/CONUS_hrrr/single/20261130_12z/f006.png",
    "tmp_LI": "gfs/lifted_index/CONUS_mercator/single/20261130_06z/f120.png",
    "tmp_HELICITY": "gfs/helicity_0_3km/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_TROPO_PRES": "gfs/tropopause_pres/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_THICK_1000_500": "gfs/thickness_1000_500/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_TROPO_THETA": "gfs/tropopause_theta/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_VORT_REL": "gfs/vort_850mb_rel/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_TEMP_ADV": "gfs/temp_adv_850mb/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_MSLP_CHG_24H": "gfs/mslp_change_24h/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_SHEAR_KT": "gfs/bulk_shear_0_6km/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_CIN": "gfs/cin_sfc/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_LAPSE_RATE": "gfs/lapse_rate_700_500/CONUS_mercator/single/20261130_06z/f024.png",
    "tmp_LCL_M": "gfs/lcl_height/CONUS_mercator/single/20261130_06z/f024.png",
}


from tools.bar_to_colortable import detect_bar_mode_and_strip, sample_boxes_median_5x5


def _hex_to_rgb(hx: str) -> np.ndarray:
    h = hx.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def _sample_source_and_table(
    img_rgb: np.ndarray,
    site: str,
    stops: List[List],
    extrap_end_boxes: int = 0,
    skip_under_white: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample source crop using exact ingest strip/box geometry, excluding extrapolated end boxes."""
    ori, _mode, bbox = detect_bar_mode_and_strip(img_rgb, site=site)
    n_total = len(stops)
    n_sample = n_total + (1 if skip_under_white else 0)
    hexes = sample_boxes_median_5x5(img_rgb, ori, bbox, n_sample, skip_under_white=skip_under_white)
    if extrap_end_boxes > 0 and len(stops) > extrap_end_boxes:
        hexes = hexes[: len(hexes) - extrap_end_boxes]
        stops_cmp = stops[: len(stops) - extrap_end_boxes]
    else:
        stops_cmp = stops
    src_rgb = np.array([_hex_to_rgb(h) for h in hexes], dtype=np.float64)
    tbl_rgb = np.array([_hex_to_rgb(s[1]) for s in stops_cmp], dtype=np.float64)
    return src_rgb, tbl_rgb


def _sample_rendered_legend(frame_path: Path, n_boxes: int) -> Optional[np.ndarray]:
    """Sample rendered PNG legend using renderer axes geometry [0.08*w+3 .. 0.92*w-3] at yc=(1-0.034)*h."""
    if not frame_path.exists() or n_boxes <= 0:
        return None
    im = np.array(Image.open(frame_path).convert("RGB"))
    h, w, _ = im.shape
    yc = int(round((1.0 - 0.034) * h))
    x0 = int(round(0.08 * w)) + 3
    x1 = int(round(0.92 * w)) - 3
    fracs = (np.arange(n_boxes, dtype=np.float64) + 0.5) / float(n_boxes)
    xs = np.clip((x0 + fracs * max(1, x1 - x0)).astype(int), 0, w - 1)
    return np.array([np.median(im[yc - 2 : yc + 3, max(0, x - 1) : min(w, x + 2)].reshape(-1, 3), axis=0) for x in xs])


def _rgb_to_hex(rgb: np.ndarray) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[int(np.clip(round(float(c)), 0, 255)) for c in rgb])


def _print_refc_mapping(cts: Dict) -> None:
    refc_path = REPO_ROOT / "data" / "reference" / "tidbits_hafs_refc_mslp_bar.png"
    if not refc_path.exists():
        return
    img = np.array(Image.open(refc_path).convert("RGB"))
    ori, _m, bbox = detect_bar_mode_and_strip(img, site="tidbits")
    src_27 = sample_boxes_median_5x5(img, ori, bbox, 27)
    stops_19 = cts["tmp_REFC_DBZ"]["stops"]
    print("\n=== REFC_DBZ Box Mapping (27 Tidbits source boxes [5..75 dBZ] -> 19 tmp_REFC_DBZ stops [10..60 dBZ]) ===")
    for i, hx in enumerate(src_27):
        dbz_src = 5.0 + i * 2.5
        match = next((s for s in stops_19 if abs(float(s[0]) - dbz_src) < 1e-3), None)
        print(f"  src[{i:2d}] {dbz_src:4.1f} dBZ {hx} -> stop={match}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--review-dir", type=Path, default=REVIEW_DIR)
    ap.add_argument("--render-missing", action="store_true", help="Render post-fix verify frames for all TEMPORARY_COPY palettes into --review-dir.")
    args = ap.parse_args()

    cts = yaml.safe_load(COLORTABLES_PATH.read_text())["colortables"]
    ps = yaml.safe_load(PALETTE_SOURCES_PATH.read_text())["palettes"]

    if args.render_missing:
        import sys
        if str(REPO_ROOT / "src") not in sys.path:
            sys.path.insert(0, str(REPO_ROOT / "src"))
        from weather_pipeline.core.config import load_config
        from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer
        settings = load_config(REPO_ROOT / "config")
        reg_cfg = settings.regions["CONUS_mercator"]
        args.review_dir.mkdir(parents=True, exist_ok=True)
        lats = np.linspace(15.0, 60.0, 24)
        lons = np.linspace(-135.0, -55.0, 32)
        for pal_name, entry in sorted(ps.items()):
            if entry.get("status") != "TEMPORARY_COPY" or pal_name not in cts:
                continue
            ct = cts[pal_name]
            stops = ct["stops"]
            ticks = [s[0] for s in stops[::max(1, len(stops)//10)]]
            if stops[-1][0] not in ticks:
                ticks.append(stops[-1][0])
            vals = np.linspace(float(stops[0][0]), float(stops[-1][0]), 24 * 32).reshape(24, 32)
            out_png = args.review_dir / f"{pal_name}.png"
            FastTemperatureRenderer.render_frame(
                vals_f=vals, lats=lats, lons=lons, subtitle="Legend Verify",
                dest_path=out_png, region_cfg=reg_cfg, colortables_cfg=settings.colortables,
                branding_cfg=settings.branding, model_id="gfs", model_display="GFS",
                colortable_key=pal_name, title_text=f"VERIFY {pal_name}",
                cbar_ticks=ticks, cbar_label=str(ct.get("units", "")),
                allow_uniform=True, sparse=False, show_station_numbers=False,
            )

    print(f"{'palette':20s} | {'src_vs_tbl (mean/max)':22s} | {'src_vs_render (mean/max)':24s} | status")
    flagged_details = []
    for pal_name in sorted(ps):
        entry = ps[pal_name]
        if entry.get("status") != "TEMPORARY_COPY":
            continue
        ev = entry.get("evidence", {})
        bar_img = ev.get("bar_image") or (Path(entry["reference_file"]).name if entry.get("reference_file") else None)
        if not bar_img:
            continue
        bar_path = INBOX_DIR / bar_img
        if not bar_path.exists():
            bar_path = REPO_ROOT / entry["reference_file"]
        site = entry.get("site") or entry.get("source", "weathermodels")
        if site == "tropicaltidbits":
            site = "tidbits"
        sc_path = bar_path.with_suffix(".yaml")
        sc = yaml.safe_load(sc_path.read_text()) if sc_path.exists() else {}
        extrap = int(sc.get("extrapolated_end_boxes", 0) or 0)
        skip_w = bool(sc.get("skip_under_white", False))

        stops = cts[pal_name]["stops"]
        src_rgb, tbl_rgb = _sample_source_and_table(
            np.array(Image.open(bar_path).convert("RGB")),
            site=site,
            stops=stops,
            extrap_end_boxes=extrap,
            skip_under_white=skip_w,
        )
        d1 = np.linalg.norm(src_rgb - tbl_rgb, axis=1)
        s_str = f"{np.mean(d1):5.1f} / {np.max(d1):5.1f}"

        rel_frame = PALETTE_TO_FRAME.get(pal_name)
        frame_path = (args.review_dir / f"{pal_name}.png") if args.render_missing else (args.review_dir / rel_frame if rel_frame else None)
        leg_rgb = _sample_rendered_legend(frame_path, n_boxes=len(stops)) if frame_path else None
        if leg_rgb is not None and len(leg_rgb) > len(src_rgb):
            leg_rgb = leg_rgb[: len(src_rgb)]
        if leg_rgb is not None:
            d_sr = np.linalg.norm(src_rgb - leg_rgb, axis=1)
            r_str = f"{np.mean(d_sr):5.1f} / {np.max(d_sr):5.1f}"
            if pal_name in ("tmp_DSWRF", "tmp_HEAT_INDEX_F", "tmp_QPF_IN"):
                status = "PLACEHOLDER"
            else:
                status = "FLAG (>10)" if np.mean(d_sr) > 10.0 else "OK"
            if status == "FLAG (>10)":
                flagged_details.append((pal_name, src_rgb, tbl_rgb, leg_rgb, d_sr))
        else:
            r_str = "no_verify_frame"
            status = "FLAG (>10)" if np.mean(d1) > 10.0 else "OK (no frame)"
        print(f"{pal_name:20s} | {s_str:22s} | {r_str:24s} | {status}")

    _print_refc_mapping(cts)
    for pal_name, src_rgb, tbl_rgb, leg_rgb, d_sr in flagged_details[:5]:
        print(f"\n--- Per-sample (>10): {pal_name} (mean={np.mean(d_sr):.1f}, n={len(src_rgb)}) ---")
        step = max(1, len(src_rgb) // 8)
        for idx in range(0, len(src_rgb), step):
            print(f"  idx={idx:2d} | src={_rgb_to_hex(src_rgb[idx])} | tbl={_rgb_to_hex(tbl_rgb[idx])} | ren={_rgb_to_hex(leg_rgb[idx])} | dist={d_sr[idx]:5.1f}")


if __name__ == "__main__":
    main()
