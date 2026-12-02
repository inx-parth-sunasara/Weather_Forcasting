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
    if not frame_path.exists() or n_boxes <= 0:
        return None
    im = np.array(Image.open(frame_path).convert("RGB"))
    h, w, _ = im.shape
    yc = int(round((1.0 - 0.034) * h))
    # Detect actual rendered bar span (excluding white background and outer border)
    row = im[yc, :, :].astype(np.float64)
    non_white = np.where((row.min(axis=1) < 250) & (row.max(axis=1) > 10))[0]
    if len(non_white) >= 20:
        x0, x1 = int(non_white[0]) + 2, int(non_white[-1]) - 1
    else:
        x0, x1 = int(round(0.082 * w)), int(round(0.918 * w))
    fracs = (np.arange(n_boxes, dtype=np.float64) + 0.5) / float(n_boxes)
    xs = np.clip((x0 + fracs * max(1, x1 - x0)).astype(int), 0, w - 1)
    return np.array([np.median(im[yc - 2 : yc + 3, max(0, x - 1) : min(w, x + 2)].reshape(-1, 3), axis=0) for x in xs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    args = ap.parse_args()

    cts = yaml.safe_load(COLORTABLES_PATH.read_text())["colortables"]
    ps = yaml.safe_load(PALETTE_SOURCES_PATH.read_text())["palettes"]

    print(f"{'palette':20s} | {'src_vs_tbl (mean/max)':22s} | {'tbl_vs_leg (mean/max)':22s} | flag")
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
        leg_rgb = _sample_rendered_legend(REVIEW_DIR / rel_frame, n_boxes=len(stops)) if rel_frame else None
        if leg_rgb is not None:
            tbl_full = np.array([_hex_to_rgb(s[1]) for s in stops], dtype=np.float64)
            d2 = np.linalg.norm(tbl_full - leg_rgb, axis=1)
            l_str = f"{np.mean(d2):5.1f} / {np.max(d2):5.1f}"
            flag = "FLAG (>10)" if (np.mean(d1) > 10.0 or np.mean(d2) > 10.0) else "OK"
        else:
            l_str = "no_verify_frame"
            flag = "FLAG (>10)" if np.mean(d1) > 10.0 else "OK (no frame)"
        print(f"{pal_name:20s} | {s_str:22s} | {l_str:22s} | {flag}")


if __name__ == "__main__":
    main()
