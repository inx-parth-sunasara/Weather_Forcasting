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


def _hex_to_rgb(hx: str) -> np.ndarray:
    h = hx.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def _sample_source_crop(img_rgb: np.ndarray, site: str, n: int = 15) -> np.ndarray:
    h, w, _ = img_rgb.shape
    fracs = np.linspace(0.03, 0.97, n)
    if site == "weathermodels":
        xs = (18 + fracs * max(1, w - 36)).astype(int)
        return np.array([np.median(img_rgb[11:16, max(0, x - 1) : min(w, x + 2)].reshape(-1, 3), axis=0) for x in xs])
    if site == "pivotal":
        xs = (2 + fracs * max(1, w - 4)).astype(int)
        return np.array([np.median(img_rgb[22:27, max(0, x - 1) : min(w, x + 2)].reshape(-1, 3), axis=0) for x in xs])
    # tidbits vertical (bottom -> top = low -> high)
    ys = (h - 12 - fracs * max(1, h - 16)).astype(int)
    return np.array([np.median(img_rgb[max(0, y - 1) : min(h, y + 2), 10:15].reshape(-1, 3), axis=0) for y in ys])


def _sample_table(stops: List[List], n: int = 15) -> np.ndarray:
    fracs = np.linspace(0.03, 0.97, n)
    idx = np.clip((fracs * len(stops)).astype(int), 0, len(stops) - 1)
    return np.array([_hex_to_rgb(stops[i][1]) for i in idx])


def _sample_rendered_legend(frame_path: Path, n: int = 15) -> Optional[np.ndarray]:
    if not frame_path.exists():
        return None
    im = np.array(Image.open(frame_path).convert("RGB"))
    h, w, _ = im.shape
    # Horizontal colorbar in MapRenderer.horizontal_bar: [0.08, 0.024, 0.84, 0.020] -> y from top = 1 - 0.044..1 - 0.024
    yc = int(round((1.0 - 0.034) * h))
    x0 = int(round(0.082 * w))
    x1 = int(round(0.918 * w))
    fracs = np.linspace(0.03, 0.97, n)
    xs = (x0 + fracs * max(1, x1 - x0)).astype(int)
    return np.array([np.median(im[yc - 2 : yc + 3, x - 1 : x + 2].reshape(-1, 3), axis=0) for x in xs])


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
        bar_file = INBOX_DIR / entry["evidence"]["bar_image"]
        site = entry.get("site", "weathermodels")
        src_rgb = _sample_source_crop(np.array(Image.open(bar_file).convert("RGB")), site, n=args.n)
        tbl_rgb = _sample_table(cts[pal_name]["stops"], n=args.n)
        d1 = np.linalg.norm(src_rgb - tbl_rgb, axis=1)
        s_str = f"{np.mean(d1):5.1f} / {np.max(d1):5.1f}"

        rel_frame = PALETTE_TO_FRAME.get(pal_name)
        leg_rgb = _sample_rendered_legend(REVIEW_DIR / rel_frame, n=args.n) if rel_frame else None
        if leg_rgb is not None:
            d2 = np.linalg.norm(tbl_rgb - leg_rgb, axis=1)
            l_str = f"{np.mean(d2):5.1f} / {np.max(d2):5.1f}"
            flag = "FLAG (>10)" if (np.mean(d1) > 10.0 or np.mean(d2) > 10.0) else "OK"
        else:
            l_str = "no_verify_frame"
            flag = "FLAG (>10)" if np.mean(d1) > 10.0 else "OK (no frame)"
        print(f"{pal_name:20s} | {s_str:22s} | {l_str:22s} | {flag}")


if __name__ == "__main__":
    main()
