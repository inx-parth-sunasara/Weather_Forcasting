#!/usr/bin/env python3
"""Parity check: compare venv vs Docker PNGs per region (>8 and >40) and write diff images."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.core.config import load_config  # noqa: E402
from weather_pipeline.visualization.fast_renderer import verify_projection_and_overlays  # noqa: E402


def compare_pngs(venv_png: Path, docker_png: Path, side_by_side_out: Path) -> Dict[str, float]:
    """Compute per-region >8 and >40 channel diff %; save side-by-side and >40 mask PNGs."""
    im_a = Image.open(venv_png).convert("RGB")
    im_b = Image.open(docker_png).convert("RGB")
    if im_b.size != im_a.size:
        im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)
    arr_a = np.asarray(im_a, dtype=np.int16)
    arr_b = np.asarray(im_b, dtype=np.int16)
    diff = np.abs(arr_a - arr_b)
    max_ch = np.max(diff, axis=2)
    gt8 = max_ch > 8
    gt40 = max_ch > 40

    h, w = max_ch.shape
    y_hdr = int(round(0.095 * h))
    y_cbar = int(round(0.92 * h))
    regions = {
        "total": slice(0, h),
        "header": slice(0, y_hdr),
        "map_body": slice(y_hdr, y_cbar),
        "colorbar": slice(y_cbar, h),
    }
    res: Dict[str, float] = {"mean_abs_diff": round(float(np.mean(diff)), 4)}
    for rname, sl in regions.items():
        res[f"{rname}_gt8"] = round(float(np.mean(gt8[sl, :]) * 100.0), 4)
        res[f"{rname}_gt40"] = round(float(np.mean(gt40[sl, :]) * 100.0), 4)

    diff_vis = np.clip(diff * 4, 0, 255).astype(np.uint8)
    canvas = Image.new("RGB", (w * 3, h))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b, (w, 0))
    canvas.paste(Image.fromarray(diff_vis), (w * 2, 0))
    side_by_side_out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(side_by_side_out)

    # Highlight where >40 pixels are in bright red on dark background
    gt40_vis = np.zeros((h, w, 3), dtype=np.uint8)
    gt40_vis[gt40] = [255, 40, 40]
    gt40_path = side_by_side_out.parent / f"gt40_{venv_png.name}"
    Image.fromarray(gt40_vis).save(gt40_path)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Docker vs venv rendering parity & projection/overlay checks.")
    ap.add_argument("--venv-dir", type=Path, default=None, help="Directory with venv-rendered PNGs.")
    ap.add_argument("--docker-dir", type=Path, default=None, help="Directory with docker-rendered PNGs.")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "review" / "parity")
    ap.add_argument("--self-check-only", action="store_true", help="Only run projection + Cartopy overlay self-check.")
    args = ap.parse_args()

    settings = load_config(PROJECT_ROOT / "config")
    sc = verify_projection_and_overlays(settings.regions)
    print(f"SELF_CHECK PASS: boundary_pixels={sc['boundary_pixels']} geoms={sc['geoms']}")

    if args.self_check_only:
        return

    if args.venv_dir and args.docker_dir:
        v_pngs = sorted(args.venv_dir.glob("*.png"))
        all_ok = True
        print(f"{'frame':32s} | {'tot>8%':>6s} | {'tot>40%':>7s} | {'hdr>8%':>6s} | {'map>8%':>6s} | {'map>40%':>7s} | {'cbar>8%':>7s} | status")
        for vp in v_pngs:
            dp = args.docker_dir / vp.name
            if not dp.exists():
                print(f"MISSING docker frame: {dp}")
                all_ok = False
                continue
            r = compare_pngs(vp, dp, args.out_dir / f"diff_{vp.name}")
            ok = (r["total_gt8"] <= 0.5) and (r["total_gt40"] <= 0.05)
            if not ok:
                all_ok = False
            st = "PASS" if ok else "FAIL"
            print(
                f"{vp.name:32s} | {r['total_gt8']:6.3f} | {r['total_gt40']:7.4f} | "
                f"{r['header_gt8']:6.3f} | {r['map_body_gt8']:6.3f} | {r['map_body_gt40']:7.4f} | "
                f"{r['colorbar_gt8']:7.3f} | {st}"
            )
        if not all_ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
