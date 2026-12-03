#!/usr/bin/env python3
"""Parity check: compare venv/golden PNGs against Docker-rendered PNGs and write side-by-side diffs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.core.config import load_config  # noqa: E402
from weather_pipeline.visualization.fast_renderer import verify_projection_and_overlays  # noqa: E402


def compare_pngs(venv_png: Path, docker_png: Path, side_by_side_out: Path) -> Dict[str, float]:
    """Compute mean abs diff and % pixels differing by > 8 per channel; save venv|docker|diff PNG."""
    im_a = Image.open(venv_png).convert("RGB")
    im_b = Image.open(docker_png).convert("RGB")
    if im_b.size != im_a.size:
        im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)
    arr_a = np.asarray(im_a, dtype=np.int16)
    arr_b = np.asarray(im_b, dtype=np.int16)
    diff = np.abs(arr_a - arr_b)
    mean_abs = float(np.mean(diff))
    pct_gt8 = float(np.mean(np.any(diff > 8, axis=2)) * 100.0)

    # Amplified diff image for visual inspection
    diff_vis = np.clip(diff * 4, 0, 255).astype(np.uint8)
    w, h = im_a.size
    canvas = Image.new("RGB", (w * 3, h))
    canvas.paste(im_a, (0, 0))
    canvas.paste(im_b, (w, 0))
    canvas.paste(Image.fromarray(diff_vis), (w * 2, 0))
    side_by_side_out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(side_by_side_out)
    return {"mean_abs_diff": round(mean_abs, 4), "pct_diff_gt8": round(pct_gt8, 4)}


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
        for vp in v_pngs:
            dp = args.docker_dir / vp.name
            if not dp.exists():
                print(f"MISSING docker frame: {dp}")
                all_ok = False
                continue
            res = compare_pngs(vp, dp, args.out_dir / f"diff_{vp.name}")
            status = "PASS" if res["pct_diff_gt8"] <= 0.5 else "FAIL"
            if status == "FAIL":
                all_ok = False
            print(f"{vp.name:55s} | mean_abs={res['mean_abs_diff']:6.3f} | >8px={res['pct_diff_gt8']:6.3f}% | {status}")
        if not all_ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
