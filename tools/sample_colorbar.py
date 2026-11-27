#!/usr/bin/env python3
"""Sample real Pivotal Weather colorbar crop every 1 degF into config/colortables.yaml.

Strict requirement: Never invent color values.
Only allowed sources:
  (a) Original 19 stops from showcase/run_gfs_style.py
  (b) assets/colorbars/pivotal_temp.png when it exists
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMG = PROJECT_ROOT / "assets" / "colorbars" / "pivotal_temp.png"
CONFIG_FILE = PROJECT_ROOT / "config" / "colortables.yaml"

# Original 19 stops from showcase/run_gfs_style.py
SHOWCASE_ORIGINAL_19_STOPS = [
    [-60, "#285c78"],
    [-50, "#77a8ac"],
    [-40, "#b0e6de"],
    [-30, "#a1b4cf"],
    [-20, "#907ebc"],
    [-10, "#8756b2"],
    [0, "#792faa"],
    [10, "#c1a5d4"],
    [20, "#9fbbdf"],
    [30, "#2d5bb8"],
    [40, "#6d8c77"],
    [50, "#f3eea2"],
    [60, "#aa7154"],
    [70, "#630000"],
    [80, "#793736"],
    [90, "#b8998f"],
    [100, "#e6dad1"],
    [110, "#98999a"],
    [120, "#535255"],
]


def rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = np.clip(np.round(rgb), 0, 255).astype(int)
    return f"#{r:02x}{g:02x}{b:02x}"


def sample_image(img_path: Path, min_deg: int = -60, max_deg: int = 120) -> list[list]:
    if not img_path.exists():
        raise FileNotFoundError(
            f"Colorbar image {img_path} not found. Invented color values are strictly prohibited. "
            f"Only (a) the original 19 stops from showcase/run_gfs_style.py, or (b) an authentic crop "
            f"of Pivotal's color bar at {img_path} may be used."
        )

    img = Image.open(img_path).convert("RGB")
    arr = np.array(img)
    _, w, _ = arr.shape
    strip_avg = np.mean(arr, axis=0)

    dense_stops = []
    n_steps = max_deg - min_deg + 1
    for i, deg in enumerate(range(min_deg, max_deg + 1)):
        x = int(round(i * (w - 1) / (n_steps - 1)))
        rgb = strip_avg[x]
        dense_stops.append([deg, rgb_to_hex(rgb)])
    return dense_stops


def update_colortables(dense_stops: list[list] | None = None):
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    if "colortables" not in cfg:
        cfg["colortables"] = {}

    # 1. Maintain showcase baseline 19 stops untouched as default "temperature"
    temp_cfg = cfg["colortables"].get("temperature", {})
    temp_cfg["name"] = "Pivotal Weather GFS 2m Temperature (Showcase Baseline)"
    temp_cfg["unit"] = "degF"
    temp_cfg["stops"] = SHOWCASE_ORIGINAL_19_STOPS
    if "stops_dense" in temp_cfg:
        del temp_cfg["stops_dense"]
    cfg["colortables"]["temperature"] = temp_cfg

    # 2. Add or update optional "temperature_pivotal_sampled" with dense 1 degF stops
    if dense_stops:
        cfg["colortables"]["temperature_pivotal_sampled"] = {
            "name": "Pivotal Weather GFS 2m Temperature (Sampled 1°F)",
            "unit": "degF",
            "stops": dense_stops,
        }
    elif "temperature_pivotal_sampled" in cfg["colortables"]:
        del cfg["colortables"]["temperature_pivotal_sampled"]

    with open(CONFIG_FILE, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None)

    print(f"Updated {CONFIG_FILE}: default 19 stops 'temperature' preserved, 'temperature_pivotal_sampled' configured.")


def main():
    parser = argparse.ArgumentParser(description="Sample real Pivotal colorbar crop every 1 degF")
    parser.add_argument("--image", type=Path, default=DEFAULT_IMG, help="Path to cropped colorbar image")
    parser.add_argument("--revert", action="store_true", help="Revert colortables to showcase 19 stops")
    args = parser.parse_args()

    if args.revert or not args.image.exists():
        if not args.revert:
            print(f"Error: {args.image} not found. Reverting to showcase 19 stops.", file=sys.stderr)
        update_colortables(None)
        if not args.revert:
            sys.exit(1)
        return

    dense_stops = sample_image(args.image)
    update_colortables(dense_stops)


if __name__ == "__main__":
    main()
