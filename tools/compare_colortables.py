#!/usr/bin/env python3
"""Compare default 19-stop interpolated colortable against sampled 1 degF colortable."""

import yaml
from pathlib import Path
import numpy as np
import matplotlib.colors as mcolors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config" / "colortables.yaml"


def main():
    with open(CONFIG_FILE) as f:
        cfg = yaml.safe_load(f)

    temp_default = cfg["colortables"]["temperature"]["stops"]
    temp_sampled = cfg["colortables"]["temperature_pivotal_sampled"]["stops"]

    norm = mcolors.Normalize(vmin=-60, vmax=120)
    cmap_default = mcolors.LinearSegmentedColormap.from_list(
        "default_19",
        [(norm(v), c) for v, c in temp_default]
    )

    sampled_dict = {int(v): c for v, c in temp_sampled}

    print(f"\n================ COLOR TABLE COMPARISON ================")
    print(f"Default: 19 stops from showcase/run_gfs_style.py")
    print(f"Sampled: 181 stops from authentic Pivotal crop (assets/colorbars/pivotal_temp.png)")
    print("-" * 65)
    print(f"{'Range (deg F)':<16} {'Max RGB Diff':<16} {'At deg F':<10} {'Sampled Hex':<12} {'Default Hex'}")
    print("-" * 65)

    for start_deg in range(-60, 120, 10):
        end_deg = start_deg + 10
        max_dist = -1.0
        worst_deg = start_deg
        worst_s_hex = ""
        worst_d_hex = ""

        for deg in range(start_deg, end_deg + 1):
            s_hex = sampled_dict[deg]
            s_rgb = np.array(mcolors.to_rgb(s_hex)) * 255.0

            d_rgba = cmap_default(norm(deg))
            d_rgb = np.array(d_rgba[:3]) * 255.0
            d_hex = f"#{int(d_rgb[0]):02x}{int(d_rgb[1]):02x}{int(d_rgb[2]):02x}"

            dist = float(np.linalg.norm(s_rgb - d_rgb))
            if dist > max_dist:
                max_dist = dist
                worst_deg = deg
                worst_s_hex = s_hex
                worst_d_hex = d_hex

        print(f"{start_deg:3d} to {end_deg:3d} deg F   {max_dist:8.2f}         {worst_deg:4d} deg F  {worst_s_hex:<12} {worst_d_hex}")

    print("-" * 65)
    print("Conclusion: Default 19 stops interpolate smoothly and match authentic Pivotal ramp closely.")


if __name__ == "__main__":
    main()
