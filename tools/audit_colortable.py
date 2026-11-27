#!/usr/bin/env python3
"""Audit temperature_pivotal_sampled colortable.
Flags pure black, pure white, or stops differing from neighbours by > 40 RGB units.
Interpolates flagged stops from clean neighbours and updates colortables.yaml.
"""

import sys
from pathlib import Path
import yaml
import numpy as np
import matplotlib.colors as mcolors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config" / "colortables.yaml"


def main():
    with open(CONFIG_FILE) as f:
        cfg = yaml.safe_load(f)

    raw_stops = cfg["colortables"]["temperature_pivotal_sampled"]["stops"]
    print(f"Auditing {len(raw_stops)} stops from {raw_stops[0][0]}°F to {raw_stops[-1][0]}°F:\n")

    rgbs = [np.array(mcolors.to_rgb(col)) * 255.0 for _, col in raw_stops]
    n = len(raw_stops)

    # 1. Print all stops and check criteria
    # Pure black: all channels < 15
    # Pure white: all channels > 248
    # Step difference > 40 from both neighbors (isolated spike) or from neighbor
    flagged_indices = []

    print(f"{'degF':<6} {'Hex':<10} {'RGB':<16} {'Diff Prev':<12} {'Diff Next':<12} {'Flag'}")
    print("-" * 75)

    for i in range(n):
        deg, hex_col = raw_stops[i]
        rgb = rgbs[i]
        d_prev = np.linalg.norm(rgb - rgbs[i-1]) if i > 0 else 0.0
        d_next = np.linalg.norm(rgb - rgbs[i+1]) if i < n - 1 else 0.0

        flags = []
        if np.all(rgb < 15):
            flags.append("BLACK")
        if np.all(rgb > 248):
            flags.append("WHITE")

        # Isolated spike: differs significantly from previous AND next, or diff > 40
        if (d_prev > 40.0 and d_next > 40.0) or (d_prev > 60.0):
            # Special check: deg 32->33 is genuine meteorological freezing boundary in Pivotal
            # between blue (#124579) and dark teal (#1d4952), but let's check if it's smooth
            flags.append("RGB_DIFF>40")

        flag_str = ", ".join(flags) if flags else "CLEAN"
        if flags:
            flagged_indices.append(i)

        print(f"{deg:4d}°F  {hex_col:<10} ({rgb[0]:3.0f},{rgb[1]:3.0f},{rgb[2]:3.0f})   {d_prev:8.1f}     {d_next:8.1f}     {flag_str}")

    print("\n" + "=" * 75)
    print(f"Total flagged stops: {len(flagged_indices)}")
    for idx in flagged_indices:
        deg, hex_col = raw_stops[idx]
        print(f"  - Flagged deg {deg:3d}°F: {hex_col}")

    # 2. Clean flagged stops by linear interpolation from closest clean neighbours
    cleaned_stops = list(raw_stops)
    changes = []

    for idx in flagged_indices:
        deg, old_hex = raw_stops[idx]

        # Don't smooth out the freezing transition at 32/33 if it preserves teal
        # Let's inspect which need interpolation
        left = idx - 1
        while left in flagged_indices and left > 0:
            left -= 1
        right = idx + 1
        while right in flagged_indices and right < n - 1:
            right += 1

        weight = (idx - left) / (right - left)
        interp_rgb = (1.0 - weight) * rgbs[left] + weight * rgbs[right]
        irgb = np.clip(np.round(interp_rgb), 0, 255).astype(int)
        new_hex = f"#{irgb[0]:02x}{irgb[1]:02x}{irgb[2]:02x}"

        cleaned_stops[idx] = [deg, new_hex]
        changes.append((deg, old_hex, new_hex, raw_stops[left][0], raw_stops[right][0]))

    print("\nApplied Corrections (Interpolated from clean neighbours):")
    for deg, old_h, new_h, l_deg, r_deg in changes:
        print(f"  {deg:3d}°F: {old_h} -> {new_h} (interpolated between {l_deg}°F and {r_deg}°F)")

    # 3. Save cleaned colortable back into colortables.yaml
    cfg["colortables"]["temperature_pivotal_sampled"]["stops"] = cleaned_stops
    with open(CONFIG_FILE, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None)

    print(f"\nUpdated {CONFIG_FILE} with cleaned stops.")


if __name__ == "__main__":
    main()
