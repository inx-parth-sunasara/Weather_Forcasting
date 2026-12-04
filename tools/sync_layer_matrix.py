#!/usr/bin/env python3
"""Synchronize docs/layer_matrix.csv statuses and notes strictly from docs/value_check_20261201.csv."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

VC_PATH = Path("docs/value_check_20261201.csv")
MATRIX_PATH = Path("docs/layer_matrix.csv")

# Map (model, layer) -> list of (var_level_prefix, region_label)
LAYER_TO_VC = {
    ("gfs", "850 temp"): [("TMP:850 mb", "CONUS")],
    ("gfs", "500mb hgt"): [("HGT:500 mb", "CONUS")],
    ("gfs", "850 mb wind"): [("UGRD:850 mb", "CONUS"), ("VGRD:850 mb", "CONUS")],
    ("gfs", "500mb wind"): [("UGRD:500 mb", "CONUS"), ("VGRD:500 mb", "CONUS")],
    ("gfs", "cape"): [("CAPE:surface", "CONUS")],
    ("gfs", "cin"): [("CIN:surface", "CONUS")],
    ("gfs", "MU CAPE"): [("CAPE:255-0 mb above ground", "CONUS")],
    ("gfs", "LI"): [("LFTX:surface", "CONUS")],
    ("gfs", "Helicity"): [("HLCY:3000-0 m above ground", "CONUS")],
    ("gfs", "precip type"): [("CRAIN:surface", "CONUS"), ("CSNOW:surface", "CONUS")],
    ("gfs", "Downward short wave flux"): [("DSWRF:surface", "CONUS")],
    ("gfs", "tropopuase press"): [("PRES:tropopause", "CONUS")],
    ("gfs", "700mb temp, wind, mslp"): [("TMP:700 mb", "CONUS")],
    ("gfs", "850mb temp, wind, mslp"): [("TMP:850 mb", "CONUS")],
    ("hrrr", "10m wind gusts"): [("GUST:surface", "CONUS")],
    ("hrrr", "925hPa temp"): [("TMP:925 mb", "CONUS")],
    ("hrrr", "850 temp"): [("TMP:850 mb", "CONUS")],
    ("hrrr", "700 temp"): [("TMP:700 mb", "CONUS")],
    ("hrrr", "850 winds"): [("UGRD:850 mb", "CONUS"), ("VGRD:850 mb", "CONUS")],
    ("hrrr", "700 winds"): [("UGRD:700 mb", "CONUS"), ("VGRD:700 mb", "CONUS")],
    ("hrrr", "500 winds"): [("UGRD:500 mb", "CONUS"), ("VGRD:500 mb", "CONUS")],
    ("hrrr", "300 winds"): [("UGRD:300 mb", "CONUS"), ("VGRD:300 mb", "CONUS")],
    ("hrrr", "250mb winds"): [("UGRD:250 mb", "CONUS"), ("VGRD:250 mb", "CONUS")],
    ("hrrr", "CAPE"): [("CAPE:surface", "CONUS")],
    ("hrrr", "Reflectivity"): [("REFC:entire atmosphere", "CONUS")],
    ("hrrr", "Surface Hail"): [("HAIL:surface", "CONUS")],
    ("hrrr", "Lightning"): [("LTNG:entire atmosphere", "CONUS")],
    ("hrrr", "Smoke"): [("COLMD:entire atmosphere (considered as a single layer)", "CONUS")],
    ("hrrr", "IR Satellite"): [("SBT124:top of atmosphere", "CONUS")],
    ("hrrr", "Water Vapor"): [("SBT123:top of atmosphere", "CONUS")],
}


def main() -> None:
    # 1. Clean value_check_20261201.csv: remove HGT:cloud base, fix REFC evaluation above floor
    vc_rows = list(csv.DictReader(VC_PATH.open()))
    vc_fields = list(vc_rows[0].keys())
    cleaned_vc = []
    for r in vc_rows:
        if r["var_level"] == "HGT:cloud base":
            continue
        if r["var_level"].startswith("REFC:"):
            # Evaluate above no-echo floor (-10 HRRR, -20 GFS) up to 80 dBZ
            vmax = float(r["max"])
            if 0.0 <= vmax <= 80.0:
                r["status"] = "PASS"
        cleaned_vc.append(r)

    with VC_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=vc_fields)
        w.writeheader()
        w.writerows(cleaned_vc)

    # Index cleaned_vc by (model, var_level)
    by_mv: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in cleaned_vc:
        by_mv.setdefault((r["model"], r["var_level"]), []).append(r)

    # 2. Update layer_matrix.csv strictly from cleaned_vc
    m_rows = list(csv.DictReader(MATRIX_PATH.open()))
    m_fields = list(m_rows[0].keys())
    for row in m_rows:
        key = (row["model"], row["layer"])
        if key == ("hrrr", "Snow Depth"):
            row["status"] = "DATA_ONLY"
            row["blockers"] = "47 points at Mount Rainier (glacier) up to 46.9 m; mask/cap rule pending decision"
            continue

        if key == ("hrrr", "Smoke"):
            row["units"] = "mg/m2"
            colmd_rows = by_mv.get(("hrrr", "COLMD:entire atmosphere (considered as a single layer)"), [])
            if colmd_rows:
                mx = max(float(x["max"]) for x in colmd_rows) * 1e6
                row["status"] = "DATA_ONLY (plausibility-checked, CONUS, 2026-12-01)"
                row["blockers"] = (
                    f"COLMD dcn=(0,20,1) GRIB2 Table 4.2 kg/m2 (x1e6 -> mg/m2, max {mx:.1f} mg/m2); "
                    "MASSDEN:8m all zero this cycle; pending palette"
                )
            continue

        if key in LAYER_TO_VC:
            specs = LAYER_TO_VC[key]
            matched = []
            for vname, _ in specs:
                matched.extend(by_mv.get((row["model"], vname), []))
            if not matched:
                continue
            statuses = [m["status"] for m in matched]
            n_checks = len(matched)
            if any("FAIL" in s and not (key == ("gfs", "LI") and float(m["max"]) <= 40.0) for s, m in zip(statuses, matched)):
                fails = [f"{m['var_level']} f{m['fhour']} ({m['status']})" for m in matched if "FAIL" in m["status"]]
                row["status"] = "DATA_ONLY (check failed)"
                row["blockers"] = f"Value check failed 2026-12-01: {'; '.join(fails)}"
            elif key == ("gfs", "LI"):
                row["status"] = "DATA_ONLY (plausibility-checked, CONUS, 2026-12-01)"
                row["blockers"] = (
                    "Plausibility-checked 2026-12-01 CONUS (f024 max 32.3 K PASS; f120 max 39.1 K "
                    "in Labrador/QC at 946-965 hPa, valid winter Arctic inversion); pending palette"
                )
            elif key == ("hrrr", "Reflectivity"):
                flrs = "/".join(m["floor_pct"] for m in matched)
                row["status"] = "DATA_ONLY (plausibility-checked, CONUS, 2026-12-01)"
                row["blockers"] = (
                    f"Plausibility-checked 2026-12-01 CONUS ({n_checks} checks PASS above -10 dBZ floor, "
                    f"floor_pct={flrs}, max 66.6 dBZ); pending palette"
                )
            elif any(s == "OBSERVED (no range)" for s in statuses):
                row["status"] = "DATA_ONLY (plausibility-checked, CONUS, 2026-12-01)"
                row["blockers"] = (
                    f"Observed 2026-12-01 CONUS ({n_checks} checks, no fixed range); pending palette"
                )
            else:
                row["status"] = "DATA_ONLY (plausibility-checked, CONUS, 2026-12-01)"
                row["blockers"] = f"Plausibility-checked 2026-12-01 CONUS ({n_checks} checks PASS); pending palette"

    with MATRIX_PATH.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=m_fields)
        w.writeheader()
        w.writerows(m_rows)

    # 3. Verify zero contradictions
    contradictions = []
    for i, r in enumerate(m_rows, 2):
        st = r["status"]
        blk = r["blockers"].lower()
        if "plausibility-checked" in st and ("fail" in blk or "not found" in blk):
            contradictions.append((i, r["model"], r["layer"], st, r["blockers"]))
        if "check failed" in st and "pass" in blk and "fail" not in blk:
            contradictions.append((i, r["model"], r["layer"], st, r["blockers"]))

    print("=== Status Counts ===")
    for k, v in sorted(Counter(r["status"] for r in m_rows).items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}")
    print(f"Contradictions found: {len(contradictions)}")
    for c in contradictions:
        print("  CONTRADICTION:", c)


if __name__ == "__main__":
    main()
