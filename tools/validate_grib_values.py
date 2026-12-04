#!/usr/bin/env python3
"""Validate GribReader extracted values against independent xarray/cfgrib read at 8 cities."""

import sys
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.processing.grib_reader import GribReader
from weather_pipeline.processing.unit_converter import UnitConverter

# 8 Target Cities (lat, lon)
CITIES = [
    ("Seattle", 47.61, -122.33),
    ("Denver", 39.74, -104.99),
    ("Minneapolis", 44.98, -93.27),
    ("Chicago", 41.88, -87.63),
    ("New York", 40.71, -74.01),
    ("Dallas", 32.78, -96.80),
    ("Atlanta", 33.75, -84.39),
    ("Miami", 25.76, -80.19),
]


def nearest_grid_point(values: np.ndarray, lats: np.ndarray, lons: np.ndarray, lat: float, lon: float):
    dist = (lats - lat) ** 2 + (lons - lon) ** 2
    idx = np.unravel_index(int(np.argmin(dist)), values.shape)
    return float(values[idx]), float(lats[idx]), float(lons[idx])


def read_via_cfgrib(grib_path: Path, lat: float, lon: float) -> float:
    """Independent read using xarray/cfgrib engine."""
    import xarray as xr

    ds = xr.open_dataset(grib_path, engine="cfgrib", backend_kwargs={"indexpath": ""})
    var_name = [name for name in ds.data_vars if name != "gribfile_projection"][0]
    da = ds[var_name]

    # Convert GFS 0-360 lon to -180 to 180
    lons = da.longitude.values
    lons = np.where(lons > 180.0, lons - 360.0, lons)
    lats = da.latitude.values

    # Find nearest indices along 1D coordinate axes
    lat_idx = int(np.argmin((lats - lat) ** 2))
    lon_idx = int(np.argmin((lons - lon) ** 2))
    raw_val = float(da.values[lat_idx, lon_idx])
    ds.close()

    # Convert Kelvin to degF
    return (raw_val - 273.15) * 9.0 / 5.0 + 32.0


def validate_slice(grib_path: Path, label: str):
    print(f"\n=======================================================")
    print(f"Validation for {label}: {grib_path.name}")
    print(f"{'City':14s} {'Lat/Lon':16s} {'Pipeline (°F)':14s} {'xarray/cfgrib':14s} {'Diff (°F)':10s} {'Status'}")
    print("-" * 75)

    vals, lats, lons, meta = GribReader.read_message(grib_path)
    vals_f = UnitConverter.kelvin_to_fahrenheit(vals)

    max_diff = 0.0

    for name, lat, lon in CITIES:
        reader_val, pt_lat, pt_lon = nearest_grid_point(vals_f, lats, lons, lat, lon)
        independent_val = read_via_cfgrib(grib_path, lat, lon)
        diff = abs(reader_val - independent_val)
        max_diff = max(max_diff, diff)

        status = "PASS" if diff <= 0.1 else "FAIL"
        coord_str = f"{lat:5.2f}, {lon:6.2f}"
        print(f"{name:14s} {coord_str:16s} {reader_val:12.2f} °F {independent_val:12.2f} °F {diff:9.4f} °F {status}")

    print("-" * 75)
    print(f"Max Absolute Difference: {max_diff:.4f} °F")
    if max_diff > 0.1:
        raise ValueError(f"Accuracy validation failed! Max diff {max_diff:.4f} > 0.1 °F")
    print("ACCURACY CHECK: ALL 8 CITIES PASSED (diff <= 0.1 °F)")


def main():
    raw_base = PROJECT_ROOT / "data" / "raw" / "gfs"
    # Find newest 20261124 files
    f000_files = sorted(list(raw_base.rglob("*20261124*f000*TMP*.grib2")), reverse=True)
    f006_files = sorted(list(raw_base.rglob("*20261124*f006*TMP*.grib2")), reverse=True)

    if not f000_files or not f006_files:
        print(f"Required 20261124 GRIB files not found in {raw_base}")
        sys.exit(1)

    validate_slice(f000_files[0], "GFS 2026-11-24 00Z f000")
    validate_slice(f006_files[0], "GFS 2026-11-24 00Z f006")


if __name__ == "__main__":
    main()
