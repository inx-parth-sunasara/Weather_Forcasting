"""Unit tests for grid-relative to earth-relative wind vector rotation."""

from __future__ import annotations

import numpy as np
import pyproj

from weather_pipeline.processing.grib_reader import GribReader


def test_lambert_wind_rotation_sign_and_speed():
    """Verify rotation matches pyproj grid convergence, preserves speed, and skips GFS."""
    projparams = {
        "a": 6371229, "b": 6371229, "proj": "lcc",
        "lon_0": 262.5, "lat_0": 38.5, "lat_1": 38.5, "lat_2": 38.5,
    }
    grid_proj_hrrr = {
        "gridType": "lambert",
        "uvRelativeToGrid": 1,
        "LaD": 38.5,
        "LoV": -97.5,
        "projparams": projparams,
    }
    grid_proj_gfs = {"gridType": "regular_ll", "uvRelativeToGrid": 0}

    # Test Seattle (-122.3321, a < 0), Kansas City (-94.5786), Boston (-71.0589, a > 0)
    lons = np.array([-122.3321, -94.5786, -71.0589])
    lats = np.array([47.6062, 39.0997, 42.3601])
    u_raw = np.array([3.0, -4.5, 5.0])
    v_raw = np.array([4.0, 2.5, -2.0])

    # 1. GFS (uvRelativeToGrid == 0) must stay unchanged
    u_gfs, v_gfs = GribReader.rotate_uv_to_earth(u_raw, v_raw, lons, grid_proj=grid_proj_gfs)
    assert np.allclose(u_gfs, u_raw) and np.allclose(v_gfs, v_raw)

    # 2. HRRR (uvRelativeToGrid == 1) rotation preserves speed exactly
    u_rot, v_rot = GribReader.rotate_uv_to_earth(u_raw, v_raw, lons, grid_proj=grid_proj_hrrr)
    spd_before = np.hypot(u_raw, v_raw)
    spd_after = np.hypot(u_rot, v_rot)
    assert np.allclose(spd_after, spd_before, atol=1e-12)

    # 3. Verify angle and sign independently via pyproj grid-north finite difference
    crs_lcc = pyproj.CRS.from_dict(projparams)
    tf_fwd = pyproj.Transformer.from_crs("EPSG:4326", crs_lcc, always_xy=True)
    tf_inv = pyproj.Transformer.from_crs(crs_lcc, "EPSG:4326", always_xy=True)

    for idx in range(len(lons)):
        cx, cy = tf_fwd.transform(lons[idx], lats[idx])
        lon_n, lat_n = tf_inv.transform(cx, cy + 100.0)
        de = (lon_n - lons[idx]) * np.cos(np.radians(lats[idx]))
        dn = lat_n - lats[idx]
        a_pyproj = np.arctan2(de, dn)
        u_exp = u_raw[idx] * np.cos(a_pyproj) + v_raw[idx] * np.sin(a_pyproj)
        v_exp = -u_raw[idx] * np.sin(a_pyproj) + v_raw[idx] * np.cos(a_pyproj)
        assert abs(u_rot[idx] - u_exp) < 1e-3
        assert abs(v_rot[idx] - v_exp) < 1e-3

    # Seattle (lon < -97.5): grid north tilts west of true north (a < 0)
    # Positive grid-v (+4.0) rotates slightly WEST (u_rot < u_raw)
    assert u_rot[0] < u_raw[0]
    # Boston (lon > -97.5): grid north tilts east of true north (a > 0)
    # Negative grid-v (-2.0) shifts u_rot WEST (u_rot < u_raw) and positive grid-u (+5.0) shifts v_rot SOUTH (v_rot < v_raw)
    assert u_rot[2] < u_raw[2]
    assert v_rot[2] < v_raw[2]
