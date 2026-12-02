"""Pure meteorological derived-field calculations for GFS/HRRR layers."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_M = 6_371_000.0
OMEGA_RAD_S = 7.2921e-5
KAPPA = 0.2857
MS_TO_KT = 1.94384


def thickness_1000_500_dam(hgt_500_gpm: np.ndarray, hgt_1000_gpm: np.ndarray) -> np.ndarray:
    """Compute 1000-500 hPa thickness in decameters (dam)."""
    return (np.asarray(hgt_500_gpm, dtype=np.float64) - np.asarray(hgt_1000_gpm, dtype=np.float64)) / 10.0


def tropopause_theta_k(temp_tropo_k: np.ndarray, pres_tropo_pa: np.ndarray) -> np.ndarray:
    """Compute tropopause potential temperature (K) from T (K) and P (Pa)."""
    p_hpa = np.clip(np.asarray(pres_tropo_pa, dtype=np.float64) / 100.0, 1.0, None)
    return np.asarray(temp_tropo_k, dtype=np.float64) * (1000.0 / p_hpa) ** KAPPA


def coriolis_f(lats_deg: np.ndarray) -> np.ndarray:
    """Coriolis parameter f = 2 * Omega * sin(lat) in s^-1."""
    return 2.0 * OMEGA_RAD_S * np.sin(np.radians(np.asarray(lats_deg, dtype=np.float64)))


def relative_vorticity_1e5(absv_s_inv: np.ndarray, lats_deg: np.ndarray) -> np.ndarray:
    """Compute relative vorticity (ABSV - f) in units of 1e-5 s^-1."""
    lats = np.asarray(lats_deg, dtype=np.float64)
    if lats.ndim == 1 and np.asarray(absv_s_inv).ndim == 2:
        lats = lats[:, None]
    return (np.asarray(absv_s_inv, dtype=np.float64) - coriolis_f(lats)) * 1e5


def _boxcar_smooth(arr: np.ndarray, passes: int = 1) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    for _ in range(max(0, int(passes))):
        pad = np.pad(out, 1, mode="edge")
        out = (
            pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
            + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
            + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
        ) / 9.0
    return out


def temperature_advection_c_per_hr(
    u_ms: np.ndarray,
    v_ms: np.ndarray,
    temp_k: np.ndarray,
    lats_1d: np.ndarray,
    lons_1d: np.ndarray,
    smooth_passes: int = 1,
) -> np.ndarray:
    """Compute horizontal temperature advection -(u dT/dx + v dT/dy) in degC/hour."""
    t_arr = np.asarray(temp_k, dtype=np.float64)
    u_arr = np.asarray(u_ms, dtype=np.float64)
    v_arr = np.asarray(v_ms, dtype=np.float64)
    lats_arr = np.asarray(lats_1d, dtype=np.float64)
    lons_arr = np.asarray(lons_1d, dtype=np.float64)
    if lats_arr.ndim == 2:
        lats_arr = lats_arr[:, 0]
    if lons_arr.ndim == 2:
        lons_arr = lons_arr[0, :]
    lats_rad = np.radians(lats_arr)
    lons_rad = np.radians(lons_arr)

    dlat = np.gradient(lats_rad)[:, None]
    dlon = np.gradient(lons_rad)[None, :]
    dy = EARTH_RADIUS_M * dlat
    dx = EARTH_RADIUS_M * np.cos(lats_rad)[:, None] * dlon

    dT_dy, dT_dx = np.gradient(t_arr)
    dT_dy = dT_dy / dy
    dT_dx = dT_dx / dx

    adv_c_hr = -(u_arr * dT_dx + v_arr * dT_dy) * 3600.0
    if smooth_passes > 0:
        adv_c_hr = _boxcar_smooth(adv_c_hr, passes=smooth_passes)
    return adv_c_hr


def mslp_change_24h_hpa(
    mslp_curr_pa: np.ndarray,
    mslp_prev24_pa: np.ndarray,
    forecast_hour: int = 24,
) -> np.ndarray | None:
    """Compute 24-hour MSLP change in hPa; returns None when forecast_hour < 24."""
    if forecast_hour < 24:
        return None
    return (np.asarray(mslp_curr_pa, dtype=np.float64) - np.asarray(mslp_prev24_pa, dtype=np.float64)) / 100.0


def bulk_shear_kt(
    u_500_ms: np.ndarray,
    v_500_ms: np.ndarray,
    u_10m_ms: np.ndarray,
    v_10m_ms: np.ndarray,
) -> np.ndarray:
    """Approximate 0-6 km bulk shear as |V_500mb - V_10m| in knots."""
    du = np.asarray(u_500_ms, dtype=np.float64) - np.asarray(u_10m_ms, dtype=np.float64)
    dv = np.asarray(v_500_ms, dtype=np.float64) - np.asarray(v_10m_ms, dtype=np.float64)
    return np.hypot(du, dv) * MS_TO_KT


def lapse_rate_700_500_c_per_km(
    t_700: np.ndarray,
    t_500: np.ndarray,
    hgt_500_m: np.ndarray,
    hgt_700_m: np.ndarray,
) -> np.ndarray:
    """Compute 700-500 hPa environmental lapse rate in degC/km."""
    dz_km = np.clip((np.asarray(hgt_500_m, dtype=np.float64) - np.asarray(hgt_700_m, dtype=np.float64)) / 1000.0, 1e-3, None)
    return (np.asarray(t_700, dtype=np.float64) - np.asarray(t_500, dtype=np.float64)) / dz_km


def lcl_height_m(t_2m_c: np.ndarray, td_2m_c: np.ndarray) -> np.ndarray:
    """Approximate lifting condensation level height (m) as 125 * (T2m - Td2m), clipped >= 0."""
    t_arr = np.asarray(t_2m_c, dtype=np.float64)
    td_arr = np.minimum(np.asarray(td_2m_c, dtype=np.float64), t_arr)
    return np.clip(125.0 * (t_arr - td_arr), 0.0, None)


def heat_index_f(t_f: np.ndarray, rh_pct: np.ndarray, below_threshold: str = "transparent") -> np.ndarray:
    """NWS Rothfusz Heat Index (degF) for T >= 80 degF; below threshold returns NaN ('transparent') or T ('temperature')."""
    t = np.asarray(t_f, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)
    hi = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 6.83783e-3 * (t ** 2)
        - 5.481717e-2 * (rh ** 2)
        + 1.22874e-3 * (t ** 2) * rh
        + 8.5282e-4 * t * (rh ** 2)
        - 1.99e-6 * (t ** 2) * (rh ** 2)
    )
    below = t if below_threshold == "temperature" else np.nan
    return np.where(t >= 80.0, hi, below)


def wind_chill_f(t_f: np.ndarray, wind_mph: np.ndarray, below_threshold: str = "transparent") -> np.ndarray:
    """NWS Wind Chill (degF) for T <= 50 degF and V > 3 mph; below threshold returns NaN ('transparent') or T ('temperature')."""
    t = np.asarray(t_f, dtype=np.float64)
    v = np.clip(np.asarray(wind_mph, dtype=np.float64), 0.0, None)
    v_pow = np.power(np.maximum(v, 1e-6), 0.16)
    wc = 35.74 + 0.6215 * t - 35.75 * v_pow + 0.4275 * t * v_pow
    below = t if below_threshold == "temperature" else np.nan
    return np.where((t <= 50.0) & (v > 3.0), wc, below)


def apparent_temp_f(t_f: np.ndarray, rh_pct: np.ndarray, wind_mph: np.ndarray) -> np.ndarray:
    """Apparent Temperature (degF): Heat Index (T>=80F), Wind Chill (T<=50F & V>3mph), else T2m."""
    t = np.asarray(t_f, dtype=np.float64)
    hi = heat_index_f(t, rh_pct, below_threshold="temperature")
    wc = wind_chill_f(t, wind_mph, below_threshold="temperature")
    v = np.clip(np.asarray(wind_mph, dtype=np.float64), 0.0, None)
    return np.where(t >= 80.0, hi, np.where((t <= 50.0) & (v > 3.0), wc, t))
