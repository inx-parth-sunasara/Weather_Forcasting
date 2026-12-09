"""Shared HAFS storm-following renderer (extracted from build_hafs_pilot_b.py)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cfgrib
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.gridliner import LATITUDE_FORMATTER, LONGITUDE_FORMATTER
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import xarray as xr
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from weather_pipeline.visualization.map_renderer import MapRenderer


def open_first_da(path: Path) -> xr.DataArray:
    """Open the first DataArray in a single-record GRIB2 file using cfgrib."""
    dss = cfgrib.open_datasets(str(path), backend_kwargs={"indexpath": ""})
    for ds in dss:
        for v in ds.data_vars:
            return ds[v]
    raise RuntimeError(f"No data_vars in {path}")


def build_colortable_cmap_norm(
    colortables_cfg: Dict[str, Any],
    pal_id: str,
    under_white: bool,
    vmax: Optional[float] = None,
) -> Tuple[mcolors.ListedColormap, mcolors.BoundaryNorm]:
    """Build discrete ListedColormap and BoundaryNorm from `colortables.yaml` stops or levels/colors."""
    ct_cfg = colortables_cfg[pal_id]
    if "stops" in ct_cfg:
        stops = ct_cfg["stops"]
        eff_vmax = float(vmax) if vmax is not None else float(ct_cfg.get("vmax", stops[-1][0]))
        bounds = [float(s[0]) for s in stops] + [eff_vmax]
        colors = [s[1] for s in stops]
    elif "levels_range" in ct_cfg and "colors" in ct_cfg:
        colors = list(ct_cfg["colors"])
        lr_vmin, lr_vmax, _ = ct_cfg["levels_range"]
        bounds = list(np.linspace(float(lr_vmin), float(lr_vmax), len(colors) + 1))
    elif "levels" in ct_cfg and "colors" in ct_cfg:
        bounds = [float(x) for x in ct_cfg["levels"]]
        colors = list(ct_cfg["colors"])
        if len(bounds) == len(colors):
            eff_vmax = float(vmax) if vmax is not None else float(ct_cfg.get("vmax", bounds[-1] + 5.0))
            bounds = bounds + [eff_vmax]
    else:
        raise KeyError(f"Colortable '{pal_id}' missing 'stops' or 'levels'/'levels_range'+'colors'")
    cmap = mcolors.ListedColormap(colors)
    if under_white:
        cmap.set_under("#ffffff", alpha=0.0)
    cmap.set_over(colors[-1])
    norm = mcolors.BoundaryNorm(bounds, cmap.N, clip=False)
    return cmap, norm


def nan_safe_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    mask = np.isfinite(arr)
    if mask.all():
        return gaussian_filter(arr, sigma=sigma)
    filled = np.where(mask, arr, 0.0)
    weights = gaussian_filter(mask.astype(float), sigma=sigma)
    smooth = gaussian_filter(filled, sigma=sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(weights > 0.01, smooth / weights, np.nan)
    return out


def normalize_lons_continuous(lons: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return continuous longitudes in [0, 360) or [-180, 180) and central longitude."""
    lons_360 = np.where(lons < 0, lons + 360.0, lons)
    lon_min = float(np.nanmin(lons_360))
    lon_max = float(np.nanmax(lons_360))
    if lon_max - lon_min > 180.0:
        lons_cont = np.where(lons_360 > 180.0, lons_360 - 360.0, lons_360)
    else:
        lons_cont = lons_360
    lon_center = float(0.5 * (np.nanmin(lons_cont) + np.nanmax(lons_cont)))
    return lons_cont, lon_center


def plot_hl_markers(ax, lons2d: np.ndarray, lats2d: np.ndarray, mslp_hpa: np.ndarray, central_lon: float) -> None:
    """Plot H and L pressure centers inside interior of storm domain."""
    ny, nx = mslp_hpa.shape
    margin_y = max(10, ny // 12)
    margin_x = max(10, nx // 12)
    interior = mslp_hpa[margin_y:-margin_y, margin_x:-margin_x]
    if not np.isfinite(interior).any():
        return
    win = max(25, min(ny, nx) // 6)
    min_filt = minimum_filter(np.where(np.isfinite(mslp_hpa), mslp_hpa, 9999.0), size=win)
    max_filt = maximum_filter(np.where(np.isfinite(mslp_hpa), mslp_hpa, -9999.0), size=win)

    l_locs = np.argwhere((mslp_hpa == min_filt) & (mslp_hpa < 1012.0))
    h_locs = np.argwhere((mslp_hpa == max_filt) & (mslp_hpa > 1014.0))

    plotted_l = 0
    for r, c in l_locs:
        if r < margin_y or r >= ny - margin_y or c < margin_x or c >= nx - margin_x:
            continue
        val = mslp_hpa[r, c]
        ax.text(
            lons2d[r, c], lats2d[r, c], f"L\n{val:.0f}",
            color="#c41e1e", fontsize=11, fontweight="bold", ha="center", va="center",
            transform=ccrs.PlateCarree(),
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.65),
            zorder=8,
        )
        plotted_l += 1
        if plotted_l >= 3:
            break

    plotted_h = 0
    for r, c in h_locs:
        if r < margin_y or r >= ny - margin_y or c < margin_x or c >= nx - margin_x:
            continue
        val = mslp_hpa[r, c]
        ax.text(
            lons2d[r, c], lats2d[r, c], f"H\n{val:.0f}",
            color="#1050a8", fontsize=11, fontweight="bold", ha="center", va="center",
            transform=ccrs.PlateCarree(),
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.65),
            zorder=8,
        )
        plotted_h += 1
        if plotted_h >= 2:
            break


def load_wind_barbs(
    raw_atm: Path,
    model_id: str,
    cycle: str,
    fh: int,
    barbs_cfg: Optional[dict],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Load U/V wind barbs (in knots) from pilot-format GRIB2 cache files."""
    if not barbs_cfg:
        return None, None
    levels = barbs_cfg.get("levels") or []
    u_list, v_list = [], []
    for lvl in levels:
        tag = lvl.strip().replace(" ", "_")
        up = raw_atm / f"{model_id}_{cycle}_f{fh:03d}_UGRD_{tag}.grib2"
        vp = raw_atm / f"{model_id}_{cycle}_f{fh:03d}_VGRD_{tag}.grib2"
        if up.exists() and vp.exists():
            u_list.append(open_first_da(up).values * 1.943844)
            v_list.append(open_first_da(vp).values * 1.943844)
    if not u_list:
        return None, None
    if len(u_list) == 1:
        return u_list[0], v_list[0]
    return np.nanmean(np.stack(u_list, axis=0), axis=0), np.nanmean(np.stack(v_list, axis=0), axis=0)


def render_hafs_frame(
    out_png: Path,
    field: np.ndarray,
    lons2d: np.ndarray,
    lats2d: np.ndarray,
    contour_field: Optional[np.ndarray],
    cmap,
    norm,
    ticks: list,
    unit: str,
    title: str,
    cycle: str,
    fhour: int,
    under_white: bool,
    vmin: float,
    region_cfg: dict,
    model_id: str = "hafsa",
    branding_cfg: Optional[dict] = None,
    layer_cfg: Optional[dict] = None,
    mslp_for_stats: Optional[np.ndarray] = None,
    u_kt: Optional[np.ndarray] = None,
    v_kt: Optional[np.ndarray] = None,
    fixed_extent: Optional[tuple] = None,
    subtitle_tag: Optional[str] = "Pilot (sample storm)",
) -> None:
    """Render one HAFS storm-following frame with inscribed storm box, overlays, and Spartan branding."""
    lons_cont, lon_center = normalize_lons_continuous(lons2d)
    if float(np.nanmean(lons_cont[:, 0])) < float(np.nanmean(lons_cont[:, -1])):
        lon_left = float(np.nanmax(lons_cont[:, 0]))
        lon_right = float(np.nanmin(lons_cont[:, -1]))
    else:
        lon_left = float(np.nanmax(lons_cont[:, -1]))
        lon_right = float(np.nanmin(lons_cont[:, 0]))
    lat_edge0 = float(np.nanmean(lats2d[0, :]))
    lat_edge1 = float(np.nanmean(lats2d[-1, :]))
    if lat_edge0 < lat_edge1:
        lat_bot = float(np.nanmax(lats2d[0, :]))
        lat_top = float(np.nanmin(lats2d[-1, :]))
    else:
        lat_bot = float(np.nanmax(lats2d[-1, :]))
        lat_top = float(np.nanmin(lats2d[0, :]))
    lon_in_min, lon_in_max = min(lon_left, lon_right), max(lon_left, lon_right)
    lat_in_min, lat_in_max = min(lat_bot, lat_top), max(lat_bot, lat_top)

    if fixed_extent is not None:
        lon_min, lon_max, lat_min, lat_max = fixed_extent
        lon_center = 0.5 * (lon_min + lon_max)
    else:
        box_w = float(region_cfg.get("storm_box_width_deg", 8.0))
        box_h = float(region_cfg.get("storm_box_height_deg", 6.0))
        lon_c = 0.5 * (lon_in_min + lon_in_max)
        lat_c = 0.5 * (lat_in_min + lat_in_max)
        half_w = min(0.5 * box_w, 0.5 * (lon_in_max - lon_in_min))
        half_h = min(0.5 * box_h, 0.5 * (lat_in_max - lat_in_min))
        lon_min = max(lon_in_min, lon_c - half_w)
        lon_max = min(lon_in_max, lon_min + 2.0 * half_w)
        lon_min = max(lon_in_min, lon_max - 2.0 * half_w)
        lat_min = max(lat_in_min, lat_c - half_h)
        lat_max = min(lat_in_max, lat_min + 2.0 * half_h)
        lat_min = max(lat_in_min, lat_max - 2.0 * half_h)
        lon_center = 0.5 * (lon_min + lon_max)

    fig_cfg = region_cfg.get("figure", {})
    figsize = tuple(fig_cfg.get("figsize", [14.0, 10.5]))
    axes_rect = list(fig_cfg.get("axes", [0.05, 0.06, 0.82, 0.82]))
    show_hl = bool(region_cfg.get("show_hl_markers", False))
    grat_cfg = region_cfg.get("graticule", {})
    dlon = int(grat_cfg.get("interval_deg_lon", 1))
    dlat = int(grat_cfg.get("interval_deg_lat", 1))

    proj = ccrs.Mercator(central_longitude=lon_center)
    fig = plt.figure(figsize=figsize, dpi=100, facecolor="white")
    ax = fig.add_axes(axes_rect, projection=proj)
    ax.set_extent([lon_min, lon_max, lat_min, lat_max], crs=ccrs.PlateCarree())
    ax.set_aspect("auto")
    ax.set_facecolor("#ffffff")

    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f2f4f6", edgecolor="none", zorder=1)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.7, edgecolor="#333333", zorder=4)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4, edgecolor="#666666", zorder=4)

    plot_field = np.ma.masked_less(field, vmin) if under_white else field
    pm = ax.pcolormesh(
        lons_cont, lats2d, plot_field,
        cmap=cmap, norm=norm, shading="auto",
        transform=ccrs.PlateCarree(), zorder=2,
    )

    layer_cfg = layer_cfg or {}
    contours_cfg = layer_cfg.get("contours") or {}
    barbs_cfg = layer_cfg.get("barbs") or {}
    overlays_list = layer_cfg.get("overlays") or []

    if contour_field is not None and np.isfinite(contour_field).any() and any("contour" in o for o in overlays_list):
        c_smooth = nan_safe_gaussian(contour_field, sigma=2.5)
        c_step = float(contours_cfg.get("interval", 2.0))
        cmin = np.floor(np.nanmin(c_smooth) / c_step) * c_step
        cmax = np.ceil(np.nanmax(c_smooth) / c_step) * c_step
        levels = np.arange(cmin, cmax + c_step * 0.5, c_step)
        if len(levels) > 0:
            cs = ax.contour(
                lons_cont, lats2d, c_smooth, levels=levels,
                colors="#222222", linewidths=0.75,
                transform=ccrs.PlateCarree(), zorder=5,
            )
            ax.clabel(cs, inline=True, fontsize=7.5, fmt="%d")
        if show_hl:
            plot_hl_markers(ax, lons_cont, lats2d, c_smooth, lon_center)

    if u_kt is not None and v_kt is not None and "wind_barbs" in overlays_list:
        in_box = (lons_cont >= lon_min) & (lons_cont <= lon_max) & (lats2d >= lat_min) & (lats2d <= lat_max)
        ny_box = max(20, int(np.sqrt(np.sum(in_box))))
        target_cnt = int(barbs_cfg.get("target_count", 18))
        step = max(1, ny_box // target_cnt)
        ax.barbs(
            lons_cont[::step, ::step], lats2d[::step, ::step],
            u_kt[::step, ::step], v_kt[::step, ::step],
            length=float(barbs_cfg.get("length", 4.8)),
            linewidth=float(barbs_cfg.get("linewidth", 0.5)),
            barbcolor=str(barbs_cfg.get("color", "#1a1a1a")),
            sizes=dict(emptybarb=0.08),
            transform=ccrs.PlateCarree(), zorder=6,
        )

    gl = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        linewidth=float(grat_cfg.get("width", 0.45)),
        linestyle=":",
        color=str(grat_cfg.get("color", "gray")),
        alpha=float(grat_cfg.get("alpha", 0.6)),
        zorder=7,
    )
    gl.top_labels = False
    gl.right_labels = False
    x_ticks = np.arange(np.ceil(lon_min), np.floor(lon_max) + 1, dlon)
    y_ticks = np.arange(np.ceil(lat_min), np.floor(lat_max) + 1, dlat)
    gl.xlocator = mticker.FixedLocator(x_ticks)
    gl.ylocator = mticker.FixedLocator(y_ticks)
    gl.xformatter = LONGITUDE_FORMATTER
    gl.yformatter = LATITUDE_FORMATTER
    gl.xlabel_style = {"size": 8.5, "color": "#222222"}
    gl.ylabel_style = {"size": 8.5, "color": "#222222"}

    cax = fig.add_axes([0.89, 0.06, 0.022, 0.82])
    cb = fig.colorbar(pm, cax=cax, orientation="vertical", extend="max")
    cb.set_ticks(ticks)
    cb.set_label(unit, fontsize=9)
    cb.ax.tick_params(labelsize=8)

    init_dt = datetime.strptime(cycle, "%Y%m%d_%Hz").replace(tzinfo=timezone.utc)
    valid_dt = init_dt + timedelta(hours=fhour)
    subtitle_parts = [
        f"Init: {init_dt.strftime('%Hz %b %d %Y')}",
        f"Forecast: F{fhour:03d}",
        f"Valid: {valid_dt.strftime('%Hz %a %b %d %Y')}",
    ]
    if subtitle_tag:
        subtitle_parts.append(subtitle_tag)
    subtitle = "  |  ".join(subtitle_parts)
    brand_url = (branding_cfg or {}).get("brand_url", "WWW.SPARTANWEATHER.COM")
    MapRenderer.add_titles(fig, title=title, subtitle=subtitle, brand=brand_url)
    MapRenderer.add_branding(fig, ax, model_id=model_id, branding_cfg=branding_cfg)

    if bool(layer_cfg.get("header_stats", False)) and mslp_for_stats is not None:
        in_box = (lons_cont >= lon_min) & (lons_cont <= lon_max) & (lats2d >= lat_min) & (lats2d <= lat_max)
        if np.any(in_box):
            min_mslp = float(np.nanmin(mslp_for_stats[in_box]))
            max_wind = float(np.nanmax(field[in_box]))
            fig.text(
                0.87, 0.892,
                f"Min MSLP: {min_mslp:.1f} mb | Max Wind: {max_wind:.1f} kt",
                fontsize=9.5, fontweight="bold", color="#1a5fb4", ha="right",
            )

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=100, facecolor="white")
    plt.close(fig)


def sample_qc_points(field: np.ndarray, lons2d: np.ndarray, lats2d: np.ndarray, pick_max: bool = False):
    ny, nx = field.shape
    pts = []
    coords = [
        ("C", ny // 2, nx // 2),
        ("NW_in", ny // 4, nx // 4),
        ("NE_in", ny // 4, 3 * nx // 4),
        ("SW_in", 3 * ny // 4, nx // 4),
        ("SE_in", 3 * ny // 4, 3 * nx // 4),
    ]
    if pick_max and np.isfinite(field).any():
        r_max, c_max = np.unravel_index(int(np.nanargmax(field)), field.shape)
        pts.append(("storm_max", float(lats2d[r_max, c_max]), float(lons2d[r_max, c_max]), float(field[r_max, c_max])))
    for name, r, c in coords:
        pts.append((name, float(lats2d[r, c]), float(lons2d[r, c]), float(field[r, c])))
    return pts
