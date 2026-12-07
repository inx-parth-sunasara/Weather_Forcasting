"""Reusable contour-overlay utility for MSLP isobars and upper-air height contours."""

from __future__ import annotations

from typing import Tuple, Optional, Dict, Any

import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects
import numpy as np
from PIL import Image

from ..core.logging import get_logger

logger = get_logger(__name__)


class ContourOverlay:
    """Draws labeled isobar/isohypse contour overlays onto Cartopy axes or RGBA buffers."""

    @staticmethod
    def normalize_hpa(mslp_values: np.ndarray) -> np.ndarray:
        """Convert Pa to hPa if values appear to be in Pascals."""
        if np.nanmax(mslp_values) > 2000.0:
            return mslp_values / 100.0
        return mslp_values

    @staticmethod
    def gaussian_smooth_2d(values: np.ndarray, sigma: float = 1.8) -> np.ndarray:
        """Pure-NumPy separable 2D Gaussian smoothing (no scipy dependency)."""
        if sigma <= 0.0:
            return values
        radius = max(1, int(np.ceil(3.0 * sigma)))
        x = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (x / sigma) ** 2)
        kernel /= kernel.sum()

        arr = np.asarray(values, dtype=np.float64)
        # Smooth along axis 1 (columns)
        padded_x = np.pad(arr, ((0, 0), (radius, radius)), mode="edge")
        smoothed_x = np.apply_along_axis(lambda row: np.convolve(row, kernel, mode="valid"), axis=1, arr=padded_x)
        # Smooth along axis 0 (rows)
        padded_y = np.pad(smoothed_x, ((radius, radius), (0, 0)), mode="edge")
        smoothed_xy = np.apply_along_axis(lambda col: np.convolve(col, kernel, mode="valid"), axis=0, arr=padded_y)
        return smoothed_xy

    @staticmethod
    def boxcar_smooth_2d(values: np.ndarray, passes: int = 1) -> np.ndarray:
        """Pure-NumPy 3x3 boxcar smoothing repeated `passes` times (display only)."""
        arr = np.asarray(values, dtype=np.float64)
        for _ in range(max(0, int(passes))):
            padded = np.pad(arr, 1, mode="edge")
            arr = (
                padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
                + padded[1:-1, :-2] + padded[1:-1, 1:-1] + padded[1:-1, 2:]
                + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
            ) / 9.0
        return arr

    @staticmethod
    def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        r_km = 6371.0
        p1, p2 = np.radians(lat1), np.radians(lat2)
        dp = np.radians(lat2 - lat1)
        dl = np.radians(lon2 - lon1)
        a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
        return float(2.0 * r_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))

    @classmethod
    def draw_mslp_isobars(
        cls,
        ax: plt.Axes,
        lons: np.ndarray,
        lats: np.ndarray,
        mslp_values: np.ndarray,
        interval_hpa: float = 4.0,
        color: str = "#111111",
        linewidth: float = 0.85,
        fontsize: float = 7.5,
        zorder: int = 5,
        smooth_sigma: float = 1.8,
        smooth_passes: int = 0,
        inline_labels: bool = True,
    ):
        """Draw labeled smoothed MSLP isobars every `interval_hpa` (default 4 hPa) on a GeoAxes."""
        hpa = cls.normalize_hpa(mslp_values)
        if smooth_passes > 0:
            hpa = cls.boxcar_smooth_2d(hpa, passes=smooth_passes)
        if smooth_sigma > 0.0:
            hpa = cls.gaussian_smooth_2d(hpa, sigma=smooth_sigma)
        vmin = float(np.floor(np.nanmin(hpa) / interval_hpa) * interval_hpa)
        vmax = float(np.ceil(np.nanmax(hpa) / interval_hpa) * interval_hpa)
        levels = np.arange(vmin, vmax + interval_hpa, interval_hpa)

        cs = ax.contour(
            lons,
            lats,
            hpa,
            levels=levels,
            colors=color,
            linewidths=linewidth,
            transform=ccrs.PlateCarree(),
            zorder=zorder,
        )
        lbl_texts = ax.clabel(
            cs,
            levels=levels,
            inline=inline_labels,
            inline_spacing=4,
            fmt="%d",
            fontsize=fontsize,
            colors=color,
        )
        if not inline_labels and lbl_texts:
            stroke = [path_effects.withStroke(linewidth=2.2, foreground="#ffffff")]
            for t in lbl_texts:
                t.set_path_effects(stroke)
        return cs, lbl_texts, hpa

    @classmethod
    def render_mslp_rgba(
        cls,
        lons: np.ndarray,
        lats: np.ndarray,
        mslp_values: np.ndarray,
        region_cfg: Dict[str, Any],
        interval_hpa: float = 4.0,
        color: str = "#111111",
        linewidth: float = 0.85,
        fontsize: float = 7.5,
    ) -> Image.Image:
        """Render labeled MSLP isobars onto a transparent full-canvas RGBA image for fast compositing."""
        from .map_renderer import MapRenderer

        fig_cfg = region_cfg.get("figure", {})
        dpi = int(fig_cfg.get("dpi", 150))

        fig, ax = MapRenderer.create_map(region_cfg, show_latlon_ticks=False)
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        cls.draw_mslp_isobars(
            ax=ax,
            lons=lons,
            lats=lats,
            mslp_values=mslp_values,
            interval_hpa=interval_hpa,
            color=color,
            linewidth=linewidth,
            fontsize=fontsize,
        )

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        rgba_im = Image.fromarray(buf, mode="RGBA").copy()
        plt.close(fig)
        return rgba_im

    @classmethod
    def render_overlay_rgba(
        cls,
        region_cfg: Dict[str, Any],
        lons: np.ndarray,
        lats: np.ndarray,
        mslp_values: Optional[np.ndarray] = None,
        height_values: Optional[np.ndarray] = None,
        height_interval: float = 12.0,
        u_wind: Optional[np.ndarray] = None,
        v_wind: Optional[np.ndarray] = None,
        draw_hl: bool = False,
        barb_step: int = 12,
        draw_barbs: bool = True,
        draw_streamlines: bool = False,
        streamline_density: Tuple[float, float] = (2.0, 2.0),
        streamline_color: str = "royalblue",
        streamline_linewidth: float = 1.0,
        speed_values: Optional[np.ndarray] = None,
        speed_contour_levels: Optional[List[float]] = None,
        smooth_sigma: float = 1.8,
        smooth_passes: int = 0,
        hl_min_separation_km: float = 800.0,
        same_contour_max_km: float = 1000.0,
        max_surface_height_m: Optional[float] = 1500.0,
        hgt_values: Optional[np.ndarray] = None,
        clabel_edge_margin_px: int = 25,
        grid_proj: Optional[Dict[str, Any]] = None,
    ) -> Image.Image:
        """Render MSLP isobars + H/L markers, height contours, and/or wind barbs onto transparent RGBA."""
        from .map_renderer import MapRenderer

        fig, ax = MapRenderer.create_map(region_cfg, show_latlon_ticks=False)
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)
        for spine in ax.spines.values():
            spine.set_visible(False)

        mslp_lbl_texts = []
        hl_texts = []
        if mslp_values is not None:
            # Stride dense grids (e.g. 3km HRRR) to ~250px height for fast isobar & H/L rendering
            c_step = max(1, mslp_values.shape[0] // 260)
            mslp_c = mslp_values[::c_step, ::c_step]
            lons_c = lons[::c_step, ::c_step] if lons.ndim == 2 else lons[::c_step]
            lats_c = lats[::c_step, ::c_step] if lats.ndim == 2 else lats[::c_step]
            eff_sigma = smooth_sigma / c_step if c_step > 1 else smooth_sigma

            _, mslp_lbl_texts, hpa = cls.draw_mslp_isobars(
                ax=ax,
                lons=lons_c,
                lats=lats_c,
                mslp_values=mslp_c,
                interval_hpa=4.0,
                smooth_sigma=eff_sigma,
                smooth_passes=smooth_passes,
                inline_labels=not draw_hl,
            )
            if draw_hl:
                bounds = region_cfg["bounds"]
                lat_2d = lats_c if lats_c.ndim == 2 else lats_c[:, None]
                lon_2d = lons_c if lons_c.ndim == 2 else lons_c[None, :]
                mask_box = (
                    (lat_2d > bounds["lat_min"] + 1.0)
                    & (lat_2d < bounds["lat_max"] - 1.0)
                    & (lon_2d > bounds["lon_min"] + 1.2)
                    & (lon_2d < bounds["lon_max"] - 1.2)
                )
                pad_w = 22
                is_limited_area = bool(grid_proj and grid_proj.get("gridType") != "regular_ll")
                mask_edge = np.zeros_like(mask_box, dtype=bool)
                if is_limited_area and hpa.shape[0] > 2 * pad_w + 2 and hpa.shape[1] > 2 * pad_w + 2:
                    mask_edge[pad_w:-pad_w, pad_w:-pad_w] = True
                else:
                    mask_edge[:] = True
                mask_terrain = np.ones_like(mask_box, dtype=bool)
                if hgt_values is not None and max_surface_height_m is not None:
                    hgt_c = hgt_values[::c_step, ::c_step]
                    mask_terrain = hgt_c <= float(max_surface_height_m)
                padded_max = np.pad(hpa, pad_w, mode="edge")
                padded_min = np.pad(hpa, pad_w, mode="edge")
                win_max = np.lib.stride_tricks.sliding_window_view(padded_max, (2 * pad_w + 1, 2 * pad_w + 1)).max(axis=(-2, -1))
                win_min = np.lib.stride_tricks.sliding_window_view(padded_min, (2 * pad_w + 1, 2 * pad_w + 1)).min(axis=(-2, -1))
                local_max = (hpa == win_max) & mask_box & mask_edge & mask_terrain & (hpa > 1018.0)
                local_min = (hpa == win_min) & mask_box & mask_edge & mask_terrain & (hpa < 1012.0)

                def _same_closed_contour(iy1: int, ix1: int, iy2: int, ix2: int, is_high: bool) -> bool:
                    """True if (iy1,ix1) and (iy2,ix2) lie in the same connected 4-hPa contour interior."""
                    if is_high:
                        thr = np.floor(min(float(hpa[iy1, ix1]), float(hpa[iy2, ix2])) / 4.0) * 4.0
                        mask = hpa >= thr
                    else:
                        thr = np.ceil(max(float(hpa[iy1, ix1]), float(hpa[iy2, ix2])) / 4.0) * 4.0
                        mask = hpa <= thr
                    if not (mask[iy1, ix1] and mask[iy2, ix2]):
                        return False
                    # BFS flood fill from (iy1, ix1) within mask
                    H_m, W_m = mask.shape
                    seen = np.zeros((H_m, W_m), dtype=bool)
                    stack = [(iy1, ix1)]
                    seen[iy1, ix1] = True
                    while stack:
                        cy, cx = stack.pop()
                        if cy == iy2 and cx == ix2:
                            return True
                        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                            ny, nx = cy + dy, cx + dx
                            if 0 <= ny < H_m and 0 <= nx < W_m and not seen[ny, nx] and mask[ny, nx]:
                                seen[ny, nx] = True
                                stack.append((ny, nx))
                    return False

                def _select_spaced(pts, vals, reverse=True, min_km=hl_min_separation_km, limit=4):
                    ordered = sorted(pts, key=lambda p: float(vals[p[0], p[1]]), reverse=reverse)
                    chosen = []
                    for iy, ix in ordered:
                        la = float(lats_c[iy, ix]) if lats_c.ndim == 2 else float(lats_c[iy])
                        lo = float(lons_c[iy, ix]) if lons_c.ndim == 2 else float(lons_c[ix])
                        if not all(cls._haversine_km(la, lo, cla, clo) >= min_km for _, _, cla, clo in chosen):
                            continue
                        if any(
                            cls._haversine_km(la, lo, cla, clo) <= same_contour_max_km
                            and _same_closed_contour(iy, ix, ciy, cix, is_high=reverse)
                            for ciy, cix, cla, clo in chosen
                        ):
                            continue
                        chosen.append((iy, ix, la, lo))
                        if len(chosen) >= limit:
                            break
                    return chosen

                hl_stroke = [path_effects.withStroke(linewidth=2.5, foreground="#111111")]
                val_stroke = [path_effects.withStroke(linewidth=1.8, foreground="#111111")]
                for iy, ix, la, lo in _select_spaced(np.argwhere(local_max), hpa, reverse=True):
                    hl_texts.append(ax.text(lo, la, "H", color="#38b6ff", fontsize=24, fontweight="bold",
                            ha="center", va="center", transform=ccrs.PlateCarree(), zorder=8, path_effects=hl_stroke))
                    hl_texts.append(ax.text(lo, la + 1.15, f"{hpa[iy, ix]:.0f}", color="#38b6ff", fontsize=12, fontweight="bold",
                            ha="center", va="bottom", transform=ccrs.PlateCarree(), zorder=8, path_effects=val_stroke))
                for iy, ix, la, lo in _select_spaced(np.argwhere(local_min), hpa, reverse=False):
                    hl_texts.append(ax.text(lo, la, "L", color="#ef2b2d", fontsize=24, fontweight="bold",
                            ha="center", va="center", transform=ccrs.PlateCarree(), zorder=8, path_effects=hl_stroke))
                    hl_texts.append(ax.text(lo, la + 1.15, f"{hpa[iy, ix]:.0f}", color="#ef2b2d", fontsize=12, fontweight="bold",
                            ha="center", va="bottom", transform=ccrs.PlateCarree(), zorder=8, path_effects=val_stroke))

        if height_values is not None:
            dam = height_values / 10.0 if np.nanmax(height_values) > 2000.0 else height_values
            vmin = float(np.floor(np.nanmin(dam) / height_interval) * height_interval)
            vmax = float(np.ceil(np.nanmax(dam) / height_interval) * height_interval)
            levels = np.arange(vmin, vmax + height_interval, height_interval)
            cs = ax.contour(lons, lats, dam, levels=levels, colors="#111111", linewidths=0.85,
                            transform=ccrs.PlateCarree(), zorder=5)
            ax.clabel(cs, levels=levels, inline=True, inline_spacing=4, fmt="%d", fontsize=7.5, colors="#111111")

        if speed_values is not None and speed_contour_levels:
            c_step = max(1, speed_values.shape[0] // 260)
            spd_c = speed_values[::c_step, ::c_step]
            lons_c = lons[::c_step, ::c_step] if lons.ndim == 2 else lons[::c_step]
            lats_c = lats[::c_step, ::c_step] if lats.ndim == 2 else lats[::c_step]
            cs_spd = ax.contour(
                lons_c, lats_c, spd_c, levels=speed_contour_levels,
                colors="white", linewidths=0.3, transform=ccrs.PlateCarree(), zorder=5,
            )
            ax.clabel(cs_spd, inline=True, inline_spacing=0, fontsize=7.5, fmt="%1.0f", colors="black")

        if u_wind is not None and v_wind is not None and (draw_barbs or draw_streamlines):
            from ..processing.grib_reader import GribReader
            u_rot, v_rot = GribReader.rotate_uv_to_earth(u_wind, v_wind, lons, grid_proj=grid_proj)
            if draw_streamlines:
                bounds = region_cfg["bounds"]
                if lons.ndim == 2 or lats.ndim == 2:
                    from scipy.spatial import cKDTree
                    lon_reg = np.linspace(float(bounds["lon_min"]), float(bounds["lon_max"]), 180)
                    lat_reg = np.linspace(float(bounds["lat_min"]), float(bounds["lat_max"]), 110)
                    L_reg, A_reg = np.meshgrid(lon_reg, lat_reg)
                    pts_src = np.column_stack([lons.ravel(), lats.ravel()])
                    tree = cKDTree(pts_src)
                    dist, idx = tree.query(np.column_stack([L_reg.ravel(), A_reg.ravel()]))
                    u_reg = u_rot.ravel()[idx].reshape(L_reg.shape)
                    v_reg = v_rot.ravel()[idx].reshape(L_reg.shape)
                    max_d = 0.25
                    oob = dist.reshape(L_reg.shape) > max_d
                    u_reg = np.where(oob, np.nan, u_reg)
                    v_reg = np.where(oob, np.nan, v_reg)
                    x_s, y_s, u_s, v_s = lon_reg, lat_reg, u_reg, v_reg
                else:
                    x_s, y_s, u_s, v_s = lons, lats, u_rot, v_rot
                    if y_s.size > 1 and y_s[1] < y_s[0]:
                        y_s = y_s[::-1]
                        u_s = u_s[::-1, :]
                        v_s = v_s[::-1, :]
                ax.streamplot(
                    x_s, y_s, u_s, v_s,
                    density=list(streamline_density),
                    linewidth=float(streamline_linewidth),
                    color=streamline_color,
                    transform=ccrs.PlateCarree(),
                    zorder=6,
                )
            if draw_barbs:
                # Convert m/s to knots (* 1.94384)
                u_kt = u_rot * 1.94384
                v_kt = v_rot * 1.94384
                if lons.ndim == 1 and lats.ndim == 1:
                    LONS, LATS = np.meshgrid(lons, lats)
                else:
                    LONS, LATS = lons, lats
                ax.barbs(
                    LONS[::barb_step, ::barb_step], LATS[::barb_step, ::barb_step],
                    u_kt[::barb_step, ::barb_step], v_kt[::barb_step, ::barb_step],
                    length=5.0, linewidth=0.55, color="#111111",
                    sizes=dict(emptybarb=0.05, spacing=0.18, height=0.4),
                    transform=ccrs.PlateCarree(), zorder=6,
                )

        fig.canvas.draw()
        if mslp_lbl_texts:
            renderer = fig.canvas.get_renderer()
            ax_box = ax.get_window_extent(renderer)
            hl_boxes = [t.get_window_extent(renderer).padded(4.0) for t in hl_texts]
            changed = False
            for txt in mslp_lbl_texts:
                tb = txt.get_window_extent(renderer)
                if (
                    tb.x0 < ax_box.x0 + clabel_edge_margin_px
                    or tb.x1 > ax_box.x1 - clabel_edge_margin_px
                    or tb.y0 < ax_box.y0 + clabel_edge_margin_px
                    or tb.y1 > ax_box.y1 - clabel_edge_margin_px
                    or any(tb.overlaps(hb) for hb in hl_boxes)
                ):
                    txt.set_visible(False)
                    changed = True
            if changed:
                fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        rgba_im = Image.fromarray(buf, mode="RGBA").copy()
        plt.close(fig)
        return rgba_im
