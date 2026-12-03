"""High-speed static overlay + direct raster LUT renderer (< 1.5s per frame)."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import cartopy.crs as ccrs
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .map_renderer import MapRenderer, _get_land_geometry
from .styles import get_temperature_cmap
from ..core.logging import get_logger

logger = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OVERLAY_CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "overlays"


def _find_font(bold: bool = False, size: int = 12) -> ImageFont.FreeTypeFont:
    fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    bundled = Path(__file__).resolve().parent / "assets" / "fonts" / fname
    if bundled.exists():
        return ImageFont.truetype(str(bundled), size=size)
    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    fpath = mpl_ttf / fname
    if fpath.exists():
        return ImageFont.truetype(str(fpath), size=size)
    return ImageFont.load_default()


class FastTemperatureRenderer:
    """Renders 2m temperature maps via cached static overlay + direct raster LUT."""

    _MEM_CACHE: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _build_cache_key(
        model_id: str,
        region_cfg: Dict[str, Any],
        branding_cfg: Optional[Dict[str, Any]],
        colortable_key: str,
        stops: List[Any],
        line_style: str = "default",
        title_text: Optional[str] = None,
        cbar_ticks: Optional[List[float]] = None,
        under_white: bool = False,
        ct_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        scoped_branding = None
        if branding_cfg:
            scoped_branding = {
                k: v for k, v in branding_cfg.items() if k != "models"
            }
            scoped_branding["model_cfg"] = (branding_cfg.get("models") or {}).get(model_id, {})
        payload = {
            "model_id": model_id,
            "bounds": region_cfg.get("bounds"),
            "projection": region_cfg.get("projection"),
            "figure": region_cfg.get("figure"),
            "branding": scoped_branding,
            "colortable_key": colortable_key,
            "line_style": line_style,
            "title_text": title_text,
            "cbar_ticks": cbar_ticks,
            "under_white": under_white,
            "stops_len": len(stops),
            "stops_ends": [stops[0], stops[-1]] if stops else [],
            "ct_levels": (ct_meta or {}).get("levels"),
            "ct_colors_len": len((ct_meta or {}).get("colors", [])),
        }
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]
        return f"{model_id}_{colortable_key}_{digest}"

    @staticmethod
    def compute_station_label_points(
        region_cfg: Dict[str, Any],
        ax: plt.Axes,
        x0: int, y0: int, x1: int, y1: int,
        line_style: str = "default",
        model_id: str = "gfs",
        branding_cfg: Optional[Dict[str, Any]] = None,
    ) -> np.ndarray:
        """Precompute station label pixel coordinates evenly spaced on screen."""
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        map_w = x1 - x0
        map_h = y1 - y0
        total_x = xlim[1] - xlim[0]
        total_y = ylim[1] - ylim[0]

        n_cols = 21 if line_style == "pivotal_style" else 15
        n_rows = 12 if line_style == "pivotal_style" else 9
        margin_x = total_x * 0.03
        margin_y = total_y * 0.04
        px_xs = np.linspace(xlim[0] + margin_x, xlim[1] - margin_x, n_cols)
        py_ys = np.linspace(ylim[0] + margin_y, ylim[1] - margin_y, n_rows)
        PX, PY = np.meshgrid(px_xs, py_ys)

        pc = ccrs.PlateCarree()
        lonlat = pc.transform_points(ax.projection, PX.ravel(), PY.ravel())
        cand_lons = lonlat[:, 0]
        cand_lats = lonlat[:, 1]

        land = None if line_style == "pivotal_style" else _get_land_geometry()
        from shapely.geometry import Point

        logo_frac = (branding_cfg or {}).get("models", {}).get(model_id, {}).get("logo", {}).get("width_fraction", 0.148)
        logo_x_max = x0 + map_w * (logo_frac + 0.03)
        logo_y_min = y1 - map_h * 0.22

        label_pts_list = []
        for lat, lon, px, py in zip(cand_lats, cand_lons, PX.ravel(), PY.ravel()):
            if not (np.isfinite(lat) and np.isfinite(lon)):
                continue
            if line_style != "pivotal_style":
                if land and not land.covers(Point(float(lon), float(lat))):
                    continue
            ix = x0 + (px - xlim[0]) / total_x * map_w
            iy = y0 + (ylim[1] - py) / total_y * map_h
            if not (x0 + 25 <= ix <= x1 - 25 and y0 + 25 <= iy <= y1 - 25):
                continue
            if ix < logo_x_max and iy > logo_y_min:
                continue
            label_pts_list.append([float(lat), float(lon), float(ix), float(iy)])

        return np.array(label_pts_list, dtype=np.float32) if label_pts_list else np.zeros((0, 4), dtype=np.float32)

    @staticmethod
    def _lonlat_to_grid_indices(
        lons_q: np.ndarray,
        lats_q: np.ndarray,
        lat_1d: np.ndarray,
        lon_1d: np.ndarray,
        grid_proj: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert query (lon, lat) arrays to fractional GRIB grid indices (fi, fj)."""
        if grid_proj and grid_proj.get("gridType") == "lambert" and grid_proj.get("projparams"):
            import pyproj
            tf = pyproj.Transformer.from_crs(
                "EPSG:4326",
                pyproj.CRS.from_dict(grid_proj["projparams"]),
                always_xy=True,
            )
            x0_m, y0_m = tf.transform(grid_proj["lon_first"], grid_proj["lat_first"])
            x_m, y_m = tf.transform(lons_q, lats_q)
            fi = (y_m - y0_m) / float(grid_proj["Dy"])
            fj = (x_m - x0_m) / float(grid_proj["Dx"])
            return fi, fj

        dlat = float(lat_1d[1] - lat_1d[0])
        dlon = float(lon_1d[1] - lon_1d[0])
        fi = (lats_q - float(lat_1d[0])) / dlat
        fj = (lons_q - float(lon_1d[0])) / dlon
        return fi, fj

    @staticmethod
    def draw_station_numbers(
        draw: ImageDraw.ImageDraw,
        vals_f: np.ndarray,
        lat_1d: np.ndarray,
        lon_1d: np.ndarray,
        label_pts: np.ndarray,
        font: ImageFont.FreeTypeFont,
        eff_line_style: str = "default",
        grid_proj: Optional[Dict[str, Any]] = None,
        skip_label_below: Optional[float] = None,
    ) -> List[Tuple[float, float, float]]:
        """Shared station numbers extraction & drawing across all layers."""
        if len(label_pts) == 0:
            return []

        H, W = vals_f.shape
        pts_lons = label_pts[:, 1].copy()
        if not (grid_proj and grid_proj.get("gridType") == "lambert"):
            if np.nanmin(lon_1d) >= 0 and np.nanmin(pts_lons) < 0:
                pts_lons = pts_lons % 360.0
            elif np.nanmin(lon_1d) < 0 and np.nanmin(pts_lons) >= 0:
                pts_lons = np.where(pts_lons > 180.0, pts_lons - 360.0, pts_lons)

        fi, fj = FastTemperatureRenderer._lonlat_to_grid_indices(
            pts_lons, label_pts[:, 0], lat_1d, lon_1d, grid_proj=grid_proj
        )
        in_bounds = (fi >= 0) & (fi <= H - 1) & (fj >= 0) & (fj <= W - 1)
        l_i = np.clip(np.round(fi).astype(np.int32), 0, H - 1)
        l_j = np.clip(np.round(fj).astype(np.int32), 0, W - 1)
        l_vals = np.where(in_bounds, vals_f[l_i, l_j], np.nan)

        halo_w = 0 if eff_line_style == "pivotal_style" else 2
        recorded = []
        for val, (lat, lon, px_x, px_y) in zip(l_vals, label_pts):
            if not np.isfinite(val):
                continue
            if skip_label_below is not None and val < skip_label_below:
                continue
            draw.text(
                (px_x, px_y),
                f"{val:.0f}",
                font=font,
                fill=(17, 17, 17, 255),
                anchor="mm",
                stroke_width=halo_w,
                stroke_fill=(255, 255, 255, 255),
            )
            recorded.append((float(lat), float(lon), float(val)))
        return recorded

    @classmethod
    def get_or_build_static_assets(
        cls,
        model_id: str,
        model_display: str,
        region_cfg: Dict[str, Any],
        colortables_cfg: Dict[str, Any],
        branding_cfg: Optional[Dict[str, Any]],
        colortable_key: str = "temperature",
        sample_lats: Optional[np.ndarray] = None,
        sample_lons: Optional[np.ndarray] = None,
        line_style: Optional[str] = None,
        title_text: Optional[str] = None,
        cbar_ticks: Optional[List[float]] = None,
        cbar_label: str = "°F",
        under_white: bool = False,
    ) -> Dict[str, Any]:
        """Build once and cache: transparent RGBA overlay, pixel-to-lonlat grid, and land label pixels."""
        temp_ct = colortables_cfg.get(colortable_key, colortables_cfg.get("temperature", {}))
        stops = temp_ct.get("stops", [])
        eff_line_style = line_style or (branding_cfg or {}).get("line_style", "default")
        eff_title = title_text or f"{model_display.upper()} 2M TEMPERATURE [°F]"
        eff_ticks = cbar_ticks if cbar_ticks is not None else list(range(-40, 121, 10))
        cache_key = cls._build_cache_key(
            model_id, region_cfg, branding_cfg, colortable_key, stops,
            line_style=eff_line_style, title_text=eff_title, cbar_ticks=eff_ticks,
            under_white=under_white, ct_meta=temp_ct,
        )

        if cache_key in cls._MEM_CACHE:
            return cls._MEM_CACHE[cache_key]

        # Bound per-process _MEM_CACHE to avoid excess RSS across multi-layer workers
        while len(cls._MEM_CACHE) >= 6:
            cls._MEM_CACHE.pop(next(iter(cls._MEM_CACHE)))

        OVERLAY_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        overlay_path = OVERLAY_CACHE_DIR / f"{cache_key}_overlay.png"
        grid_path = OVERLAY_CACHE_DIR / f"{cache_key}_grid.npz"

        if overlay_path.exists() and grid_path.exists():
            overlay_im = Image.open(overlay_path).convert("RGBA")
            if int(np.count_nonzero(np.asarray(overlay_im)[:, :, 3])) >= 500:
                grid_data = np.load(grid_path)
                bundle = {
                    "overlay_im": overlay_im,
                    "x0": int(grid_data["x0"]),
                    "y0": int(grid_data["y0"]),
                    "x1": int(grid_data["x1"]),
                    "y1": int(grid_data["y1"]),
                    "lon_2d": grid_data["lon_2d"],
                    "lat_2d": grid_data["lat_2d"],
                    "label_pts": grid_data["label_pts"],  # shape (N, 4): [lat, lon, px_x, px_y]
                    "lut_rgb": grid_data["lut_rgb"],
                    "levels_edges": grid_data["levels_edges"],
                    "low": float(grid_data["low"]),
                    "high": float(grid_data["high"]),
                }
                cls._MEM_CACHE[cache_key] = bundle
                return bundle
            logger.warning("Static overlay cache %s was empty; rebuilding...", cache_key)

        logger.info("Building static overlay cache %s...", cache_key)
        t0 = time.perf_counter()

        fig_cfg = region_cfg.get("figure", {})
        dpi = int(fig_cfg.get("dpi", 150))
        figsize = tuple(fig_cfg.get("figsize", (14.0, 10.0)))
        fig_w_px = int(round(figsize[0] * dpi))
        fig_h_px = int(round(figsize[1] * dpi))

        show_ticks = (branding_cfg or {}).get("models", {}).get(model_id, {}).get("show_latlon_ticks", False)
        grat_cfg = (branding_cfg or {}).get("graticule", {})
        fig, ax = MapRenderer.create_map(region_cfg, show_latlon_ticks=show_ticks, graticule_cfg=grat_cfg)

        # Make map interior and figure background transparent for overlay compositing
        fig.patch.set_alpha(0.0)
        ax.patch.set_alpha(0.0)

        # Features (states, coastlines, countries, lakes) scaled proportionally to canvas width
        axes_rect = fig_cfg.get("axes", [0.035, 0.065, 0.93, 0.86])
        map_w_approx = fig_w_px * float(axes_rect[2])
        px_per_970 = float((branding_cfg or {}).get("pivotal_line_px_per_970", 1.0))
        piv_lw_pt = (map_w_approx / 970.0) * px_per_970 * (72.0 / dpi)
        MapRenderer.add_features(
            ax,
            base_water=False,
            line_style=eff_line_style,
            pivotal_linewidth_pt=piv_lw_pt,
            bounds=region_cfg.get("bounds"),
        )

        # Colorbar & LUT setup
        if stops:
            vmax_val = temp_ct.get("vmax")
            is_discrete_boxes = vmax_val is not None and float(vmax_val) > float(stops[-1][0])
            if is_discrete_boxes:
                colors = [str(s[1]) for s in stops]
                levels_edges = np.array([float(s[0]) for s in stops] + [float(vmax_val)], dtype=np.float64)
                low, high = float(levels_edges[0]), float(levels_edges[-1])
                over_hex = temp_ct.get("over", colors[-1])
                if over_hex == "last_colour":
                    over_hex = colors[-1]
                cmap = mcolors.ListedColormap(colors)
                cmap.set_over(over_hex)
                under_transparent = bool(under_white or str(temp_ct.get("under", "")).lower() == "transparent")
                cmap.set_under("#ffffff" if under_transparent else colors[0])
                norm = mcolors.BoundaryNorm(levels_edges, cmap.N)
                sm = cm.ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                lut_rgb = np.zeros((len(levels_edges) + 1, 3), dtype=np.uint8)
                lut_rgb[0] = np.array([255, 255, 255], dtype=np.uint8) if under_transparent else np.array(
                    [int(colors[0].lstrip("#")[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8
                )
                for idx, hc in enumerate(colors):
                    h_clean = hc.lstrip("#")
                    lut_rgb[idx + 1] = np.array([int(h_clean[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)
                ho = str(over_hex).lstrip("#")
                lut_rgb[-1] = np.array([int(ho[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.uint8)
            else:
                cmap = get_temperature_cmap(stops)
                low, high = float(stops[0][0]), float(stops[-1][0])
                n_bins = max(180, len(stops) - 1) if (high - low) >= 10 else 255
                levels_edges = np.linspace(low, high, n_bins + 1)
                norm = mcolors.BoundaryNorm(levels_edges, cmap.N)
                sm = cm.ScalarMappable(norm=norm, cmap=cmap)
                sm.set_array([])
                lut_rgb = np.zeros((len(levels_edges) + 1, 3), dtype=np.uint8)
                under_transparent = bool(under_white or str(temp_ct.get("under", "")).lower() == "transparent")
                lut_rgb[0] = np.array([255, 255, 255], dtype=np.uint8) if under_transparent else (np.array(cmap(0.0)[:3]) * 255).astype(np.uint8)
                for idx in range(len(levels_edges) - 1):
                    frac = (idx + 0.5) / (len(levels_edges) - 1)
                    lut_rgb[idx + 1] = (np.array(cmap(frac)[:3]) * 255).astype(np.uint8)
                lut_rgb[-1] = (np.array(cmap(1.0)[:3]) * 255).astype(np.uint8)
        else:
            colors = temp_ct.get("colors", [])
            if "levels" in temp_ct:
                levels_edges = np.array(temp_ct["levels"], dtype=np.float64)
            else:
                vmin, vmax, _ = temp_ct.get("levels_range", [0, 100, 1])
                levels_edges = np.linspace(float(vmin), float(vmax), len(colors) + 1)
            low, high = float(levels_edges[0]), float(levels_edges[-1])
            over_hex = temp_ct.get("over", colors[-1] if colors else "#ffffff")
            cmap = mcolors.ListedColormap(colors)
            cmap.set_over(over_hex)
            if under_white:
                cmap.set_under("#ffffff")
            elif colors:
                cmap.set_under(colors[0])
            norm = mcolors.BoundaryNorm(levels_edges, cmap.N)
            sm = cm.ScalarMappable(norm=norm, cmap=cmap)
            sm.set_array([])
            lut_rgb = np.zeros((len(levels_edges) + 1, 3), dtype=np.uint8)
            if under_white:
                lut_rgb[0] = np.array([255, 255, 255], dtype=np.uint8)
            else:
                h0 = colors[0].lstrip("#")
                lut_rgb[0] = np.array([int(h0[i:i+2], 16) for i in (0, 2, 4)], dtype=np.uint8)
            for idx, hc in enumerate(colors):
                h_clean = hc.lstrip("#")
                lut_rgb[idx + 1] = np.array([int(h_clean[i:i+2], 16) for i in (0, 2, 4)], dtype=np.uint8)
            ho = over_hex.lstrip("#")
            lut_rgb[-1] = np.array([int(ho[i:i+2], 16) for i in (0, 2, 4)], dtype=np.uint8)

        MapRenderer.horizontal_bar(fig, sm, eff_ticks, cbar_label)

        # Static title + brand URL (empty subtitle; subtitle drawn per-frame)
        MapRenderer.add_titles(fig, eff_title, subtitle="")
        MapRenderer.add_branding(fig, ax, model_id=model_id, branding_cfg=branding_cfg)

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbox = ax.get_window_extent(renderer=renderer)
        x0 = int(round(bbox.x0))
        x1 = int(round(bbox.x1))
        y0 = int(round(fig_h_px - bbox.y1))
        y1 = int(round(fig_h_px - bbox.y0))
        map_w = x1 - x0
        map_h = y1 - y0

        # Save transparent overlay PNG atomically
        tmp_overlay = overlay_path.with_suffix(".overlay.tmp.png")
        fig.savefig(tmp_overlay, dpi=dpi, transparent=True)
        os.replace(tmp_overlay, overlay_path)
        plt.close(fig)

        # Precompute pixel -> (lon, lat) grid for map interior
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()
        xs = np.linspace(xlim[0], xlim[1], map_w)
        ys = np.linspace(ylim[1], ylim[0], map_h)
        X, Y = np.meshgrid(xs, ys)
        pc = ccrs.PlateCarree()
        lonlat = pc.transform_points(ax.projection, X, Y)
        lon_2d = lonlat[:, :, 0].astype(np.float32)
        lat_2d = lonlat[:, :, 1].astype(np.float32)

        # Precompute station label pixel coordinates strictly from region bounds
        label_pts = cls.compute_station_label_points(
            region_cfg=region_cfg,
            ax=ax,
            x0=x0, y0=y0, x1=x1, y1=y1,
            line_style=eff_line_style,
            model_id=model_id,
            branding_cfg=branding_cfg,
        )

        tmp_grid = grid_path.with_suffix(".grid.tmp.npz")
        np.savez_compressed(
            tmp_grid,
            x0=x0, y0=y0, x1=x1, y1=y1,
            lon_2d=lon_2d, lat_2d=lat_2d,
            label_pts=label_pts,
            lut_rgb=lut_rgb,
            levels_edges=levels_edges,
            low=low, high=high,
        )
        os.replace(tmp_grid, grid_path)
        overlay_im = Image.open(overlay_path).convert("RGBA")
        bundle = {
            "overlay_im": overlay_im,
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "lon_2d": lon_2d, "lat_2d": lat_2d,
            "label_pts": label_pts,
            "lut_rgb": lut_rgb,
            "levels_edges": levels_edges,
            "low": low, "high": high,
        }
        cls._MEM_CACHE[cache_key] = bundle
        logger.info("Static overlay cache built in %.2fs (%s)", time.perf_counter() - t0, cache_key)
        return bundle

    @classmethod
    def render_frame(
        cls,
        vals_f: np.ndarray,
        lats: np.ndarray,
        lons: np.ndarray,
        subtitle: str,
        dest_path: Path,
        region_cfg: Dict[str, Any],
        colortables_cfg: Dict[str, Any],
        branding_cfg: Optional[Dict[str, Any]] = None,
        model_id: str = "gfs",
        model_display: str = "GFS 0.25°",
        colortable_key: str = "temperature",
        title_text: Optional[str] = None,
        cbar_ticks: Optional[List[float]] = None,
        cbar_label: str = "°F",
        under_white: bool = False,
        vector_overlay_im: Optional[Image.Image] = None,
        show_station_numbers: Optional[bool] = None,
        allow_uniform: bool = False,
        grid_proj: Optional[Dict[str, Any]] = None,
        nan_is_transparent: bool = False,
        sparse: bool = False,
    ) -> Tuple[Path, Dict[str, float]]:
        """Render a single frame using cached overlay + direct bilinear raster LUT + PIL text."""
        t0 = time.perf_counter()
        assets = cls.get_or_build_static_assets(
            model_id=model_id,
            model_display=model_display,
            region_cfg=region_cfg,
            colortables_cfg=colortables_cfg,
            branding_cfg=branding_cfg,
            colortable_key=colortable_key,
            sample_lats=lats,
            sample_lons=lons,
            title_text=title_text,
            cbar_ticks=cbar_ticks,
            cbar_label=cbar_label,
            under_white=under_white,
        )

        overlay_im: Image.Image = assets["overlay_im"]
        x0, y0, x1, y1 = assets["x0"], assets["y0"], assets["x1"], assets["y1"]
        lon_2d = assets["lon_2d"]
        lat_2d = assets["lat_2d"]
        lut_rgb = assets["lut_rgb"]
        low = assets["low"]

        # 1. Bilinear interpolation from GRIB grid to map pixels
        lat_1d = lats[:, 0] if lats.ndim == 2 else lats
        lon_1d = lons[0, :] if lons.ndim == 2 else lons
        is_lambert = bool(grid_proj and grid_proj.get("gridType") == "lambert")

        if is_lambert:
            proj_key = f"lambert_{x0}_{y0}_{x1}_{y1}_{grid_proj.get('Dx')}_{grid_proj.get('lat_first')}"
            if proj_key not in cls._MEM_CACHE:
                fi_c, fj_c = cls._lonlat_to_grid_indices(lon_2d, lat_2d, lat_1d, lon_1d, grid_proj=grid_proj)
                cls._MEM_CACHE[proj_key] = (fi_c, fj_c)
            fi, fj = cls._MEM_CACHE[proj_key]
        else:
            dlat = float(lat_1d[1] - lat_1d[0])
            dlon = float(lon_1d[1] - lon_1d[0])

            # Handle bounded 0..360 grids cleanly (e.g. Pacific HAFS storms at 181..201 E)
            # while still rejecting uncropped global 0..360 GRIB payloads against negative maps.
            map_has_neg = bool(np.nanmin(lon_2d) < 0)
            grib_is_360 = bool(np.nanmin(lon_1d) >= 0 and np.nanmax(lon_1d) > 180)
            grib_span = float(abs(lon_1d[-1] - lon_1d[0]))
            lon_2d_eff = lon_2d
            if grib_is_360 and region_cfg.get("wrap_lon_360") and grib_span < 350.0:
                lon_2d_eff = float(lon_1d[0]) + ((lon_2d.astype(np.float64) - float(lon_1d[0])) % 360.0)
                # Keep pixels slightly west of domain start negative offset cleanly bounded
                lon_2d_eff = np.where(lon_2d_eff > float(lon_1d[-1]) + 180.0, lon_2d_eff - 360.0, lon_2d_eff)
            elif map_has_neg and grib_is_360:
                raise ValueError(
                    "Unreconciled longitude coordinate systems: map has negative longitudes "
                    f"[{np.nanmin(lon_2d):.1f}..{np.nanmax(lon_2d):.1f}] but GRIB is 0..360 "
                    f"[{np.nanmin(lon_1d):.1f}..{np.nanmax(lon_1d):.1f}]."
                )
            map_is_360 = bool(np.nanmin(lon_2d_eff) >= 0 and np.nanmax(lon_2d_eff) > 180)
            grib_has_neg = bool(np.nanmin(lon_1d) < 0)
            if map_is_360 and grib_has_neg:
                raise ValueError(
                    "Unreconciled longitude coordinate systems: map is 0..360 but GRIB has negative longitudes."
                )

            fi = (lat_2d - float(lat_1d[0])) / dlat
            fj = (lon_2d_eff - float(lon_1d[0])) / dlon

        H, W = vals_f.shape
        oob_mask = (fi < 0.0) | (fi >= H - 1.0) | (fj < 0.0) | (fj >= W - 1.0) if is_lambert else None
        i0 = np.clip(np.floor(fi).astype(np.int32), 0, H - 2)
        j0 = np.clip(np.floor(fj).astype(np.int32), 0, W - 2)
        di = np.clip(fi - i0, 0.0, 1.0)
        dj = np.clip(fj - j0, 0.0, 1.0)

        interp = (
            vals_f[i0, j0] * (1.0 - di) * (1.0 - dj)
            + vals_f[i0 + 1, j0] * di * (1.0 - dj)
            + vals_f[i0, j0 + 1] * (1.0 - di) * dj
            + vals_f[i0 + 1, j0 + 1] * di * dj
        )

        # Safety check 2: detect constant row/column banding artifacts (all-zero night flux is valid)
        if not allow_uniform and not sparse:
            max_abs = float(np.nanmax(np.abs(interp))) if np.isfinite(interp).any() else 0.0
            if max_abs >= 1e-6:
                row_var_mean = float(np.mean(np.var(interp, axis=1)))
                col_var_mean = float(np.mean(np.var(interp, axis=0)))
                if row_var_mean < 1e-4 or col_var_mean < 1e-4:
                    raise ValueError(
                        f"Rendered field exhibits constant row/column banding artifact: "
                        f"mean row variance={row_var_mean:.6f}, mean col variance={col_var_mean:.6f}."
                    )

        # 2. Direct LUT color lookup via searchsorted on levels_edges
        levels_edges = assets["levels_edges"]
        idx = np.searchsorted(levels_edges, interp, side="right")
        idx = np.clip(idx, 0, len(lut_rgb) - 1)
        raster_rgb = lut_rgb[idx]
        nan_mask = ~np.isfinite(interp)
        if np.any(nan_mask):
            raster_rgb[nan_mask] = (255, 255, 255) if nan_is_transparent else (217, 217, 217)
        if oob_mask is not None:
            raster_rgb[oob_mask] = (217, 217, 217)  # oob_colour #d9d9d9

        # 3. Composite onto white canvas + optional vector/contour overlay + static map overlay
        canvas = Image.new("RGBA", overlay_im.size, (255, 255, 255, 255))
        raster_im = Image.fromarray(raster_rgb, mode="RGB").convert("RGBA")
        canvas.paste(raster_im, (x0, y0))
        if vector_overlay_im is not None:
            if vector_overlay_im.size != canvas.size:
                vector_overlay_im = vector_overlay_im.resize(canvas.size, Image.Resampling.BILINEAR)
            canvas = Image.alpha_composite(canvas, vector_overlay_im)
        canvas = Image.alpha_composite(canvas, overlay_im)

        # 4. Draw per-frame subtitle & land temperature labels
        draw = ImageDraw.Draw(canvas)
        dpi = int(region_cfg.get("figure", {}).get("dpi", 150))
        scale = dpi / 72.0  # pt to px

        sub_font = _find_font(bold=False, size=int(round(10.5 * scale)))
        sub_x = int(round(0.035 * overlay_im.width))
        sub_y = int(round((1.0 - 0.945) * overlay_im.height))
        draw.text((sub_x, sub_y), subtitle, font=sub_font, fill=(61, 74, 92, 255), anchor="lt")

        eff_line_style = (branding_cfg or {}).get("line_style", "default")
        lbl_font = _find_font(bold=True, size=int(round(8.0 * scale)))
        label_pts = assets["label_pts"]
        eff_show_nums = (branding_cfg or {}).get("show_station_numbers", True) if show_station_numbers is None else show_station_numbers
        skip_below = float(levels_edges[0]) if (sparse or nan_is_transparent) else None
        if eff_show_nums and len(label_pts) > 0:
            cls.draw_station_numbers(
                draw=draw,
                vals_f=vals_f,
                lat_1d=lat_1d,
                lon_1d=lon_1d,
                label_pts=label_pts,
                font=lbl_font,
                eff_line_style=eff_line_style,
                grid_proj=grid_proj,
                skip_label_below=skip_below,
            )

        # 5. Quantize & Save PNG
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        rgb_out = canvas.convert("RGB")
        opt_out = rgb_out.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        opt_out.save(dest_path, optimize=True)

        render_s = time.perf_counter() - t0
        return dest_path, {"render_s": render_s}


def verify_projection_and_overlays(regions_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Startup self-check: assert CONUS_mercator projection facts and render tiny border overlay."""
    cm = regions_cfg.get("CONUS_mercator") or {}
    proj = str(cm.get("projection") or "").lower()
    bounds = cm.get("bounds") or {}
    if "mercator" not in proj:
        raise ValueError(f"CONUS_mercator projection must be Mercator, got {cm.get('projection')!r}")
    expected = {"lon_min": -130.0, "lon_max": -60.0, "lat_min": 20.0, "lat_max": 55.0}
    for k, exp_v in expected.items():
        got_v = float(bounds.get(k, 0.0))
        if abs(got_v - exp_v) > 1e-3:
            raise ValueError(f"CONUS_mercator {k} mismatch: expected {exp_v}, got {got_v}")

    from .map_renderer import _load_cached_geoms
    geoms = _load_cached_geoms(bounds)
    for req in ("states", "coastline", "countries", "lakes"):
        if not geoms.get(req):
            raise RuntimeError(f"Overlay self-check failed: '{req}' geometry list is empty")

    import io
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    from shapely.geometry import LineString

    fig = plt.figure(figsize=(4.0, 2.5), dpi=72)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=ccrs.Mercator(central_longitude=-95.0))
    ax.set_extent([-130.0, -60.0, 20.0, 55.0], crs=ccrs.PlateCarree())
    ax.patch.set_alpha(0.0)
    ax.add_geometries(geoms["states"][:200], crs=ccrs.PlateCarree(), facecolor="none", edgecolor="#222222", linewidth=0.6)
    ax.add_geometries(geoms["coastline"][:200], crs=ccrs.PlateCarree(), facecolor="none", edgecolor="#111111", linewidth=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72, transparent=True)
    plt.close(fig)
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    px_count = int(np.count_nonzero(np.asarray(im)[:, :, 3]))
    if px_count < 200:
        raise RuntimeError(f"Overlay self-check failed: rendered only {px_count} boundary pixels (< 200)")
    return {"boundary_pixels": px_count, "geoms": {k: len(v) for k, v in geoms.items()}}
