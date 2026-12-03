"""Cartopy map figure setup, boundary drawing from client shapefiles, and branding stamping."""

from __future__ import annotations

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import cartopy
if os.environ.get("CARTOPY_DATA_DIR"):
    cartopy.config["data_dir"] = os.environ["CARTOPY_DATA_DIR"]
    cartopy.config["pre_existing_data_dir"] = os.environ["CARTOPY_DATA_DIR"]
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SHAPEFILES_DIR = PROJECT_ROOT / "data" / "shapefiles"

_LAND = None
_SHAPEFILE_CACHE = {}


def _get_land_geometry():
    """Build land geometry strictly from local client shapefiles. No runtime downloads."""
    global _LAND
    if _LAND is None:
        try:
            from cartopy.io import shapereader
            from shapely.ops import unary_union
            from shapely.prepared import prep

            country_path = SHAPEFILES_DIR / "ne_50m_admin_0_countries.shp"
            if country_path.exists():
                shapes = [r.geometry for r in shapereader.Reader(str(country_path)).records()]
                _LAND = prep(unary_union(shapes))
        except Exception:
            _LAND = None
    return _LAND


def _crop_to_alpha(img_array: np.ndarray) -> np.ndarray:
    """Crop transparent border padding so sizing and anchoring are pixel-exact."""
    if img_array.ndim == 3 and img_array.shape[2] == 4:
        alpha = img_array[:, :, 3]
        nz = np.where(alpha > 0)
        if len(nz[0]) and len(nz[1]):
            return img_array[nz[0].min():nz[0].max() + 1, nz[1].min():nz[1].max() + 1]
    return img_array


_SHAPEFILE_CACHE_BY_KEY: Dict[str, Dict[str, Any]] = {}


def _load_cached_geoms(bounds: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Load shapefile geometries filtered to `bounds` (fast North America cache reused when inside CONUS bbox)."""
    global _SHAPEFILE_CACHE_BY_KEY
    from cartopy.io import shapereader
    from shapely.geometry import box

    if bounds is None:
        key = "na"
    else:
        lmin = float(bounds.get("lon_min", -145.0))
        lmax = float(bounds.get("lon_max", -45.0))
        bmin = float(bounds.get("lat_min", 12.0))
        bmax = float(bounds.get("lat_max", 68.0))
        if lmin >= -145.0 and lmax <= -45.0 and bmin >= 12.0 and bmax <= 68.0:
            key = "na"
        else:
            key = "global"

    if key in _SHAPEFILE_CACHE_BY_KEY:
        return _SHAPEFILE_CACHE_BY_KEY[key]

    geoms_map: Dict[str, Any] = {}
    bbox_filter = box(-145, 12, -45, 68) if key == "na" else None

    def _read_recs(path: Path) -> List[Any]:
        reader = shapereader.Reader(str(path))
        if bbox_filter is None:
            return [rec.geometry for rec in reader.records()]
        return [rec.geometry for rec in reader.records() if bbox_filter.intersects(rec.geometry)]

    states_path = SHAPEFILES_DIR / "ne_10m_admin_1_states_provinces.shp"
    if not states_path.exists():
        raise FileNotFoundError(f"Required states shapefile missing: {states_path}")
    geoms_map["states"] = _read_recs(states_path)

    coast_path = SHAPEFILES_DIR / "ne_10m_coastline.shp"
    if not coast_path.exists():
        raise FileNotFoundError(f"Required coastline shapefile missing: {coast_path}")
    geoms_map["coastline"] = _read_recs(coast_path)

    country_path = SHAPEFILES_DIR / "ne_50m_admin_0_countries.shp"
    if not country_path.exists():
        raise FileNotFoundError(f"Required countries shapefile missing: {country_path}")
    geoms_map["countries"] = _read_recs(country_path)

    cartopy_dir = Path(str(cartopy.config.get("data_dir") or (PROJECT_ROOT / ".local-share" / "cartopy")))
    lakes_path = cartopy_dir / "shapefiles" / "natural_earth" / "physical" / "ne_10m_lakes.shp"
    if not lakes_path.exists():
        lakes_path = PROJECT_ROOT / ".local-share" / "cartopy" / "shapefiles" / "natural_earth" / "physical" / "ne_10m_lakes.shp"
    if not lakes_path.exists():
        raise FileNotFoundError(f"Required lakes shapefile missing: {lakes_path}")
    geoms_map["lakes"] = _read_recs(lakes_path)

    _SHAPEFILE_CACHE_BY_KEY[key] = geoms_map
    return geoms_map


def _load_cached_features(
    line_style: str = "default",
    pivotal_linewidth_pt: float = 0.96,
    bounds: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build Cartopy ShapelyFeatures for the requested line style ('default' or 'pivotal_style')."""
    geoms_map = _load_cached_geoms(bounds=bounds)
    features: Dict[str, Any] = {}

    if line_style == "pivotal_style":
        # Solid black lines scaled to ~1 px per 970 px of map width (~0.96 pt at 2100 wide @ 150 dpi)
        lw = pivotal_linewidth_pt
        if "states" in geoms_map:
            features["states"] = cfeature.ShapelyFeature(
                geoms_map["states"], ccrs.PlateCarree(), edgecolor="#000000", linewidth=lw, facecolor="none", zorder=4
            )
        if "coastline" in geoms_map:
            features["coastline"] = cfeature.ShapelyFeature(
                geoms_map["coastline"], ccrs.PlateCarree(), edgecolor="#000000", linewidth=lw, facecolor="none", zorder=4
            )
        if "countries" in geoms_map:
            features["countries"] = cfeature.ShapelyFeature(
                geoms_map["countries"], ccrs.PlateCarree(), edgecolor="#000000", linewidth=lw, facecolor="none", zorder=4
            )
        if "lakes" in geoms_map:
            features["lakes"] = cfeature.ShapelyFeature(
                geoms_map["lakes"], ccrs.PlateCarree(), edgecolor="#000000", linewidth=lw, facecolor="none", zorder=4
            )
    else:
        if "states" in geoms_map:
            features["states"] = cfeature.ShapelyFeature(
                geoms_map["states"], ccrs.PlateCarree(), edgecolor="#444444", linewidth=0.5, facecolor="none", zorder=4
            )
        if "coastline" in geoms_map:
            features["coastline"] = cfeature.ShapelyFeature(
                geoms_map["coastline"], ccrs.PlateCarree(), edgecolor="black", linewidth=0.8, facecolor="none", zorder=4
            )
        if "countries" in geoms_map:
            features["countries"] = cfeature.ShapelyFeature(
                geoms_map["countries"], ccrs.PlateCarree(), edgecolor="black", linewidth=0.7, facecolor="none", zorder=4
            )

    return features


class MapRenderer:
    """Manages geographical projections, feature drawing, and branding."""

    @staticmethod
    def get_projection(proj_cfg: Dict[str, Any]) -> ccrs.Projection:
        ptype = proj_cfg.get("type", "LambertConformal")
        if ptype == "LambertConformal":
            return ccrs.LambertConformal(
                central_longitude=proj_cfg.get("central_longitude", -96.0),
                central_latitude=proj_cfg.get("central_latitude", 38.5),
                standard_parallels=tuple(proj_cfg.get("standard_parallels", (33.0, 45.0))),
            )
        elif ptype == "PlateCarree":
            return ccrs.PlateCarree(central_longitude=proj_cfg.get("central_longitude", 0.0))
        elif ptype == "Mercator":
            return ccrs.Mercator(central_longitude=proj_cfg.get("central_longitude", 0.0))
        else:
            raise ValueError(f"Unsupported projection type: {ptype}")

    @classmethod
    def create_map(
        cls,
        region_cfg: Dict[str, Any],
        show_latlon_ticks: bool = False,
        graticule_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[plt.Figure, plt.Axes]:
        """Create figure with 1.4:1 aspect ratio, minimal margins, and full-frame map filling."""
        import matplotlib.ticker as mticker
        import matplotlib.transforms as mtransforms

        fig_cfg = region_cfg.get("figure", {})
        figsize = tuple(fig_cfg.get("figsize", (14.0, 10.0)))
        dpi = fig_cfg.get("dpi", 150)
        axes_rect = fig_cfg.get("axes", [0.035, 0.065, 0.93, 0.86])

        proj = cls.get_projection(region_cfg.get("projection", {}))
        fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="white")
        # Map fills 93% width, thin top title band & bottom bar
        ax = fig.add_axes(axes_rect, projection=proj)

        if "proj_bounds" in region_cfg:
            x_min, x_max, y_min, y_max = region_cfg["proj_bounds"]
            ax.set_extent([x_min, x_max, y_min, y_max], crs=proj)
        else:
            bounds = region_cfg.get("bounds", {})
            ax.set_extent(
                [bounds["lon_min"], bounds["lon_max"], bounds["lat_min"], bounds["lat_max"]],
                crs=ccrs.PlateCarree(),
            )
            x_min, x_max = ax.get_xlim()
            y_min, y_max = ax.get_ylim()

        if region_cfg.get("aspect") == "auto" or region_cfg.get("projection", {}).get("type") == "PlateCarree":
            ax.set_aspect("auto")

        # Check regional override for graticule
        reg_grat = region_cfg.get("graticule", {})
        eff_grat = reg_grat if "enabled" in reg_grat else (graticule_cfg or {})

        if eff_grat.get("enabled", False):
            interval_lon = eff_grat.get("interval_deg_lon", eff_grat.get("interval_deg", 10))
            interval_lat = eff_grat.get("interval_deg_lat", 5)
            g_width = eff_grat.get("width", 0.4)
            g_color = eff_grat.get("color", "gray")
            g_style = eff_grat.get("style", "dotted")
            g_alpha = eff_grat.get("alpha", 0.5)
            lstyle = ":" if g_style == "dotted" else ("--" if g_style == "dashed" else "-")
            gl = ax.gridlines(
                crs=ccrs.PlateCarree(),
                draw_labels=False,
                linewidth=g_width,
                color=g_color,
                alpha=g_alpha,
                linestyle=lstyle,
                zorder=3.5,
            )
            gl.xlocator = mticker.FixedLocator(list(range(-180, 181, interval_lon)))
            gl.ylocator = mticker.FixedLocator(list(range(-90, 91, interval_lat)))

        if show_latlon_ticks:
            pc = ccrs.PlateCarree()
            bot_trans = mtransforms.offset_copy(ax.transData, fig=fig, x=0, y=-4, units="points")
            left_trans = mtransforms.offset_copy(ax.transData, fig=fig, x=-4, y=0, units="points")

            bounds = region_cfg.get("bounds", {})
            b_lon_min = float(bounds.get("lon_min", -130.0))
            b_lon_max = float(bounds.get("lon_max", -60.0))
            b_lat_min = float(bounds.get("lat_min", 20.0))
            b_lat_max = float(bounds.get("lat_max", 55.0))
            mid_lon = 0.5 * (b_lon_min + b_lon_max)
            mid_lat = 0.5 * (b_lat_min + b_lat_max)

            labels_cfg = region_cfg.get("labels", {})
            labels_mode = region_cfg.get("labels_mode", "exact")
            if "lons" in labels_cfg:
                target_lons = labels_cfg["lons"]
            else:
                step_l = 4 if (b_lon_max - b_lon_min) <= 22.0 else 5
                target_lons = [v for v in range(int(np.ceil(b_lon_min / step_l)) * step_l, int(np.floor(b_lon_max / step_l)) * step_l + 1, step_l)]
            if "lats" in labels_cfg:
                target_lats = labels_cfg["lats"]
            else:
                step_b = 4 if (b_lat_max - b_lat_min) <= 22.0 else 5
                target_lats = [v for v in range(int(np.ceil(b_lat_min / step_b)) * step_b, int(np.floor(b_lat_max / step_b)) * step_b + 1, step_b)]

            is_cylindrical = isinstance(proj, (ccrs.PlateCarree, ccrs.Mercator))

            def _fmt_lon(val: float) -> str:
                w = ((float(val) + 180.0) % 360.0) - 180.0
                if abs(w) < 1e-6:
                    return "0°"
                if abs(abs(w) - 180.0) < 1e-6:
                    return "180°"
                return f"{abs(w):g}°W" if w < 0 else f"{w:g}°E"

            def _fmt_lat(val: float) -> str:
                v = float(val)
                if abs(v) < 1e-6:
                    return "0°"
                return f"{abs(v):g}°S" if v < 0 else f"{v:g}°N"

            # Bottom edge longitude crossings
            for lon in target_lons:
                if is_cylindrical:
                    x_c, _ = proj.transform_point(float(lon), mid_lat, pc)
                elif labels_mode == "client":
                    # Client sample evenly spaces bottom labels linearly between lon_min and lon_max
                    l_min = bounds.get("lon_min", -130.0)
                    l_max = bounds.get("lon_max", -65.0)
                    frac = (float(lon) - l_min) / (l_max - l_min)
                    x_c = x_min + frac * (x_max - x_min)
                else:
                    low, high = 5.0, 45.0
                    for _ in range(50):
                        mid = (low + high) / 2.0
                        _, y = proj.transform_point(lon, mid, pc)
                        if y < y_min:
                            low = mid
                        else:
                            high = mid
                    lat_c = (low + high) / 2.0
                    x_c, _ = proj.transform_point(lon, lat_c, pc)
                if x_min <= x_c <= x_max:
                    ax.text(
                        x_c, y_min, _fmt_lon(lon),
                        transform=bot_trans, ha="center", va="top",
                        fontsize=8, color="#333333", clip_on=False
                    )

            # True left edge latitude crossings
            for lat in target_lats:
                if is_cylindrical:
                    _, y_c = proj.transform_point(mid_lon, float(lat), pc)
                else:
                    low, high = -160.0, -90.0
                    for _ in range(50):
                        mid = (low + high) / 2.0
                        x, _ = proj.transform_point(mid, lat, pc)
                        if x < x_min:
                            low = mid
                        else:
                            high = mid
                    lon_c = (low + high) / 2.0
                    _, y_c = proj.transform_point(lon_c, lat, pc)
                if y_min <= y_c <= y_max:
                    ax.text(
                        x_min, y_c, _fmt_lat(lat),
                        transform=left_trans, ha="right", va="center",
                        fontsize=8, color="#333333", clip_on=False
                    )

        return fig, ax

    @staticmethod
    def add_features(
        ax: plt.Axes,
        base_water: bool = False,
        line_style: str = "default",
        pivotal_linewidth_pt: float = 0.96,
        bounds: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add boundary lines strictly using local client shapefiles."""
        shapefile_feats = _load_cached_features(line_style=line_style, pivotal_linewidth_pt=pivotal_linewidth_pt, bounds=bounds)

        if "states" in shapefile_feats:
            ax.add_feature(shapefile_feats["states"])

        if "coastline" in shapefile_feats:
            ax.add_feature(shapefile_feats["coastline"])

        if "countries" in shapefile_feats:
            ax.add_feature(shapefile_feats["countries"])

        if "lakes" in shapefile_feats:
            ax.add_feature(shapefile_feats["lakes"])

    @staticmethod
    def add_titles(
        fig: plt.Figure,
        title: str,
        subtitle: str,
        brand: str = "WWW.SPARTANWEATHER.COM",
    ) -> None:
        """Draw two-line title in thin top band and top-right brand text."""
        fig.text(0.035, 0.978, title, fontsize=14, fontweight="bold", ha="left", va="top", color="#1c2430")
        fig.text(0.035, 0.945, subtitle, fontsize=10.5, ha="left", va="top", color="#3d4a5c")
        txt = fig.text(0.965, 0.960, brand, fontsize=10.5, ha="right", va="top", color="#1c2430")
        fig._brand_text_obj = txt

    @classmethod
    def add_branding(
        cls,
        fig: plt.Figure,
        ax: plt.Axes,
        model_id: str = "gfs",
        branding_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Stamp the Spear asset under the brand URL and SW diamond logo in lower-left corner."""
        model_brand = (branding_cfg or {}).get("models", {}).get(model_id, {})
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        # 1. Spear graphic directly under WWW.SPARTANWEATHER.COM, right-end aligned
        spear_cfg = model_brand.get("spear", {})
        spear_asset = spear_cfg.get("asset", "Spear_Sized.png")
        spear_path = ASSETS_DIR / spear_asset
        if spear_path.exists():
            spear_raw = plt.imread(str(spear_path))
            spear_img = _crop_to_alpha(spear_raw)

            brand_txt_obj = getattr(fig, "_brand_text_obj", None)
            if brand_txt_obj is not None:
                txt_bbox = brand_txt_obj.get_window_extent(renderer=renderer)
                txt_bbox_fig = txt_bbox.transformed(fig.transFigure.inverted())
                # Exact width match with WWW.SPARTANWEATHER.COM using dpi_cor=False
                spear_zoom = txt_bbox.width / spear_img.shape[1]
                target_x = txt_bbox_fig.x1
                target_y = txt_bbox_fig.y0 - 0.003
            else:
                spear_zoom = 0.28
                target_x, target_y = 0.965, 0.927

            spear_box = OffsetImage(spear_img, zoom=spear_zoom, dpi_cor=False)
            ab_spear = AnnotationBbox(
                spear_box,
                (target_x, target_y),
                xycoords="figure fraction",
                box_alignment=(1.0, 1.0),
                frameon=False,
            )
            fig.add_artist(ab_spear)

        # 2. SW Diamond logo badge inside map in lower-left corner (18.5% map width)
        logo_cfg = model_brand.get("logo", {})
        default_logo = "Spartan Icon HRRR.png" if model_id == "hrrr" else "Spartan Icon Medium.png"
        logo_asset = logo_cfg.get("asset", default_logo)
        logo_path = ASSETS_DIR / logo_asset
        if not logo_path.exists():
            logo_path = ASSETS_DIR / "Spartan Icon Medium.png"

        if logo_path.exists():
            logo_raw = plt.imread(str(logo_path))
            logo_img = _crop_to_alpha(logo_raw)
            ax_bbox = ax.get_window_extent(renderer=renderer)

            width_fraction = logo_cfg.get("width_fraction", 0.185)
            target_width = ax_bbox.width * width_fraction
            logo_zoom = target_width / logo_img.shape[1]

            logo_box = OffsetImage(logo_img, zoom=logo_zoom, dpi_cor=False)
            pos = tuple(logo_cfg.get("position", [0.015, 0.015]))
            ab_logo = AnnotationBbox(
                logo_box,
                pos,
                xycoords="axes fraction",
                box_alignment=(0.0, 0.0),
                frameon=False,
                zorder=10,
            )
            ax.add_artist(ab_logo)

    @staticmethod
    def format_tick_label(val: float) -> str:
        """Format integers without '.0' and strip trailing decimal zeros."""
        f = float(val)
        if abs(f - round(f)) < 1e-6:
            return str(int(round(f)))
        return f"{f:g}"

    @staticmethod
    def thin_colorbar_ticks(
        ticks: list | np.ndarray,
        norm=None,
        min_frac_gap: float = 0.045,
    ) -> list[float]:
        """Always keep first and last tick; drop overlapping interior ticks."""
        t_list = [float(t) for t in ticks]
        if len(t_list) <= 2:
            return t_list

        def _pos(val: float) -> float:
            if norm is not None:
                try:
                    p = float(norm(val))
                    if np.isfinite(p):
                        return p
                except Exception:
                    pass
            lo, hi = t_list[0], t_list[-1]
            return (val - lo) / (hi - lo) if hi != lo else 0.0

        kept = [t_list[0]]
        last_pos = _pos(t_list[0])
        end_pos = _pos(t_list[-1])
        for t in t_list[1:-1]:
            p = _pos(t)
            if (p - last_pos) >= min_frac_gap and (end_pos - p) >= min_frac_gap:
                kept.append(t)
                last_pos = p
        kept.append(t_list[-1])
        return kept

    @staticmethod
    def horizontal_bar(fig: plt.Figure, artist, ticks: list | np.ndarray, label: str):
        """Draw horizontal colorbar directly below the map with non-overlapping tick labels."""
        norm = getattr(artist, "norm", None)
        thinned = MapRenderer.thin_colorbar_ticks(ticks, norm=norm)
        bar = fig.colorbar(
            artist,
            cax=fig.add_axes([0.08, 0.024, 0.84, 0.020]),
            orientation="horizontal",
            ticks=thinned,
            spacing="uniform",
        )
        bar.ax.set_xticklabels([MapRenderer.format_tick_label(t) for t in thinned])
        bar.ax.tick_params(labelsize=8)
        bar.set_label(label, fontsize=8.5)
        return bar

    @staticmethod
    def stamp_temperature_values(
        ax: plt.Axes,
        lons: np.ndarray,
        lats: np.ndarray,
        values: np.ndarray,
        bounds: Dict[str, float],
    ) -> None:
        """Sample integer values onto map over land with white halo effect and wider 4-degree spacing."""
        from shapely.geometry import Point

        land = _get_land_geometry()
        step = 16  # 4 degrees spacing on 0.25 deg grid
        lon_min, lon_max = bounds["lon_min"], bounds["lon_max"]
        lat_min, lat_max = bounds["lat_min"], bounds["lat_max"]

        halo = [patheffects.withStroke(linewidth=2.5, foreground="white")]

        for lat, lon, val in zip(
            lats[::step, ::step].ravel(),
            lons[::step, ::step].ravel(),
            values[::step, ::step].ravel(),
        ):
            if not np.isfinite(val):
                continue
            if not (lon_min + 2.0 < lon < lon_max - 2.0 and lat_min + 1.5 < lat < lat_max - 1.5):
                continue
            if land and not land.covers(Point(float(lon), float(lat))):
                continue
            ax.text(
                lon,
                lat,
                f"{val:.0f}",
                transform=ccrs.PlateCarree(),
                fontsize=8,
                fontweight="bold",
                color="#111111",
                ha="center",
                va="center",
                zorder=6,
                clip_on=True,
                path_effects=halo,
            )
