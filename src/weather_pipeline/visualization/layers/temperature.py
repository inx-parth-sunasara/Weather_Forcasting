"""2 m Temperature layer visualization with dense 1 degF contours and shapefile borders."""

from __future__ import annotations

import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union, Tuple
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs

from ..map_renderer import MapRenderer
from ..fast_renderer import FastTemperatureRenderer
from ..styles import get_temperature_cmap
from ...processing.grib_reader import GribReader
from ...processing.unit_converter import UnitConverter


class TemperatureLayerRenderer:
    """Renders 2 m Temperature maps with smooth 1 degF contours, client shapefiles, and branding."""

    @classmethod
    def render(
        cls,
        grib_path: Path,
        region_cfg: Dict[str, Any],
        colortables_cfg: Dict[str, Any],
        dest_path: Path,
        branding_cfg: Optional[Dict[str, Any]] = None,
        model_id: str = "gfs",
        model_display: str = "GFS",
        pad_deg: float = 25.0,
        colortable_key: str = "temperature",
        return_metrics: bool = False,
        use_fast: bool = True,
    ) -> Union[Path, Tuple[Path, Dict[str, float]]]:
        bounds = region_cfg.get("bounds", {"lon_min": -124.0, "lon_max": -68.0, "lat_min": 21.0, "lat_max": 53.0})
        lat_bounds = (max(-90.0, bounds["lat_min"] - pad_deg), min(90.0, bounds["lat_max"] + pad_deg))
        lon_bounds = (bounds["lon_min"] - pad_deg, bounds["lon_max"] + pad_deg)

        # 1. Read raw grid & convert units
        t_ext0 = time.perf_counter()
        vals, lats, lons, meta = GribReader.read_message(
            grib_path,
            msg_index=1,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
        )

        # 2. Convert units: Kelvin -> Fahrenheit
        units = meta.get("units", "")
        if "K" in units or np.nanmean(vals) > 150.0:
            fahrenheit = UnitConverter.kelvin_to_fahrenheit(vals)
        else:
            fahrenheit = vals
        extract_s = time.perf_counter() - t_ext0

        init_dt = meta.get("analDate")
        valid_date = meta.get("validityDate")
        valid_time = meta.get("validityTime")
        hour = int(meta.get("endStep", 0))

        if init_dt and isinstance(init_dt, datetime):
            init_str = f"{init_dt:%Hz %b %d %Y}"
        else:
            init_str = "00z Nov 24 2026"

        if valid_date and valid_time is not None:
            valid_dt = datetime.strptime(f"{int(valid_date)}{int(valid_time):04d}", "%Y%m%d%H%M")
            valid_str = f"{valid_dt:%Hz %b %d %Y}"
        else:
            valid_str = init_str

        subtitle = f"Init: {init_str}   valid: {valid_str}   Forecast Hour: [{hour}]"

        if use_fast:
            _, fast_m = FastTemperatureRenderer.render_frame(
                vals_f=fahrenheit,
                lats=lats,
                lons=lons,
                subtitle=subtitle,
                dest_path=dest_path,
                region_cfg=region_cfg,
                colortables_cfg=colortables_cfg,
                branding_cfg=branding_cfg,
                model_id=model_id,
                model_display=model_display,
                colortable_key=colortable_key,
            )
            if return_metrics:
                return dest_path, {"extract_s": extract_s, "render_s": fast_m["render_s"]}
            return dest_path

        t_ren0 = time.perf_counter()

        # 3. Setup map figure driven by region config & lat/lon tick preference
        show_ticks = (branding_cfg or {}).get("models", {}).get(model_id, {}).get("show_latlon_ticks", False)
        grat_cfg = (branding_cfg or {}).get("graticule", {})
        fig, ax = MapRenderer.create_map(region_cfg, show_latlon_ticks=show_ticks, graticule_cfg=grat_cfg)

        # 4. Color map and smooth contours from colortables config
        temp_colortable = colortables_cfg.get(colortable_key, colortables_cfg.get("temperature", {}))
        stops = temp_colortable.get("stops", [])
        cmap = get_temperature_cmap(stops)
        low, high = stops[0][0], stops[-1][0]
        levels = np.arange(low, high + 1.0, 1.0)

        fill = ax.contourf(
            lons,
            lats,
            fahrenheit,
            levels=levels,
            cmap=cmap,
            extend="both",
            transform=ccrs.PlateCarree(),
            zorder=2,
        )

        # 5. Client shapefiles boundaries, land numbers & color bar
        MapRenderer.add_features(ax, base_water=False)
        show_station_numbers = (branding_cfg or {}).get("show_station_numbers", True)
        if show_station_numbers:
            MapRenderer.stamp_temperature_values(ax, lons, lats, fahrenheit, bounds)
        MapRenderer.horizontal_bar(fig, fill, np.arange(-40, 121, 10), "°F")

        # 6. Title block & branding
        init_dt = meta.get("analDate")
        valid_date = meta.get("validityDate")
        valid_time = meta.get("validityTime")
        hour = int(meta.get("endStep", 0))

        if init_dt and isinstance(init_dt, datetime):
            init_str = f"{init_dt:%Hz %b %d %Y}"
        else:
            init_str = "00z Nov 24 2026"

        if valid_date and valid_time is not None:
            valid_dt = datetime.strptime(f"{int(valid_date)}{int(valid_time):04d}", "%Y%m%d%H%M")
            valid_str = f"{valid_dt:%Hz %b %d %Y}"
        else:
            valid_str = init_str

        title = f"{model_display.upper()} 2M TEMPERATURE [°F]"
        subtitle = f"Init: {init_str}   valid: {valid_str}   Forecast Hour: [{hour}]"
        MapRenderer.add_titles(fig, title, subtitle)
        MapRenderer.add_branding(fig, ax, model_id=model_id, branding_cfg=branding_cfg)

        # 7. Save output
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dpi = region_cfg.get("figure", {}).get("dpi", 150)
        fig.savefig(dest_path, dpi=dpi, facecolor="white")
        plt.close(fig)

        # Optimize file size to stay well under 700 KB
        from PIL import Image
        with Image.open(dest_path) as im:
            im_rgb = im.convert("RGB")
            im_opt = im_rgb.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            im_opt.save(dest_path, optimize=True)

        render_s = time.perf_counter() - t_ren0
        if return_metrics:
            return dest_path, {"extract_s": extract_s, "render_s": render_s}
        return dest_path
