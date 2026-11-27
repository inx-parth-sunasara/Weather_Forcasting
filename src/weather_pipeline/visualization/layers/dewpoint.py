"""2 m Dew Point layer visualization using fast static overlay + raster LUT."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple

import numpy as np

from ..fast_renderer import FastTemperatureRenderer
from ...processing.grib_reader import GribReader
from ...processing.unit_converter import UnitConverter


class DewpointLayerRenderer:
    """Renders 2 m Dew Point maps using Pivotal-sampled brown-to-green palette."""

    @classmethod
    def render(
        cls,
        grib_path: Path,
        region_cfg: Dict[str, Any],
        colortables_cfg: Dict[str, Any],
        dest_path: Path,
        branding_cfg: Optional[Dict[str, Any]] = None,
        model_id: str = "gfs",
        model_display: str = "GFS 0.25 deg",
        pad_deg: float = 25.0,
        colortable_key: str = "dewpoint_pivotal_sampled",
        return_metrics: bool = False,
    ) -> Union[Path, Tuple[Path, Dict[str, float]]]:
        bounds = region_cfg.get("bounds", {"lon_min": -124.0, "lon_max": -65.0, "lat_min": 18.0, "lat_max": 53.0})
        lat_bounds = (max(-90.0, bounds["lat_min"] - pad_deg), min(90.0, bounds["lat_max"] + pad_deg))
        lon_bounds = (bounds["lon_min"] - pad_deg, bounds["lon_max"] + pad_deg)

        t_ext0 = time.perf_counter()
        vals, lats, lons, meta = GribReader.read_message(
            grib_path,
            msg_index=1,
            lat_bounds=lat_bounds,
            lon_bounds=lon_bounds,
        )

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
            init_str = "00z Nov 25 2026"

        if valid_date and valid_time is not None:
            valid_dt = datetime.strptime(f"{int(valid_date)}{int(valid_time):04d}", "%Y%m%d%H%M")
            valid_str = f"{valid_dt:%Hz %b %d %Y}"
        else:
            valid_str = init_str

        subtitle = f"Init: {init_str}   valid: {valid_str}   Forecast Hour: [{hour}]"
        title_text = f"{model_display} 2M DEW POINT [degF]"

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
            title_text=title_text,
            cbar_ticks=list(range(-40, 81, 10)),
            cbar_label="degF",
        )
        if return_metrics:
            return dest_path, {"extract_s": extract_s, "render_s": fast_m["render_s"]}
        return dest_path
