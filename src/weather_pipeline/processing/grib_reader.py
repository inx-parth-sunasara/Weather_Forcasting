"""GRIB message reader interface supporting pygrib and cfgrib."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Dict, Any, Optional
import numpy as np
from ..core.exceptions import GribProcessingError


class GribReader:
    """Extracts 2D grid values and geographic coordinates from GRIB2 files."""

    @staticmethod
    def read_message(
        grib_path: Path,
        msg_index: int = 1,
        lat_bounds: Optional[Tuple[float, float]] = None,
        lon_bounds: Optional[Tuple[float, float]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        if not grib_path.exists():
            raise GribProcessingError(f"GRIB file does not exist: {grib_path}")

        try:
            import pygrib
        except ImportError as e:
            raise GribProcessingError("pygrib is required to read raw GRIB2 files") from e

        try:
            grbs = pygrib.open(str(grib_path))
            msg = grbs.message(msg_index)

            grid_type = getattr(msg, "gridType", "regular_ll")
            if lat_bounds and lon_bounds and grid_type == "regular_ll":
                vals, lats, lons = msg.data(
                    lat1=lat_bounds[0],
                    lat2=lat_bounds[1],
                    lon1=lon_bounds[0] % 360,
                    lon2=lon_bounds[1] % 360,
                )
            else:
                vals, lats, lons = msg.data()

            def _safe(k: str, default: Any = None) -> Any:
                try:
                    return msg[k]
                except Exception:
                    return default

            grid_proj: Dict[str, Any] = {
                "gridType": grid_type,
                "uvRelativeToGrid": int(_safe("uvRelativeToGrid", 0) or 0),
            }
            if grid_type == "lambert":
                projp = dict(getattr(msg, "projparams", {}))
                lov = float(_safe("LoVInDegrees", projp.get("lon_0", 262.5)))
                if lov > 180.0:
                    lov -= 360.0
                grid_proj.update({
                    "projparams": projp,
                    "Dx": float(_safe("DxInMetres", 3000.0)),
                    "Dy": float(_safe("DyInMetres", 3000.0)),
                    "lat_first": float(_safe("latitudeOfFirstGridPointInDegrees", 0.0)),
                    "lon_first": float(_safe("longitudeOfFirstGridPointInDegrees", 0.0)),
                    "LaD": float(_safe("LaDInDegrees", projp.get("lat_1", 38.5))),
                    "LoV": lov,
                })

            metadata = {
                "name": getattr(msg, "name", ""),
                "units": getattr(msg, "units", ""),
                "analDate": getattr(msg, "analDate", None),
                "validityDate": getattr(msg, "validityDate", None),
                "validityTime": getattr(msg, "validityTime", None),
                "endStep": getattr(msg, "endStep", 0),
                "grid_proj": grid_proj,
            }
            grbs.close()

            # Normalize masked array and longitudes
            if np.ma.isMaskedArray(vals):
                vals = np.ma.filled(vals.astype(float), np.nan)
            else:
                vals = np.asarray(vals, dtype=float)

            lats = np.asarray(lats, dtype=float)
            lons = np.asarray(lons, dtype=float)
            lons = np.where(lons > 180.0, lons - 360.0, lons)

            return vals, lats, lons, metadata
        except Exception as e:
            raise GribProcessingError(f"Failed reading GRIB file {grib_path}: {e}") from e

    @staticmethod
    def rotate_uv_to_earth(
        u: np.ndarray,
        v: np.ndarray,
        lons: np.ndarray,
        grid_proj: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Rotate grid-relative (u, v) winds to earth-relative (East, North) when uvRelativeToGrid == 1."""
        if not grid_proj or int(grid_proj.get("uvRelativeToGrid", 0)) != 1:
            return u, v
        if grid_proj.get("gridType") != "lambert":
            return u, v

        lad = float(grid_proj.get("LaD", grid_proj.get("projparams", {}).get("lat_1", 38.5)))
        lov = float(grid_proj.get("LoV", grid_proj.get("projparams", {}).get("lon_0", -97.5)))
        if lov > 180.0:
            lov -= 360.0
        lons_180 = np.where(lons > 180.0, lons - 360.0, lons)
        angle = np.sin(np.radians(lad)) * np.radians(lons_180 - lov)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        u_earth = u * cos_a + v * sin_a
        v_earth = -u * sin_a + v * cos_a
        return u_earth, v_earth
