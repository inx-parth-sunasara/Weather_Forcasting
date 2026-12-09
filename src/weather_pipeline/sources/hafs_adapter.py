"""HAFS-A / HAFS-B source adapter: NOMADS active-storm discovery, byte-range queries, and storm-grid loading."""

from __future__ import annotations

import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from weather_pipeline.ingestion.cycle_resolver import STANDARD_CYCLES, SourceUnavailableError


class HAFSAdapter:
    """Handles active storm discovery and GRIB2 field extraction for storm-following HAFS models."""

    @staticmethod
    def nomads_prefix(model: str) -> str:
        if model == "hafsa":
            return "hfsa"
        if model == "hafsb":
            return "hfsb"
        return model

    @classmethod
    def discover_active_storms(
        cls,
        model: str,
        mcfg: Dict[str, Any],
        hours: List[int],
        now_utc: Optional[datetime] = None,
        lookback_days: int = 3,
        max_storms: Optional[int] = None,
        progressive: bool = False,
        cycle_override: Optional[str] = None,
    ) -> List[Tuple[str, str, str]]:
        """Discover active storm IDs in the newest available NOMADS cycle for `model`.

        Returns a list of `(date_str, cycle_str, storm_id)` tuples (up to `max_storms`).
        When `progressive=False`, only storms that have all `hours` available are returned.
        When `progressive=True`, storms in the newest cycle that have at least one requested
        hour available are returned.
        """
        base_url = mcfg["sources"]["primary"]["base_url"].rstrip("/")
        prefix = cls.nomads_prefix(model)
        ref_dt = now_utc or datetime.now(timezone.utc)
        req_hours = sorted(set(hours))
        limit = int(max_storms if max_storms is not None else mcfg.get("max_storms_per_cycle", 3))
        eff_lookback = int(mcfg.get("lookback_days", lookback_days))

        cycles = STANDARD_CYCLES
        if cycle_override:
            c_norm = str(cycle_override).lower().rstrip("z").zfill(2)
            cycles = (c_norm,)

        for day_offset in range(eff_lookback + 1):
            d_str = (ref_dt - timedelta(days=day_offset)).strftime("%Y%m%d")
            for cyc in cycles:
                cyc_dt = datetime.strptime(f"{d_str}{cyc}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
                if cyc_dt > ref_dt:
                    continue
                dir_url = f"{base_url}/{prefix}.{d_str}/{cyc}/"
                try:
                    req = urllib.request.Request(dir_url, headers={"User-Agent": "SpartanWeatherPipeline/1.0"})
                    html = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", errors="replace")
                except Exception:
                    continue
                idx_files = re.findall(r'href="([^"]+\.storm\.atm\.f\d{3}\.grb2\.idx)"', html)
                storms = sorted({fn.split(".")[0] for fn in idx_files})
                if not storms:
                    continue

                matched: List[Tuple[str, str, str]] = []
                for st in storms:
                    avail_hrs = {
                        int(m.group(1))
                        for fn in idx_files
                        if fn.startswith(f"{st}.")
                        for m in [re.search(r"\.f(\d{3})\.", fn)]
                        if m
                    }
                    if progressive:
                        if any(h in avail_hrs for h in req_hours):
                            matched.append((d_str, cyc, st))
                    else:
                        if all(h in avail_hrs for h in req_hours):
                            matched.append((d_str, cyc, st))
                    if len(matched) >= limit:
                        break
                if matched:
                    return matched

        raise SourceUnavailableError(f"No {'partial or complete' if progressive else 'complete'} storm+cycle found for {model} on NOMADS")

    @classmethod
    def resolve_storm_and_cycle(
        cls,
        model: str,
        mcfg: Dict[str, Any],
        hours: List[int],
        now_utc: Optional[datetime] = None,
        lookback_days: int = 2,
        progressive: bool = False,
        cycle_override: Optional[str] = None,
    ) -> Tuple[str, str, str]:
        """Return the first `(date_str, cycle_str, storm_id)` from `discover_active_storms`."""
        found = cls.discover_active_storms(
            model=model,
            mcfg=mcfg,
            hours=hours,
            now_utc=now_utc,
            lookback_days=lookback_days,
            max_storms=1,
            progressive=progressive,
            cycle_override=cycle_override,
        )
        return found[0]

    @staticmethod
    def level_to_tag(level_str: str) -> str:
        return level_str.strip().replace(" ", "_")

    @classmethod
    def required_queries_for_layer(cls, lcfg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build GRIB byte-range queries from a HAFS layer config (`layers.yaml`)."""
        kind = lcfg["kind"]
        qs: List[Dict[str, Any]] = []
        seen: set[Tuple[str, str]] = set()

        def _add(var: str, level: str) -> None:
            key = (var, level)
            if key not in seen:
                seen.add(key)
                qs.append({"var": var, "level": level, "tag": f"{var}_{cls.level_to_tag(level)}"})

        if kind == "refc_mslp":
            _add(lcfg.get("var", "REFC"), lcfg.get("level", "entire atmosphere (considered as a single layer)"))
        elif kind in ("wind_mslp", "mslp_wind_10m"):
            _add(lcfg.get("u_var", "UGRD"), lcfg.get("level", "10 m above ground"))
            _add(lcfg.get("v_var", "VGRD"), lcfg.get("level", "10 m above ground"))
        elif kind in ("vort_850mb", "vort_abs", "vort"):
            _add(lcfg.get("var", "ABSV"), lcfg.get("level", "850 mb"))
        elif kind == "rh_mean":
            for lvl in lcfg["levels"]:
                _add("RH", lvl)
        elif kind == "pwat_mslp":
            _add(lcfg.get("var", "PWAT"), lcfg.get("level", "entire atmosphere (considered as a single layer)"))
        elif kind == "upper_wind":
            lvl = lcfg["level"]
            _add("UGRD", lvl)
            _add("VGRD", lvl)
            _add("HGT", lvl)
        elif kind in ("temp_f", "percent", "sim_ir"):
            _add(lcfg["var"], lcfg["level"])

        # Contours overlay (default PRMSL if mslp_var/contours configured)
        contours_cfg = lcfg.get("contours") or {}
        if contours_cfg:
            cvar = contours_cfg.get("var", "PRMSL")
            clvl = contours_cfg.get("level", "mean sea level")
            _add(cvar, clvl)
        elif lcfg.get("mslp_var"):
            _add("PRMSL", lcfg.get("mslp_level", "mean sea level"))

        # Header stats may need PRMSL even if contours are HGT
        if lcfg.get("header_stats"):
            _add("PRMSL", lcfg.get("mslp_level", "mean sea level"))

        # Wind barbs overlay
        barbs_cfg = lcfg.get("barbs") or {}
        for lvl in barbs_cfg.get("levels") or []:
            _add("UGRD", lvl)
            _add("VGRD", lvl)

        return qs

    @staticmethod
    def load_storm_field_and_overlays(
        lcfg: Dict[str, Any],
        hour_paths_h: Dict[Tuple[str, str, Optional[str]], Path],
        open_da_fn,
    ) -> Dict[str, Any]:
        """Load primary 2D field, optional contour field, optional wind barbs, and MSLP for stats."""
        kind = lcfg["kind"]

        def _get_da(var: str, level: str):
            p = hour_paths_h[(var, level, None)]
            return open_da_fn(p)

        lats2d = None
        lons2d = None

        def _extract_grid(da) -> np.ndarray:
            nonlocal lats2d, lons2d
            if lats2d is None:
                lats1d = da.latitude.values
                lons1d = da.longitude.values
                lons2d, lats2d = np.meshgrid(lons1d, lats1d) if lats1d.ndim == 1 else (lons1d, lats1d)
            return da.values

        # Load wind barbs first (also supplies wind for wind_mslp)
        barbs_cfg = lcfg.get("barbs") or {}
        u_kt = v_kt = None
        barb_levels = barbs_cfg.get("levels") or []
        if barb_levels:
            u_list, v_list = [], []
            for lvl in barb_levels:
                if ("UGRD", lvl, None) in hour_paths_h and ("VGRD", lvl, None) in hour_paths_h:
                    u_list.append(_extract_grid(_get_da("UGRD", lvl)) * 1.943844)
                    v_list.append(_extract_grid(_get_da("VGRD", lvl)) * 1.943844)
            if u_list:
                if len(u_list) == 1:
                    u_kt, v_kt = u_list[0], v_list[0]
                else:
                    u_kt = np.nanmean(np.stack(u_list, axis=0), axis=0)
                    v_kt = np.nanmean(np.stack(v_list, axis=0), axis=0)

        mslp_hpa = None
        if ("PRMSL", "mean sea level", None) in hour_paths_h:
            mslp_raw = _extract_grid(_get_da("PRMSL", "mean sea level"))
            mslp_hpa = mslp_raw / 100.0 if np.nanmax(mslp_raw) > 2000 else mslp_raw

        # Primary field
        if kind == "refc_mslp":
            field = _extract_grid(_get_da(lcfg.get("var", "REFC"), lcfg.get("level", "entire atmosphere (considered as a single layer)")))
        elif kind in ("wind_mslp", "mslp_wind_10m"):
            if u_kt is None or v_kt is None:
                u_kt = _extract_grid(_get_da(lcfg.get("u_var", "UGRD"), lcfg.get("level", "10 m above ground"))) * 1.943844
                v_kt = _extract_grid(_get_da(lcfg.get("v_var", "VGRD"), lcfg.get("level", "10 m above ground"))) * 1.943844
            field = np.hypot(u_kt, v_kt)
        elif kind in ("vort_850mb", "vort_abs", "vort"):
            raw = _extract_grid(_get_da(lcfg.get("var", "ABSV"), lcfg.get("level", "850 mb")))
            sign = np.where(lats2d < 0, -1.0, 1.0)
            field = raw * sign * 1e5
        elif kind == "rh_mean":
            rh_stack = [_extract_grid(_get_da("RH", lvl)) for lvl in lcfg["levels"]]
            field = np.nanmean(np.stack(rh_stack, axis=0), axis=0)
        elif kind == "pwat_mslp":
            pw_raw = _extract_grid(_get_da(lcfg.get("var", "PWAT"), lcfg.get("level", "entire atmosphere (considered as a single layer)")))
            unit_scale = float(lcfg.get("unit_scale", 1.0))
            field = pw_raw * unit_scale
        elif kind == "sim_ir":
            raw = _extract_grid(_get_da(lcfg["var"], lcfg["level"]))
            raw = np.where((raw >= 9000.0) | (raw <= 0.0), np.nan, raw)
            field = raw * float(lcfg.get("scale", 1.0)) + float(lcfg.get("offset", -273.15))
        else:
            raise ValueError(f"Unsupported HAFS layer kind: {kind}")

        # Contour field
        contours_cfg = lcfg.get("contours") or {}
        cvar = contours_cfg.get("var", "PRMSL")
        if cvar == "PRMSL":
            contour_field = mslp_hpa
        else:
            clvl = contours_cfg.get("level", "850 mb")
            c_raw = _extract_grid(_get_da(cvar, clvl))
            contour_field = c_raw * float(contours_cfg.get("scale", 0.1))

        return {
            "field": field,
            "lons2d": lons2d,
            "lats2d": lats2d,
            "contour_field": contour_field,
            "mslp_hpa": mslp_hpa,
            "u_kt": u_kt,
            "v_kt": v_kt,
        }
