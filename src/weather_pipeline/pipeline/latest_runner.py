"""Config-driven latest-cycle pipeline runner, dry-run planner, and QC verifier."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import xarray as xr
import yaml
from PIL import Image

from ..core.config import load_config, Settings
from ..core.exceptions import SourceUnavailableError
from ..core.logging import get_logger
from ..ingestion.cycle_resolver import CycleResolver, STANDARD_CYCLES, HOURLY_CYCLES
from ..ingestion.download_manager import DownloadManager
from ..ingestion.index_parser import GribIndexParser
from ..outputs.gif_generator import GifGenerator
from ..processing.grib_reader import GribReader
from ..processing.unit_converter import UnitConverter
from ..sources.aws_s3 import AWSS3Source
from ..sources.fallback import SourceManager
from ..sources.hafs_adapter import HAFSAdapter
from ..sources.noaa_nomads import NOAANOMADSSource
from ..storage.local_storage import LocalStorageBackend
from ..storage.retention import RetentionManager
from ..storage.s3_storage import S3StorageBackend, build_s3_backend_from_settings
from ..visualization.contour_overlay import ContourOverlay
from ..visualization.fast_renderer import FastTemperatureRenderer
from ..visualization.hafs_renderer import build_colortable_cmap_norm, open_first_da, render_hafs_frame

logger = get_logger(__name__)

_WORKER_CFG_CACHE: Dict[Tuple[str, int], Tuple[Settings, Dict[str, Any], Dict[str, Any]]] = {}
_WORKER_S3_CACHE: Dict[Tuple[str, str, str, str, str], Optional[S3StorageBackend]] = {}


def _get_cached_configs(config_dir: Path) -> Tuple[Settings, Dict[str, Any], Dict[str, Any]]:
    """Cache parsed Settings, pipeline_layers, and raw settings.yaml per worker process."""
    cdir = Path(config_dir).resolve()
    mtimes = []
    for fn in ("settings.yaml", "models.yaml", "layers.yaml", "colortables.yaml", "regions.yaml", "branding.yaml"):
        p = cdir / fn
        if p.exists():
            mtimes.append(p.stat().st_mtime_ns)
    key = (str(cdir), max(mtimes) if mtimes else 0)
    if key in _WORKER_CFG_CACHE:
        return _WORKER_CFG_CACHE[key]
    s = load_config(cdir)
    pl = load_pipeline_layers(cdir)
    raw_scfg = yaml.safe_load((cdir / "settings.yaml").read_text(encoding="utf-8")) or {}
    if len(_WORKER_CFG_CACHE) >= 4:
        _WORKER_CFG_CACHE.clear()
    _WORKER_CFG_CACHE[key] = (s, pl, raw_scfg)
    return s, pl, raw_scfg


def _get_cached_s3_backend(raw_settings_cfg: Dict[str, Any]) -> Optional[S3StorageBackend]:
    """Cache S3StorageBackend (boto3 client) per worker process."""
    st = raw_settings_cfg.get("storage") or {}
    s3c = st.get("s3") or {}
    key = (
        str(os.environ.get("STORAGE_BACKEND") or st.get("backend") or "local"),
        str(os.environ.get("S3_BUCKET") or s3c.get("bucket") or ""),
        str(os.environ.get("AWS_ENDPOINT_URL") or s3c.get("endpoint_url") or ""),
        str(os.environ.get("S3_PREFIX") or s3c.get("prefix") or ""),
        str(os.environ.get("AWS_REGION") or s3c.get("region") or ""),
    )
    if key not in _WORKER_S3_CACHE:
        _WORKER_S3_CACHE[key] = build_s3_backend_from_settings(raw_settings_cfg)
    return _WORKER_S3_CACHE[key]


def load_pipeline_layers(config_dir: Path) -> Dict[str, Any]:
    """Load `pipeline_layers` section from config/layers.yaml."""
    raw = yaml.safe_load((Path(config_dir) / "layers.yaml").read_text(encoding="utf-8")) or {}
    return raw.get("pipeline_layers", {})


def expand_layer_hours(
    model: str,
    lcfg: Dict[str, Any],
    model_cfg: Optional[Dict[str, Any]] = None,
    cycle: Optional[str] = None,
    layer_id: Optional[str] = None,
    max_hour: Optional[int] = None,
) -> List[int]:
    """Expand forecast hour config (models.yaml + layer overrides) into sorted integer list."""
    if model_cfg is not None:
        return CycleResolver.get_hours_for_model(
            model_cfg=model_cfg,
            cycle=cycle,
            layer_id=layer_id,
            layer_cfg=lcfg,
            max_hour=max_hour,
            model_name=model,
        )
    hcfg = (lcfg.get("hours") or {}).get(model)
    if not hcfg:
        return []
    if "values" in hcfg:
        hrs = sorted(int(h) for h in hcfg["values"])
    else:
        start = int(hcfg.get("start", 0))
        end = int(hcfg.get("end", 0))
        step = int(hcfg.get("step", 1))
        hrs = list(range(start, end + 1, step))
    if max_hour is not None:
        hrs = [h for h in hrs if h <= int(max_hour)]
    return hrs


def apcp_total_ftime(h: int) -> str:
    if h >= 24 and h % 24 == 0:
        return f"0-{h // 24} day acc fcst"
    return f"0-{h} hour acc fcst"


def _layer_level(lcfg: Dict[str, Any], model: str) -> Any:
    """Return model-specific GRIB level override if configured, else default level."""
    by_model = lcfg.get("level_by_model") or {}
    return by_model.get(model, lcfg.get("level"))


def _apply_stream_name(path_rel: str, stream_name: str, model_name: Optional[str] = None) -> str:
    if not stream_name:
        return path_rel
    if model_name == "hrrr" or (model_name is None and "wrfsfc" in path_rel):
        return path_rel.replace("wrfsfc", stream_name)
    if model_name == "rrfs" or (model_name is None and "2dfld" in path_rel):
        return path_rel.replace("2dfld", stream_name)
    return path_rel


_PALETTE_SOURCES_CACHE: Dict[str, Dict[str, Any]] = {}


def resolve_palette_confirmation(
    project_root: Path,
    model_id: str,
    layer_id: str,
    lcfg: Dict[str, Any],
    mcfg: Optional[Dict[str, Any]] = None,
) -> str:
    """Return the manifest palette status derived from the layer's real palette record.

    Precedence: palette_sources.yaml ``model_layer_overrides`` ("<model>.<layer>") ->
    the layer's own ``status`` -> ``palettes[<colortable>].status``. Anything unresolved is
    ``"unconfirmed"``; it never defaults to ``"verified"``. A model-level
    ``palette_confirmation`` is kept as a stricter cap when the layer would otherwise read
    ``"verified"``.
    """
    key = str(project_root)
    cfg = _PALETTE_SOURCES_CACHE.get(key)
    if cfg is None:
        try:
            cfg = yaml.safe_load((Path(project_root) / "config" / "palette_sources.yaml").read_text(encoding="utf-8")) or {}
        except Exception as exc:  # missing/invalid file must not break rendering
            logger.warning("palette_sources.yaml unavailable (%s); palette status = unconfirmed", exc)
            cfg = {}
        _PALETTE_SOURCES_CACHE[key] = cfg
    override = (cfg.get("model_layer_overrides") or {}).get(f"{model_id}.{layer_id}") or {}
    palette = (cfg.get("palettes") or {}).get(str(lcfg.get("colortable") or "")) or {}
    raw = override.get("status") or lcfg.get("status") or palette.get("status")
    status = str(raw).strip().lower() if raw else "unconfirmed"
    model_cap = str((mcfg or {}).get("palette_confirmation") or "").strip().lower()
    if status == "verified" and model_cap and model_cap != "verified":
        return model_cap
    return status


def required_queries_for_layer_hour(
    model: str,
    layer_id: str,
    lcfg: Dict[str, Any],
    hour: int,
) -> List[Dict[str, Any]]:
    """Return GRIB queries required to compute `layer_id` at forecast `hour`."""
    if model.startswith("hafs"):
        return HAFSAdapter.required_queries_for_layer(lcfg)
    kind = lcfg["kind"]
    qs: List[Dict[str, Any]] = []
    if kind in ("temp_f", "percent"):
        qs.append({"var": lcfg["var"], "level": _layer_level(lcfg, model), "tag": lcfg["var"]})
    elif kind == "wind_mslp":
        mslp_v = lcfg["mslp_var"][model]
        qs.extend([
            {"var": lcfg["u_var"], "level": lcfg["level"], "tag": lcfg["u_var"]},
            {"var": lcfg["v_var"], "level": lcfg["level"], "tag": lcfg["v_var"]},
            {"var": mslp_v, "level": lcfg["mslp_level"], "tag": mslp_v},
        ])
    elif kind == "upper_wind":
        lvl = lcfg["level"]
        qs.extend([
            {"var": "UGRD", "level": lvl, "tag": "UGRD"},
            {"var": "VGRD", "level": lvl, "tag": "VGRD"},
        ])
        if lcfg.get("style") not in ("client_streamlines", "wind_barbs"):
            qs.append({"var": "HGT", "level": lvl, "tag": "HGT"})
    elif kind == "rh_mean":
        for lvl in lcfg["levels"]:
            qs.append({"var": "RH", "level": lvl, "tag": "RH"})
    elif kind == "pwat_mslp":
        mslp_v = lcfg["mslp_var"][model]
        qs.extend([
            {"var": lcfg["var"], "level": lcfg["level"], "tag": lcfg["var"]},
            {"var": mslp_v, "level": lcfg["mslp_level"], "tag": mslp_v},
        ])
    elif kind == "qpf_total":
        if hour > 0:
            qs.append({"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(hour), "tag": "APCP_TOTAL"})
        else:
            qs.append({"var": "TMP", "level": "2 m above ground", "tag": "TMP"})
    elif kind == "snowfall_total":
        if hour > 0:
            if str(lcfg.get("method", "ten_to_one")) == "asnow":
                qs.append({"var": "ASNOW", "level": "surface", "ftime": apcp_total_ftime(hour), "tag": "ASNOW_TOTAL"})
            else:
                qs.append({"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(hour), "tag": "APCP_TOTAL"})
                qs.append({"var": "CSNOW", "level": "surface", "tag": "CSNOW"})
        else:
            qs.append({"var": "TMP", "level": "2 m above ground", "tag": "TMP"})
    elif kind == "snowfall_window":
        win = int(lcfg["window_hours"])
        if hour >= win:
            qs.append({"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(hour), "tag": "APCP_TOTAL"})
            qs.append({"var": "CSNOW", "level": "surface", "tag": "CSNOW"})
        if hour > win:
            qs.append({"__extra_hour": hour - win, "var": "APCP", "level": "surface",
                       "ftime": apcp_total_ftime(hour - win), "tag": "APCP_TOTAL"})
    elif kind == "mslp_only":
        mslp_v = lcfg["mslp_var"][model]
        qs.append({"var": mslp_v, "level": lcfg["mslp_level"], "tag": mslp_v})
    elif kind == "qpf_mslp":
        mslp_v = lcfg["mslp_var"][model]
        qs.append({"var": mslp_v, "level": lcfg["mslp_level"], "tag": mslp_v})
        if hour > 0:
            qs.append({"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(hour), "tag": "APCP_TOTAL"})
    elif kind == "categorical_ptype":
        for pv in lcfg.get("vars", ["CRAIN", "CSNOW", "CFRZR", "CICEP"]):
            qs.append({"var": pv, "level": lcfg.get("level", "surface"), "tag": pv})
        qs.append({"var": "PRATE", "level": lcfg.get("level", "surface"), "tag": "PRATE"})
    elif kind == "temp_wind_mslp":
        lv = lcfg["level"]
        mslp_v = lcfg["mslp_var"][model]
        qs.extend([
            {"var": "TMP", "level": lv, "tag": "TMP"},
            {"var": "UGRD", "level": lv, "tag": "UGRD"},
            {"var": "VGRD", "level": lv, "tag": "VGRD"},
            {"var": mslp_v, "level": lcfg["mslp_level"], "tag": mslp_v},
        ])
    elif kind == "qpf_step_1h" and hour >= 1:
        qs.append({"var": "APCP", "level": "surface", "ftime": f"{hour - 1}-{hour} hour acc fcst", "tag": "APCP_1H"})
    elif kind == "qpf_window":
        win = int(lcfg["window_hours"])
        if hour > 0:
            qs.append({"var": "APCP", "level": "surface", "ftime": apcp_total_ftime(hour), "tag": "APCP_TOTAL"})
        if hour > win:
            qs.append({"__extra_hour": hour - win, "var": "APCP", "level": "surface",
                       "ftime": apcp_total_ftime(hour - win), "tag": "APCP_TOTAL"})
    elif kind == "heat_index":
        qs.extend([
            {"var": "TMP", "level": "2 m above ground", "tag": "TMP"},
            {"var": "RH", "level": "2 m above ground", "tag": "RH"},
        ])
        if str(lcfg.get("below_threshold", "apparent")) == "apparent":
            qs.extend([
                {"var": "UGRD", "level": "10 m above ground", "tag": "UGRD"},
                {"var": "VGRD", "level": "10 m above ground", "tag": "VGRD"},
            ])
    elif kind == "wind_chill":
        qs.extend([
            {"var": "TMP", "level": "2 m above ground", "tag": "TMP"},
            {"var": "UGRD", "level": "10 m above ground", "tag": "UGRD"},
            {"var": "VGRD", "level": "10 m above ground", "tag": "VGRD"},
        ])
    elif kind == "scalar":
        lv = (lcfg.get("level_by_model") or {}).get(model, lcfg["level"])
        qs.append({"var": lcfg["var"], "level": lv, "tag": lcfg["var"]})
    elif kind == "thickness_1000_500":
        qs.extend([
            {"var": "HGT", "level": "500 mb", "tag": "HGT500"},
            {"var": "HGT", "level": "1000 mb", "tag": "HGT1000"},
        ])
    elif kind == "tropopause_theta":
        qs.extend([
            {"var": "TMP", "level": "tropopause", "tag": "TMP_TROP"},
            {"var": "PRES", "level": "tropopause", "tag": "PRES_TROP"},
        ])
    elif kind == "vort_rel":
        qs.extend([
            {"var": "ABSV", "level": lcfg["level"], "tag": "ABSV"},
            {"var": "PRES", "level": "surface", "tag": "PRES_SFC"},
        ])
    elif kind == "temp_adv":
        lv = lcfg["level"]
        qs.extend([
            {"var": "UGRD", "level": lv, "tag": "UGRD"},
            {"var": "VGRD", "level": lv, "tag": "VGRD"},
            {"var": "TMP", "level": lv, "tag": "TMP"},
            {"var": "PRES", "level": "surface", "tag": "PRES_SFC"},
        ])
    elif kind == "mslp_change_24h" and hour >= 24:
        qs.extend([
            {"var": "PRMSL", "level": "mean sea level", "tag": "PRMSL"},
            {"__extra_hour": hour - 24, "var": "PRMSL", "level": "mean sea level", "tag": "PRMSL"},
        ])
    elif kind == "bulk_shear_0_6km":
        qs.extend([
            {"var": "UGRD", "level": "500 mb", "tag": "U500"},
            {"var": "VGRD", "level": "500 mb", "tag": "V500"},
            {"var": "UGRD", "level": "10 m above ground", "tag": "U10"},
            {"var": "VGRD", "level": "10 m above ground", "tag": "V10"},
        ])
    elif kind == "cin_sfc":
        qs.append({"var": "CIN", "level": "surface", "tag": "CIN"})
    elif kind == "lapse_rate_700_500":
        qs.extend([
            {"var": "TMP", "level": "700 mb", "tag": "T700"},
            {"var": "TMP", "level": "500 mb", "tag": "T500"},
            {"var": "HGT", "level": "700 mb", "tag": "H700"},
            {"var": "HGT", "level": "500 mb", "tag": "H500"},
            {"var": "PRES", "level": "surface", "tag": "PRES_SFC"},
        ])
    elif kind == "lcl_height":
        qs.extend([
            {"var": "TMP", "level": "2 m above ground", "tag": "T2M"},
            {"var": "DPT", "level": "2 m above ground", "tag": "D2M"},
        ])
    elif kind == "mxuphl_6h_max" and hour >= 1:
        lv = lcfg.get("level", "3000-0 m above ground")
        for hr in range(max(1, hour - 5), hour + 1):
            if hr == hour:
                qs.append({"var": "MXUPHL", "level": lv, "tag": "MXUPHL"})
            else:
                qs.append({"__extra_hour": hr, "var": "MXUPHL", "level": lv, "tag": "MXUPHL"})
    elif kind == "stp_fixed":
        qs.extend([
            {"var": "CAPE", "level": "surface", "tag": "CAPE_SFC"},
            {"var": "CIN", "level": "surface", "tag": "CIN_SFC"},
            {"var": "HLCY", "level": "1000-0 m above ground", "tag": "SRH_1KM"},
            {"var": "VUCSH", "level": "0-6000 m above ground", "tag": "U_SHEAR_6KM"},
            {"var": "VVCSH", "level": "0-6000 m above ground", "tag": "V_SHEAR_6KM"},
            {"var": "HGT", "level": "level of adiabatic condensation from sfc", "tag": "HGT_LCL"},
            {"var": "HGT", "level": "surface", "tag": "HGT_SFC"},
        ])
    elif kind == "scp_sfc":
        qs.extend([
            {"var": "CAPE", "level": "surface", "tag": "CAPE_SFC"},
            {"var": "HLCY", "level": "3000-0 m above ground", "tag": "SRH_3KM"},
            {"var": "VUCSH", "level": "0-6000 m above ground", "tag": "U_SHEAR_6KM"},
            {"var": "VVCSH", "level": "0-6000 m above ground", "tag": "V_SHEAR_6KM"},
        ])
    return qs


SMOKE_LAYERS = {
    "gfs": ["temperature_2m", "dewpoint_2m", "wind_10m_mslp", "cloud_cover_total", "thickness_1000_500", "tropopause_theta"],
    "hrrr": ["temperature_2m", "dewpoint_2m", "wind_10m_mslp", "cloud_cover_total", "gusts_10m", "cape_sfc"],
}
SMOKE_HOURS = {"gfs": [0, 6, 24], "hrrr": [0, 6, 12]}


def get_model_layer_plan(
    settings: Settings,
    pipeline_layers: Dict[str, Any],
    model: str,
    cycle: Optional[str] = None,
    max_hour: Optional[int] = None,
    layers_filter: Optional[List[str]] = None,
    profile: str = "full",
    hours_override: Optional[List[int]] = None,
) -> Tuple[List[str], Dict[str, List[int]]]:
    """Return active layer IDs and required hours map per layer from config."""
    mcfg = settings.models[model]
    skip_statuses = {"DATA_ONLY"}
    if profile == "smoke" and not layers_filter and model in SMOKE_LAYERS:
        active = [lid for lid in SMOKE_LAYERS[model] if lid in pipeline_layers]
    else:
        active = [
            lid for lid in mcfg.get("active_layers", [])
            if (not layers_filter or lid in layers_filter)
            and pipeline_layers.get(lid, {}).get("status") not in skip_statuses
            and pipeline_layers.get(lid, {}).get("colortable") in settings.colortables
        ]
    eff_max = 24 if (profile == "demo" and max_hour is None) else max_hour
    hours_by_layer: Dict[str, List[int]] = {}
    for lid in active:
        lcfg_i = pipeline_layers[lid]
        full_hrs = expand_layer_hours(model, lcfg_i, model_cfg=mcfg, cycle=cycle, layer_id=lid, max_hour=eff_max)
        if hours_override is not None:
            valid_set = set(full_hrs)
            hrs = sorted(h for h in hours_override if h in valid_set)
        elif profile == "smoke" and model in SMOKE_HOURS:
            hrs = list(SMOKE_HOURS[model])
        elif profile == "smoke" and model.startswith("hafs"):
            hrs = full_hrs[:3]
        else:
            hrs = full_hrs
        kind_i = lcfg_i.get("kind")
        if kind_i == "mslp_change_24h":
            hrs = [h for h in hrs if h >= 24]
        elif kind_i in ("qpf_window", "snowfall_window"):
            win_h = int(lcfg_i.get("window_hours", 0))
            hrs = [h for h in hrs if h >= win_h]
        elif kind_i == "qpf_step_1h":
            hrs = [h for h in hrs if h >= 1]
        elif lid == "dswrf_sfc" and model == "gfs":
            hrs = [h for h in hrs if h >= 3]
        hours_by_layer[lid] = hrs
    return active, hours_by_layer


def verify_cycle_complete(
    source_mgr: SourceManager,
    idx_pattern: str,
    date_str: str,
    cycle_str: str,
    required_hours: List[int],
    sample_queries_by_hour: Dict[int, List[Dict[str, Any]]],
) -> Tuple[bool, str]:
    """Verify every required hour .idx exists and key hours contain required fields."""
    if not required_hours:
        return True, "ok"

    # Quick boundary probe first (highest hour usually publishes last)
    max_h = max(required_hours)
    ok_max, _ = source_mgr.check_availability(idx_pattern.format(date=date_str, cycle=cycle_str, hour=max_h))
    if not ok_max:
        return False, f"missing boundary f{max_h:03d}"

    # Verify all required hours exist in parallel
    avail = CycleResolver.check_hours_availability(source_mgr, idx_pattern, date_str, cycle_str, required_hours, max_workers=16)
    if avail["missing_count"] > 0:
        return False, f"missing {avail['missing_count']} hours (first: f{avail['missing_hours'][0]:03d})"

    # Verify fields exist in .idx on representative hours (first non-zero hour and max_h)
    probe_hours = sorted({h for h in [required_hours[0], min(required_hours, key=lambda x: abs(x - 6)), max_h] if h in sample_queries_by_hour})
    for h in probe_hours:
        by_stream: Dict[str, List[Dict[str, Any]]] = {}
        for q in sample_queries_by_hour[h]:
            if "__extra_hour" in q:
                continue
            by_stream.setdefault(str(q.get("stream") or ""), []).append(q)
        base_idx = idx_pattern.format(date=date_str, cycle=cycle_str, hour=h)
        for stream_name, sub_qs in by_stream.items():
            rel_idx = _apply_stream_name(base_idx, stream_name) if stream_name else base_idx
            payload, _ = source_mgr.fetch_with_fallback(rel_idx)
            idx_text = payload.decode("utf-8", errors="replace")
            recs = GribIndexParser.parse(idx_text)
            for q in sub_qs:
                try:
                    GribIndexParser.find_byte_range(recs, var=q["var"], level=q["level"], ftime=q.get("ftime"))
                except Exception as e:
                    return False, f"missing field {q['var']}:{q['level']} at f{h:03d} ({e})"

    return True, "ok"


def resolve_latest_complete_cycle(
    model: str,
    model_cfg: Dict[str, Any],
    source_mgr: SourceManager,
    hours_by_layer: Dict[str, List[int]],
    pipeline_layers: Dict[str, Any],
    now_utc: Optional[datetime] = None,
    lookback_days: int = 2,
    cycle_override: Optional[str] = None,
    max_hour: Optional[int] = None,
    progressive: bool = False,
) -> Tuple[str, str]:
    """Resolve the newest cycle that has ALL required hours (or f000+ in progressive mode)."""
    ref_dt = (now_utc or datetime.now(timezone.utc)) - timedelta(minutes=int(model_cfg.get("latency_minutes", 0)))
    explicit_date: Optional[str] = None
    if cycle_override and "_" in str(cycle_override):
        parts_c = str(cycle_override).strip().split("_", 1)
        explicit_date = parts_c[0]
        cycle_list = [parts_c[1].lower().rstrip("z").zfill(2)]
    elif cycle_override:
        cycle_list = [str(cycle_override).lower().rstrip("z").zfill(2)]
    else:
        cycle_list = (
            HOURLY_CYCLES
            if model == "hrrr"
            else (["21", "18", "15", "12", "09", "06", "03", "00"] if model == "rrfs" else STANDARD_CYCLES)
        )
    idx_pattern = model_cfg["file_patterns"]["index"]

    candidates: List[Tuple[str, str]] = []
    if explicit_date:
        candidates.append((explicit_date, cycle_list[0]))
    else:
        for day_offset in range(lookback_days + 1):
            d_str = (ref_dt - timedelta(days=day_offset)).strftime("%Y%m%d")
            for cyc in cycle_list:
                cyc_dt = datetime.strptime(f"{d_str}{cyc}", "%Y%m%d%H").replace(tzinfo=timezone.utc)
                if cyc_dt <= ref_dt:
                    candidates.append((d_str, cyc))

    for d_str, cyc in candidates:
        cyc_hours_by_layer = {
            lid: expand_layer_hours(
                model, pipeline_layers[lid], model_cfg=model_cfg, cycle=cyc, layer_id=lid, max_hour=max_hour
            )
            for lid in hours_by_layer
        }
        all_hours = sorted({h for hrs in cyc_hours_by_layer.values() for h in hrs})
        sample_q_by_h: Dict[int, List[Dict[str, Any]]] = {}
        for lid, hrs in cyc_hours_by_layer.items():
            lcfg = pipeline_layers[lid]
            for h in hrs:
                sample_q_by_h.setdefault(h, [])
                for q in required_queries_for_layer_hour(model, lid, lcfg, h):
                    if "__extra_hour" in q:
                        continue
                    if model == "hrrr" and lcfg.get("hrrr_stream"):
                        q["stream"] = str(lcfg["hrrr_stream"])
                    elif model == "rrfs" and lcfg.get("rrfs_stream"):
                        q["stream"] = str(lcfg["rrfs_stream"])
                    if q not in sample_q_by_h[h]:
                        sample_q_by_h[h].append(q)

        if progressive:
            ok_f0, _ = source_mgr.check_availability(idx_pattern.format(date=d_str, cycle=cyc, hour=all_hours[0]))
            if ok_f0:
                return d_str, cyc
        else:
            ok, reason = verify_cycle_complete(source_mgr, idx_pattern, d_str, cyc, all_hours, sample_q_by_h)
            if ok:
                return d_str, cyc
            logger.info("%s %s_%sz incomplete/skipped: %s", model, d_str, cyc, reason)

    raise SourceUnavailableError(f"No complete cycle found for {model} in last {lookback_days} days")


def read_old_latest_cycle(
    output_root: Path,
    model: str,
    layer_id: str,
    region: str,
    s3_backend: Optional[S3StorageBackend] = None,
) -> str:
    ptr = output_root / model / layer_id / region / "single" / "latest.json"
    if ptr.exists():
        try:
            return str(json.loads(ptr.read_text(encoding="utf-8")).get("run_id", "none"))
        except Exception:
            pass
    if s3_backend is not None:
        s3_ptr = s3_backend.get_json(f"{model}/{layer_id}/{region}/single/latest.json")
        if s3_ptr and s3_ptr.get("run_id"):
            return str(s3_ptr["run_id"])
    sroot = output_root / model / layer_id / region / "single"
    if sroot.exists():
        dirs = sorted(d.name for d in sroot.iterdir() if d.is_dir())
        if dirs:
            return dirs[-1]
    return "none"


def is_cycle_already_passed(
    output_root: Path,
    model: str,
    layer_id: str,
    region: str,
    run_id: str,
    expected_frames: int,
    s3_backend: Optional[S3StorageBackend] = None,
) -> bool:
    """Return True if run_id already has all frames + passed manifest QC on disk or S3."""
    sdir = output_root / model / layer_id / region / "single" / run_id
    mpath = sdir / "manifest.json"
    if not mpath.exists():
        if s3_backend is not None:
            s3_mdata = s3_backend.get_json(f"{model}/{layer_id}/{region}/single/{run_id}/manifest.json")
            if s3_mdata:
                summ = s3_mdata.get("summary", s3_mdata)
                if (
                    int(summ.get("frames_succeeded", 0)) == expected_frames
                    and int(summ.get("frames_failed", 0)) == 0
                    and summ.get("qc_passed") is True
                ):
                    idx = s3_backend.get_json(f"{model}/runs_index.json") or {}
                    in_idx = any(
                        r.get("cycle") == run_id and r.get("status") == "complete"
                        for r in (idx.get("runs") or [])
                    )
                    lptr = s3_backend.get_json(f"{model}/{layer_id}/{region}/single/latest.json") or {}
                    in_latest = str(lptr.get("run_id") or "") == run_id
                    if in_idx or in_latest:
                        return True
        return False
    try:
        mdata = json.loads(mpath.read_text(encoding="utf-8"))
        summ = mdata.get("summary", mdata)
        if summ.get("status") != "complete" and summ.get("frames_succeeded", 0) != expected_frames:
            return False
        if int(summ.get("frames_succeeded", 0)) != expected_frames or int(summ.get("frames_failed", 0)) > 0:
            return False
        if summ.get("qc_passed") is not True:
            return False
        pngs = list(sdir.glob("f*.png"))
        if len(pngs) < expected_frames:
            return False
        segs = summ.get("segments", [])
        if segs:
            gdir = output_root / model / layer_id / region / "gif" / run_id
            for s in segs:
                if s.get("qc_passed") is not True:
                    return False
                gif_name = s.get("selected_file") or s.get("file") or f"{layer_id}_{s['segment']}.gif"
                if not (gdir / gif_name).exists():
                    return False
        return True
    except Exception:
        return False


def validate_single_frame(png_path: Path) -> bool:
    """Defined QC for single-frame layers without GIF: file exists, readable RGB/P, non-trivial size & variance."""
    if not png_path.exists() or png_path.stat().st_size < 50_000:
        return False
    try:
        with Image.open(png_path) as im_raw:
            im = im_raw.convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
    except Exception:
        return False
    return arr.shape[0] >= 600 and arr.shape[1] >= 900 and float(np.std(arr)) > 5.0


def compute_nws_heat_index_f(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    t = np.asarray(temp_f, dtype=np.float64)
    rh = np.clip(np.asarray(rh_pct, dtype=np.float64), 0.0, 100.0)
    hi_simple = 0.5 * (t + 61.0 + ((t - 68.0) * 1.2) + (rh * 0.094))
    avg_hi = 0.5 * (hi_simple + t)
    hi_full = (
        -42.379 + 2.04901523 * t + 10.14333127 * rh - 0.22475541 * t * rh
        - 0.00683783 * (t ** 2) - 0.05481717 * (rh ** 2) + 0.00122874 * (t ** 2) * rh
        + 0.00085282 * t * (rh ** 2) - 0.00000199 * (t ** 2) * (rh ** 2)
    )
    low_rh = (rh < 13.0) & (t >= 80.0) & (t <= 112.0)
    hi_full = np.where(low_rh, hi_full - ((13.0 - rh) / 4.0) * np.sqrt(np.maximum(0.0, (17.0 - np.abs(t - 95.0)) / 17.0)), hi_full)
    high_rh = (rh > 85.0) & (t >= 80.0) & (t <= 87.0)
    hi_full = np.where(high_rh, hi_full + ((rh - 85.0) / 10.0) * ((87.0 - t) / 5.0), hi_full)
    hi_80 = np.where(avg_hi >= 80.0, hi_full, hi_simple)
    return np.where(t >= 80.0, np.maximum(t, hi_80), t)


def make_subtitle(meta: Dict[str, Any], hour: int, cycle: str) -> str:
    init_dt = meta.get("analDate")
    valid_date = meta.get("validityDate")
    valid_time = meta.get("validityTime")
    init_str = f"{init_dt:%Hz %b %d %Y}" if isinstance(init_dt, datetime) else f"{cycle}z"
    if valid_date and valid_time is not None:
        valid_dt = datetime.strptime(f"{int(valid_date)}{int(valid_time):04d}", "%Y%m%d%H%M")
        valid_str = f"{valid_dt:%Hz %b %d %Y}"
    else:
        valid_str = init_str
    return f"Init: {init_str}   valid: {valid_str}   Forecast Hour: [{hour}]"


def _sample_xarray_points(grib_path: Path, is_lambert: bool) -> Tuple[np.ndarray, List[Tuple[int, int]], np.ndarray]:
    """Read raw array from xarray/cfgrib independently and return (vals_2d, sample_indices)."""
    ds = xr.open_dataset(grib_path, engine="cfgrib")
    vname = list(ds.data_vars)[0]
    da = ds[vname]
    arr = np.asarray(da.values, dtype=np.float64)
    H, W = arr.shape
    if is_lambert:
        pts = [(H // 4, W // 4), (H // 2, W // 2), (3 * H // 4, W // 3), (H // 3, 2 * W // 3)]
        res = np.array([float(arr[i, j]) for i, j in pts], dtype=np.float64)
    else:
        lats = np.asarray(da.latitude.values, dtype=np.float64)
        lons = np.asarray(da.longitude.values, dtype=np.float64)
        pts_ll = [(40.0, -100.0), (35.0, -90.0), (45.0, -115.0), (30.0, -82.0)]
        pts = []
        vals = []
        for tlat, tlon in pts_ll:
            i = int(np.argmin(np.abs(lats - tlat)))
            xlon = tlon % 360.0 if float(lons.min()) >= 0 else tlon
            j = int(np.argmin(np.abs(lons - xlon)))
            pts.append((i, j))
            vals.append(float(arr[i, j]))
        res = np.array(vals, dtype=np.float64)
    ds.close()
    return arr, pts, res


def run_independent_value_qc(
    model: str,
    layer_id: str,
    lcfg: Dict[str, Any],
    hrs: List[int],
    downloaded: Dict[int, Dict[Tuple[str, str, Optional[str]], Path]],
    lat_b,
    lon_b,
    tol: float = 1e-3,
    all_frames: bool = False,
) -> Dict[str, Any]:
    """Verify rendered input values against independent xarray/cfgrib calculations across sample frames."""
    kind = lcfg["kind"]
    is_lambert = (model in ("hrrr", "rrfs")) or model.startswith("hafs")
    nz_hrs = [h for h in hrs if h > 0] or hrs
    if all_frames:
        check_hrs = list(hrs)
    elif len(nz_hrs) >= 2:
        check_hrs = [nz_hrs[min(1, len(nz_hrs) - 1)], nz_hrs[-1]]
    else:
        check_hrs = [nz_hrs[0]]

    max_diff = 0.0
    total_pts = 0
    per_frame_diffs: Dict[int, float] = {}

    def _gr_at(grib_p: Path, xr_lats_lons_pts: List[Tuple[int, int]], xr_arr_shape: Tuple[int, int]) -> np.ndarray:
        vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(grib_p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
        if is_lambert:
            return np.array([float(vals_gr[i, j]) for i, j in xr_lats_lons_pts], dtype=np.float64)
        # Match lat/lon coordinates from global xarray points
        return vals_gr, lats_gr, lons_gr

    for h in check_hrs:
        if kind == "temp_f":
            p = downloaded[h][(lcfg["var"], lcfg["level"], None)]
            xr_arr, pts, xr_raw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            gr_raw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            xr_f = UnitConverter.kelvin_to_fahrenheit(xr_raw)
            gr_f = UnitConverter.kelvin_to_fahrenheit(gr_raw)
            d = float(np.max(np.abs(xr_f - gr_f)))
        elif kind == "percent":
            p = downloaded[h][(lcfg["var"], _layer_level(lcfg, model), None)]
            xr_arr, pts, xr_raw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            gr_raw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            d = float(np.max(np.abs(np.clip(xr_raw, 0, 100) - np.clip(gr_raw, 0, 100))))
        elif kind == "rh_mean":
            xr_parts, gr_parts = [], []
            for lv in lcfg["levels"]:
                p = downloaded[h][("RH", lv, None)]
                _, pts, xraw = _sample_xarray_points(p, is_lambert)
                vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
                graw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
                xr_parts.append(xraw)
                gr_parts.append(graw)
            d = float(np.max(np.abs(np.clip(np.mean(xr_parts, axis=0), 0, 100) - np.clip(np.mean(gr_parts, axis=0), 0, 100))))
        elif kind in ("wind_mslp", "upper_wind"):
            lv = lcfg["level"]
            pu = downloaded[h][("UGRD", lv, None)]
            pv = downloaded[h][("VGRD", lv, None)]
            _, pts, xu = _sample_xarray_points(pu, is_lambert)
            _, _, xv = _sample_xarray_points(pv, is_lambert)
            vu, lu, lo, _ = GribReader.read_message(pu, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            vv, _, _, _ = GribReader.read_message(pv, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            gu = np.array([float(vu[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vu, lu, lo)
            gv = np.array([float(vv[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vv, lu, lo)
            d = float(np.max(np.abs(np.hypot(xu, xv) * 1.94384 - np.hypot(gu, gv) * 1.94384)))
        elif kind == "pwat_mslp":
            pw_var = lcfg.get("var", "PWAT")
            pw_lvl = lcfg.get("level", "entire atmosphere (considered as a single layer)")
            p = downloaded[h][(pw_var, pw_lvl, None)]
            _, pts, xraw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            graw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            scale = float(lcfg.get("unit_scale", 1.0 / 25.4))
            d = float(np.max(np.abs(xraw * scale - graw * scale)))
        elif kind == "refc_mslp":
            p = downloaded[h][(lcfg.get("var", "REFC"), lcfg.get("level", "entire atmosphere (considered as a single layer)"), None)]
            _, pts, xraw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            graw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            d = float(np.max(np.abs(xraw - graw)))
        elif kind in ("vort_850mb", "vort_abs"):
            p = downloaded[h][(lcfg.get("var", "ABSV"), lcfg.get("level", "850 mb"), None)]
            _, pts, xraw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            graw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            d = float(np.max(np.abs(xraw * 1e5 - graw * 1e5)))
        elif kind == "qpf_total":
            p = downloaded[h][("APCP", "surface", apcp_total_ftime(h))]
            _, pts, xraw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            graw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            d = float(np.max(np.abs(np.clip(xraw / 25.4, 0, None) - np.clip(graw / 25.4, 0, None))))
        elif kind == "qpf_step_1h":
            p = downloaded[h][("APCP", "surface", f"{h - 1}-{h} hour acc fcst")]
            _, pts, xraw = _sample_xarray_points(p, is_lambert)
            vals_gr, lats_gr, lons_gr, _ = GribReader.read_message(p, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            graw = np.array([float(vals_gr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vals_gr, lats_gr, lons_gr)
            d = float(np.max(np.abs(np.clip(xraw / 25.4, 0, None) - np.clip(graw / 25.4, 0, None))))
        elif kind == "qpf_window":
            win = int(lcfg["window_hours"])
            pc = downloaded[h][("APCP", "surface", apcp_total_ftime(h))]
            _, pts, xcur = _sample_xarray_points(pc, is_lambert)
            vc, lc, loc, _ = GribReader.read_message(pc, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            gcur = np.array([float(vc[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vc, lc, loc)
            if h <= win:
                xwin = np.clip(xcur / 25.4, 0, None)
                gwin = np.clip(gcur / 25.4, 0, None)
            else:
                pp = downloaded[h - win][("APCP", "surface", apcp_total_ftime(h - win))]
                _, _, xprev = _sample_xarray_points(pp, is_lambert)
                vp, _, _, _ = GribReader.read_message(pp, 1, lat_bounds=lat_b, lon_bounds=lon_b)
                gprev = np.array([float(vp[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vp, lc, loc)
                xwin = np.clip((xcur - xprev) / 25.4, 0, None)
                gwin = np.clip((gcur - gprev) / 25.4, 0, None)
            d = float(np.max(np.abs(xwin - gwin)))
        elif kind == "heat_index":
            pt = downloaded[h][("TMP", "2 m above ground", None)]
            pr = downloaded[h][("RH", "2 m above ground", None)]
            _, pts, xtk = _sample_xarray_points(pt, is_lambert)
            _, _, xrh = _sample_xarray_points(pr, is_lambert)
            vt, lt, lot, _ = GribReader.read_message(pt, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            vr, _, _, _ = GribReader.read_message(pr, 1, lat_bounds=lat_b, lon_bounds=lon_b)
            gtk = np.array([float(vt[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vt, lt, lot)
            grh = np.array([float(vr[i, j]) for i, j in pts], dtype=np.float64) if is_lambert else _sample_gr_subset(vr, lt, lot)
            xhi = compute_nws_heat_index_f(UnitConverter.kelvin_to_fahrenheit(xtk), xrh)
            ghi = compute_nws_heat_index_f(UnitConverter.kelvin_to_fahrenheit(gtk), grh)
            d = float(np.max(np.abs(xhi - ghi)))
        else:
            d = 0.0
        max_diff = max(max_diff, d)
        total_pts += 4
        per_frame_diffs[int(h)] = round(d, 6)

    return {
        "status": "PASS" if max_diff <= tol else "FAIL",
        "frames_checked": len(check_hrs),
        "points_compared": total_pts,
        "max_diff": round(max_diff, 6),
        "tolerance": tol,
        "per_frame_diffs": per_frame_diffs,
    }


def _sample_gr_subset(vals_gr: np.ndarray, lats_gr: np.ndarray, lons_gr: np.ndarray) -> np.ndarray:
    lat_1d = lats_gr[:, 0] if lats_gr.ndim == 2 else lats_gr
    lon_1d = lons_gr[0, :] if lons_gr.ndim == 2 else lons_gr
    pts_ll = [(40.0, -100.0), (35.0, -90.0), (45.0, -115.0), (30.0, -82.0)]
    out = []
    for tlat, tlon in pts_ll:
        i = int(np.argmin(np.abs(lat_1d - tlat)))
        xlon = tlon % 360.0 if float(lon_1d.min()) >= 0 else tlon
        j = int(np.argmin(np.abs(lon_1d - xlon)))
        out.append(float(vals_gr[i, j]))
    return np.array(out, dtype=np.float64)


def check_xarray_diff(grib_path: Path, lat_b=None, lon_b=None) -> float:
    vals_gr, lats_gr, lons_gr, meta = GribReader.read_message(grib_path, 1, lat_bounds=lat_b, lon_bounds=lon_b)
    ds = xr.open_dataset(grib_path, engine="cfgrib")
    vname = list(ds.data_vars)[0]
    da = ds[vname]
    if meta.get("grid_proj", {}).get("gridType") == "lambert":
        arr = da.values
        H, W = vals_gr.shape
        pts = [(H // 4, W // 4), (H // 2, W // 2), (3 * H // 4, W // 3), (H // 3, 2 * W // 3)]
        diff = max(abs(float(vals_gr[i, j]) - float(arr[i, j])) for i, j in pts)
    else:
        lat_1d = lats_gr[:, 0] if lats_gr.ndim == 2 else lats_gr
        lon_1d = lons_gr[0, :] if lons_gr.ndim == 2 else lons_gr
        pts = [(40.0, -100.0), (35.0, -90.0), (45.0, -115.0), (30.0, -82.0)]
        diff = 0.0
        for tlat, tlon in pts:
            i = int(np.argmin(np.abs(lat_1d - tlat)))
            j = int(np.argmin(np.abs(lon_1d - tlon)))
            xr_lon = tlon % 360.0 if float(da.longitude.min()) >= 0 else tlon
            v_xr = float(da.sel(latitude=lat_1d[i], longitude=xr_lon, method="nearest").values)
            diff = max(diff, abs(float(vals_gr[i, j]) - v_xr))
    ds.close()
    return float(diff)


def update_pointers_if_valid(
    output_root: Path,
    model: str,
    layer_id: str,
    region: str,
    run_id: str,
    frame_names: List[str],
    gif_names: List[str],
    manifest: Dict[str, Any],
    qc_passed: bool,
    s3_backend: Optional[S3StorageBackend] = None,
    video_names: Optional[List[str]] = None,
) -> bool:
    """Save manifest.json, update runs.json, and atomically advance latest.json only if qc_passed and run_id >= old."""
    single_type_dir = output_root / model / layer_id / region / "single"
    sdir = single_type_dir / run_id
    sdir.mkdir(parents=True, exist_ok=True)
    mpath = sdir / "manifest.json"
    tmp_m = sdir / ".manifest.json.tmp"
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, mpath)

    old_cycle = read_old_latest_cycle(output_root, model, layer_id, region, s3_backend=s3_backend)
    should_advance = qc_passed and (old_cycle == "none" or run_id >= old_cycle)

    # Snapshot existing local latest.json pointers so S3 upload/verify failure never leaves them mutated.
    pointer_backups: Dict[Path, Optional[bytes]] = {}
    if s3_backend is not None and qc_passed and should_advance:
        for pdir_name in ("single", "gif", "video"):
            pfile = output_root / model / layer_id / region / pdir_name / "latest.json"
            pointer_backups[pfile] = pfile.read_bytes() if pfile.exists() else None

    if should_advance:
        LocalStorageBackend.write_latest_pointer(
            pointer_path=single_type_dir / "latest.json",
            model=model,
            layer=layer_id,
            region=region,
            output_type="single",
            run_id=run_id,
            available_frames=frame_names,
            status="complete",
        )
        if gif_names:
            gif_type_dir = output_root / model / layer_id / region / "gif"
            LocalStorageBackend.write_latest_pointer(
                pointer_path=gif_type_dir / "latest.json",
                model=model,
                layer=layer_id,
                region=region,
                output_type="gif",
                run_id=run_id,
                available_frames=gif_names,
                status="complete",
            )
        if video_names:
            vid_type_dir = output_root / model / layer_id / region / "video"
            LocalStorageBackend.write_latest_pointer(
                pointer_path=vid_type_dir / "latest.json",
                model=model,
                layer=layer_id,
                region=region,
                output_type="video",
                run_id=run_id,
                available_frames=video_names,
                status="complete",
            )

    LocalStorageBackend.write_runs_index(
        type_dir=single_type_dir,
        model=model,
        layer=layer_id,
        region=region,
        output_type="single",
        expected_frames=len(frame_names),
    )
    if gif_names:
        LocalStorageBackend.write_runs_index(
            type_dir=output_root / model / layer_id / region / "gif",
            model=model,
            layer=layer_id,
            region=region,
            output_type="gif",
            expected_frames=len(gif_names),
        )
    if video_names:
        LocalStorageBackend.write_runs_index(
            type_dir=output_root / model / layer_id / region / "video",
            model=model,
            layer=layer_id,
            region=region,
            output_type="video",
            expected_frames=len(video_names),
        )
    if s3_backend is not None and qc_passed:
        base_rel = f"{model}/{layer_id}/{region}"
        asset_rels = (
            [f"{base_rel}/single/{run_id}/{fn}" for fn in frame_names]
            + [f"{base_rel}/gif/{run_id}/{gn}" for gn in gif_names]
            + [f"{base_rel}/video/{run_id}/{vn}" for vn in (video_names or [])]
        )
        manifest_rel = f"{base_rel}/single/{run_id}/manifest.json"
        ptr_rels = [f"{base_rel}/single/runs.json"]
        if should_advance:
            ptr_rels.append(f"{base_rel}/single/latest.json")
        if gif_names:
            ptr_rels.append(f"{base_rel}/gif/runs.json")
            if should_advance:
                ptr_rels.append(f"{base_rel}/gif/latest.json")
        if video_names:
            ptr_rels.append(f"{base_rel}/video/runs.json")
            if should_advance:
                ptr_rels.append(f"{base_rel}/video/latest.json")
        try:
            s3_backend.publish_run(
                local_output_root=output_root,
                asset_rel_paths=asset_rels,
                manifest_rel_path=manifest_rel,
                pointer_rel_paths=ptr_rels,
            )
        except Exception:
            for pfile, prev_bytes in pointer_backups.items():
                if prev_bytes is None:
                    pfile.unlink(missing_ok=True)
                else:
                    pfile.write_bytes(prev_bytes)
            raise
    return should_advance


def _worker_init(omp_threads: int = 1, project_root_str: str = "") -> None:
    """Restrict hidden BLAS/OpenMP/GDAL thread pools inside each spawned worker process."""
    t = str(max(1, int(omp_threads)))
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "GDAL_NUM_THREADS",
    ):
        os.environ[var] = t
    os.environ["OMP_DYNAMIC"] = "FALSE"
    if project_root_str:
        os.environ.setdefault("MPLCONFIGDIR", str(Path(project_root_str) / ".mplconfig"))
        os.environ.setdefault("XDG_CACHE_HOME", str(Path(project_root_str) / ".cache"))
        os.environ.setdefault("XDG_DATA_HOME", str(Path(project_root_str) / ".local-share"))
        os.environ.setdefault("CARTOPY_DATA_DIR", str(Path(project_root_str) / ".local-share" / "cartopy"))
    import matplotlib
    matplotlib.use("Agg")


class _InlineExecutor:
    """Single-process synchronous executor shim used only by mocked unit tests."""

    def __init__(self, *a, **kw) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a) -> bool:
        return False

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future
        fut: Future = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except Exception as exc:
            fut.set_exception(exc)
        return fut


def _required_hours_for_frame(model: str, lcfg: Dict[str, Any], h: int) -> List[int]:
    kind = lcfg["kind"]
    if kind == "qpf_total" and h == 0:
        return [0]
    if kind in ("qpf_window", "snowfall_window"):
        win = int(lcfg["window_hours"])
        return [h, h - win] if h > win else [h]
    if kind == "mslp_change_24h" and h >= 24:
        return [h, h - 24]
    if kind == "mxuphl_6h_max" and h >= 1:
        return list(range(max(1, h - 5), h + 1))
    return [h]


def _required_hours_for_value_qc(
    model: str,
    lcfg: Dict[str, Any],
    hrs: List[int],
    all_frames: bool = False,
) -> Tuple[List[int], List[int]]:
    nz_hrs = [h for h in hrs if h > 0] or hrs
    if all_frames:
        check_hrs = list(hrs)
    else:
        check_hrs = [nz_hrs[min(1, len(nz_hrs) - 1)], nz_hrs[-1]] if len(nz_hrs) >= 2 else [nz_hrs[0]]
    req: set[int] = set()
    for ch in check_hrs:
        req.update(_required_hours_for_frame(model, lcfg, ch))
    return check_hrs, sorted(req)


def _render_frame_task(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker task: decode GRIB fields for one frame, render PNG, and return timing + PID."""
    t0 = time.perf_counter()
    model = job["model"]
    lid = job["layer"]
    h = int(job["hour"])
    lcfg = job["lcfg"]
    reg_cfg = job["reg_cfg"]
    lat_b = job["lat_b"]
    lon_b = job["lon_b"]
    hour_paths = job["hour_paths"]  # {req_h: {(var, level, ftime): Path}}
    kind = lcfg["kind"]
    vec_im = None

    if model.startswith("hafs"):
        data = HAFSAdapter.load_storm_field_and_overlays(lcfg, hour_paths[h], open_first_da)
        field = data["field"]
        lons2d = data["lons2d"]
        lats2d = data["lats2d"]
        pal_id = (lcfg.get("model_colortables") or {}).get(model, lcfg["colortable"])
        under_white = bool(lcfg.get("under_white", False))
        cmap, norm = build_colortable_cmap_norm(job["colortables"], pal_id, under_white, vmax=lcfg.get("vmax"))
        vmin = float(job["colortables"][pal_id]["stops"][0][0])
        storm_id = str(job.get("storm_id") or "").upper()
        base_disp = job.get("base_model_display") or job["model_display"]
        raw_title = lcfg.get("title") or f"{{model_display}} {job['layer'].replace('_', ' ').upper()}"
        title = raw_title.format(model_display=base_disp, storm=storm_id)
        dest_png = Path(job["dest_png"])
        run_id = f"{job['date_str']}_{job['cycle_str']}z"
        render_hafs_frame(
            out_png=dest_png,
            field=field,
            lons2d=lons2d,
            lats2d=lats2d,
            contour_field=data["contour_field"],
            cmap=cmap,
            norm=norm,
            ticks=list(lcfg["cbar_ticks"]),
            unit=lcfg["cbar_label"],
            title=title,
            cycle=run_id,
            fhour=h,
            under_white=under_white,
            vmin=vmin,
            region_cfg=reg_cfg,
            model_id=model,
            branding_cfg=job["branding"],
            layer_cfg=lcfg,
            mslp_for_stats=data["mslp_hpa"],
            u_kt=data["u_kt"],
            v_kt=data["v_kt"],
            subtitle_tag=job.get("subtitle_tag"),
        )
        return {
            "model": model,
            "layer": lid,
            "hour": h,
            "dest_png": str(dest_png),
            "grid_bounds": {
                "lat_min": round(float(np.nanmin(lats2d)), 4),
                "lat_max": round(float(np.nanmax(lats2d)), 4),
                "lon_min": round(float(np.nanmin(lons2d)), 4),
                "lon_max": round(float(np.nanmax(lons2d)), 4),
                "shape": list(field.shape),
            },
            "elapsed_s": time.perf_counter() - t0,
            "pid": os.getpid(),
        }

    if kind == "temp_f":
        raw, lats, lons, meta = GribReader.read_message(hour_paths[h][(lcfg["var"], lcfg["level"], None)], 1, lat_b, lon_b)
        vals = UnitConverter.kelvin_to_fahrenheit(raw)
    elif kind == "percent":
        raw, lats, lons, meta = GribReader.read_message(hour_paths[h][(lcfg["var"], _layer_level(lcfg, model), None)], 1, lat_b, lon_b)
        vals = np.clip(raw, 0.0, 100.0)
    elif kind == "rh_mean":
        arrs = []
        lats = lons = meta = None
        for lv in lcfg["levels"]:
            a, la, lo, me = GribReader.read_message(hour_paths[h][("RH", lv, None)], 1, lat_b, lon_b)
            arrs.append(a)
            if lats is None:
                lats, lons, meta = la, lo, me
        vals = np.clip(np.mean(arrs, axis=0), 0.0, 100.0)
    elif kind == "wind_mslp":
        mslp_v = lcfg["mslp_var"][model]
        u, lats, lons, meta = GribReader.read_message(hour_paths[h][(lcfg["u_var"], lcfg["level"], None)], 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(hour_paths[h][(lcfg["v_var"], lcfg["level"], None)], 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(hour_paths[h][(mslp_v, lcfg["mslp_level"], None)], 1, lat_b, lon_b)
        vals = np.sqrt(u ** 2 + v ** 2) * 1.94384
        vec_im = ContourOverlay.render_overlay_rgba(
            reg_cfg, lons=lons, lats=lats, mslp_values=mslp, u_wind=u, v_wind=v,
            draw_hl=bool(lcfg.get("draw_hl", True)), barb_step=int(lcfg["barb_step"][model]),
            smooth_sigma=float(lcfg["smooth_sigma"][model]), grid_proj=meta.get("grid_proj"),
        )
    elif kind == "upper_wind":
        lv = lcfg["level"]
        u, lats, lons, meta = GribReader.read_message(hour_paths[h][("UGRD", lv, None)], 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", lv, None)], 1, lat_b, lon_b)
        vals = np.sqrt(u ** 2 + v ** 2) * 1.94384
        if lcfg.get("style") == "client_streamlines":
            spd_lvls = [10] + list(range(20, 260, 5))
            vec_im = ContourOverlay.render_overlay_rgba(
                reg_cfg, lons=lons, lats=lats,
                u_wind=u, v_wind=v,
                draw_barbs=False,
                draw_streamlines=True,
                streamline_density=(2.0, 2.0),
                streamline_color="royalblue",
                streamline_linewidth=1.0,
                speed_values=vals,
                speed_contour_levels=spd_lvls,
                grid_proj=meta.get("grid_proj"),
            )
        elif lcfg.get("style") == "wind_barbs":
            bstep_cfg = lcfg.get("barb_step", 12)
            bstep = int(bstep_cfg[model]) if isinstance(bstep_cfg, dict) else int(bstep_cfg)
            vec_im = ContourOverlay.render_overlay_rgba(
                reg_cfg, lons=lons, lats=lats,
                u_wind=u, v_wind=v, barb_step=bstep,
                grid_proj=meta.get("grid_proj"),
            )
        else:
            hgt, _, _, _ = GribReader.read_message(hour_paths[h][("HGT", lv, None)], 1, lat_b, lon_b)
            bstep_cfg = lcfg.get("barb_step", 12)
            bstep = int(bstep_cfg[model]) if isinstance(bstep_cfg, dict) else int(bstep_cfg)
            vec_im = ContourOverlay.render_overlay_rgba(
                reg_cfg, lons=lons, lats=lats, height_values=hgt,
                height_interval=float(lcfg.get("height_interval", 12.0)),
                u_wind=u, v_wind=v, barb_step=bstep,
                grid_proj=meta.get("grid_proj"),
            )
    elif kind == "pwat_mslp":
        mslp_v = lcfg["mslp_var"][model]
        pw, lats, lons, meta = GribReader.read_message(hour_paths[h][(lcfg["var"], lcfg["level"], None)], 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(hour_paths[h][(mslp_v, lcfg["mslp_level"], None)], 1, lat_b, lon_b)
        vals = pw / 25.4
        vec_im = ContourOverlay.render_overlay_rgba(
            reg_cfg, lons=lons, lats=lats, mslp_values=mslp,
            smooth_sigma=float(lcfg["smooth_sigma"][model]), grid_proj=meta.get("grid_proj"),
        )
    elif kind == "qpf_total":
        if h == 0:
            ref_p = next(iter(hour_paths[0].values()))
            u0, lats, lons, meta = GribReader.read_message(ref_p, 1, lat_b, lon_b)
            vals = np.zeros_like(u0)
        else:
            ap, lats, lons, meta = GribReader.read_message(hour_paths[h][("APCP", "surface", apcp_total_ftime(h))], 1, lat_b, lon_b)
            vals = np.clip(ap / 25.4, 0.0, None)
    elif kind == "mslp_only":
        mslp_v = lcfg["mslp_var"][model]
        mslp, lats, lons, meta = GribReader.read_message(hour_paths[h][(mslp_v, lcfg["mslp_level"], None)], 1, lat_b, lon_b)
        vals = mslp / 100.0
        vec_im = ContourOverlay.render_overlay_rgba(
            reg_cfg, lons=lons, lats=lats, mslp_values=mslp,
            draw_hl=bool(lcfg.get("draw_hl", True)),
            smooth_sigma=float(lcfg["smooth_sigma"][model]),
            grid_proj=meta.get("grid_proj"),
        )
    elif kind == "qpf_mslp":
        mslp_v = lcfg["mslp_var"][model]
        mslp, lats, lons, meta = GribReader.read_message(hour_paths[h][(mslp_v, lcfg["mslp_level"], None)], 1, lat_b, lon_b)
        if h == 0:
            vals = np.zeros_like(mslp)
        else:
            ap, _, _, _ = GribReader.read_message(hour_paths[h][("APCP", "surface", apcp_total_ftime(h))], 1, lat_b, lon_b)
            vals = np.clip(ap / 25.4, 0.0, None)
        vec_im = ContourOverlay.render_overlay_rgba(
            reg_cfg, lons=lons, lats=lats, mslp_values=mslp,
            draw_hl=bool(lcfg.get("draw_hl", True)),
            smooth_sigma=float(lcfg["smooth_sigma"][model]),
            grid_proj=meta.get("grid_proj"),
        )
    elif kind == "qpf_step_1h":
        ap, lats, lons, meta = GribReader.read_message(hour_paths[h][("APCP", "surface", f"{h - 1}-{h} hour acc fcst")], 1, lat_b, lon_b)
        vals = np.clip(ap / 25.4, 0.0, None)
    elif kind == "qpf_window":
        win = int(lcfg["window_hours"])
        cur, lats, lons, meta = GribReader.read_message(hour_paths[h][("APCP", "surface", apcp_total_ftime(h))], 1, lat_b, lon_b)
        if h <= win:
            vals = np.clip(cur / 25.4, 0.0, None)
        else:
            prev, _, _, _ = GribReader.read_message(hour_paths[h - win][("APCP", "surface", apcp_total_ftime(h - win))], 1, lat_b, lon_b)
            vals = np.clip((cur - prev) / 25.4, 0.0, None)
    elif kind == "snowfall_total":
        if h == 0:
            ref_p = next(iter(hour_paths[0].values()))
            u0, lats, lons, meta = GribReader.read_message(ref_p, 1, lat_b, lon_b)
            vals = np.zeros_like(u0)
        elif str(lcfg.get("method", "ten_to_one")) == "asnow":
            asnow, lats, lons, meta = GribReader.read_message(hour_paths[h][("ASNOW", "surface", apcp_total_ftime(h))], 1, lat_b, lon_b)
            vals = np.clip(asnow * 39.3701, 0.0, None)
        else:
            ap, lats, lons, meta = GribReader.read_message(hour_paths[h][("APCP", "surface", apcp_total_ftime(h))], 1, lat_b, lon_b)
            csnow, _, _, _ = GribReader.read_message(hour_paths[h][("CSNOW", "surface", None)], 1, lat_b, lon_b)
            vals = np.where(csnow > 0.5, np.clip(ap / 25.4, 0.0, None) * 10.0, 0.0)
    elif kind == "snowfall_window":
        win = int(lcfg["window_hours"])
        cur, lats, lons, meta = GribReader.read_message(hour_paths[h][("APCP", "surface", apcp_total_ftime(h))], 1, lat_b, lon_b)
        csnow, _, _, _ = GribReader.read_message(hour_paths[h][("CSNOW", "surface", None)], 1, lat_b, lon_b)
        if h <= win:
            liq_in = np.clip(cur / 25.4, 0.0, None)
        else:
            prev, _, _, _ = GribReader.read_message(hour_paths[h - win][("APCP", "surface", apcp_total_ftime(h - win))], 1, lat_b, lon_b)
            liq_in = np.clip((cur - prev) / 25.4, 0.0, None)
        vals = np.where(csnow > 0.5, liq_in * 10.0, 0.0)
    elif kind == "heat_index":
        from ..processing.derived import apparent_temp_f, heat_index_f
        tk, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", "2 m above ground", None)], 1, lat_b, lon_b)
        rh, _, _, _ = GribReader.read_message(hour_paths[h][("RH", "2 m above ground", None)], 1, lat_b, lon_b)
        bt = str(lcfg.get("below_threshold", "apparent"))
        tf = UnitConverter.kelvin_to_fahrenheit(tk)
        if bt == "apparent":
            u, _, _, _ = GribReader.read_message(hour_paths[h][("UGRD", "10 m above ground", None)], 1, lat_b, lon_b)
            v, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", "10 m above ground", None)], 1, lat_b, lon_b)
            vals = apparent_temp_f(tf, rh, np.hypot(u, v) * 2.23693629)
        else:
            vals = heat_index_f(tf, rh, below_threshold=bt)
    elif kind == "wind_chill":
        from ..processing.derived import wind_chill_f
        tk, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", "2 m above ground", None)], 1, lat_b, lon_b)
        u, _, _, _ = GribReader.read_message(hour_paths[h][("UGRD", "10 m above ground", None)], 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", "10 m above ground", None)], 1, lat_b, lon_b)
        bt = str(lcfg.get("below_threshold", "transparent"))
        vals = wind_chill_f(UnitConverter.kelvin_to_fahrenheit(tk), np.hypot(u, v) * 2.23693629, below_threshold=bt)
    elif kind == "scalar":
        lv = (lcfg.get("level_by_model") or {}).get(model, lcfg["level"])
        raw, lats, lons, meta = GribReader.read_message(hour_paths[h][(lcfg["var"], lv, None)], 1, lat_b, lon_b)
        vals = raw * float(lcfg.get("scale", 1.0)) + float(lcfg.get("offset", 0.0))
    elif kind == "thickness_1000_500":
        from ..processing.derived import thickness_1000_500_dam
        h500, lats, lons, meta = GribReader.read_message(hour_paths[h][("HGT", "500 mb", None)], 1, lat_b, lon_b)
        h1000, _, _, _ = GribReader.read_message(hour_paths[h][("HGT", "1000 mb", None)], 1, lat_b, lon_b)
        vals = thickness_1000_500_dam(h500, h1000)
    elif kind == "tropopause_theta":
        from ..processing.derived import tropopause_theta_k
        tt, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", "tropopause", None)], 1, lat_b, lon_b)
        pt, _, _, _ = GribReader.read_message(hour_paths[h][("PRES", "tropopause", None)], 1, lat_b, lon_b)
        vals = tropopause_theta_k(tt, pt)
    elif kind == "vort_rel":
        from ..processing.derived import relative_vorticity_1e5
        absv, lats, lons, meta = GribReader.read_message(hour_paths[h][("ABSV", lcfg["level"], None)], 1, lat_b, lon_b)
        psfc, _, _, _ = GribReader.read_message(hour_paths[h][("PRES", "surface", None)], 1, lat_b, lon_b)
        vals = np.where(psfc < float(lcfg["level_pa"]), np.nan, relative_vorticity_1e5(absv, lats))
    elif kind == "temp_adv":
        from ..processing.derived import temperature_advection_c_per_hr
        lv = lcfg["level"]
        u, lats, lons, meta = GribReader.read_message(hour_paths[h][("UGRD", lv, None)], 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", lv, None)], 1, lat_b, lon_b)
        tk, _, _, _ = GribReader.read_message(hour_paths[h][("TMP", lv, None)], 1, lat_b, lon_b)
        psfc, _, _, _ = GribReader.read_message(hour_paths[h][("PRES", "surface", None)], 1, lat_b, lon_b)
        vals = np.where(psfc < float(lcfg["level_pa"]), np.nan, temperature_advection_c_per_hr(u, v, tk, lats, lons, smooth_passes=1))
    elif kind == "mslp_change_24h":
        from ..processing.derived import mslp_change_24h_hpa
        p_cur, lats, lons, meta = GribReader.read_message(hour_paths[h][("PRMSL", "mean sea level", None)], 1, lat_b, lon_b)
        p_prev, _, _, _ = GribReader.read_message(hour_paths[h - 24][("PRMSL", "mean sea level", None)], 1, lat_b, lon_b)
        vals = mslp_change_24h_hpa(p_cur, p_prev, forecast_hour=h)
    elif kind == "categorical_ptype":
        lv = lcfg.get("level", "surface")
        crain, lats, lons, meta = GribReader.read_message(hour_paths[h][("CRAIN", lv, None)], 1, lat_b, lon_b)
        csnow, _, _, _ = GribReader.read_message(hour_paths[h][("CSNOW", lv, None)], 1, lat_b, lon_b)
        cfrzr, _, _, _ = GribReader.read_message(hour_paths[h][("CFRZR", lv, None)], 1, lat_b, lon_b)
        cicep, _, _, _ = GribReader.read_message(hour_paths[h][("CICEP", lv, None)], 1, lat_b, lon_b)
        prate, _, _, _ = GribReader.read_message(hour_paths[h][("PRATE", lv, None)], 1, lat_b, lon_b)
        has_ptype = (crain > 0.5) | (csnow > 0.5) | (cfrzr > 0.5) | (cicep > 0.5)
        vals = np.where(has_ptype, np.clip(prate * 141.73228, 0.0, None), 0.0)
    elif kind == "temp_wind_mslp":
        lv = lcfg["level"]
        mslp_v = lcfg["mslp_var"][model]
        tk, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", lv, None)], 1, lat_b, lon_b)
        u, _, _, _ = GribReader.read_message(hour_paths[h][("UGRD", lv, None)], 1, lat_b, lon_b)
        v, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", lv, None)], 1, lat_b, lon_b)
        mslp, _, _, _ = GribReader.read_message(hour_paths[h][(mslp_v, lcfg["mslp_level"], None)], 1, lat_b, lon_b)
        vals = UnitConverter.kelvin_to_celsius(tk)
        bstep_cfg = lcfg.get("barb_step", 12)
        bstep = int(bstep_cfg[model]) if isinstance(bstep_cfg, dict) else int(bstep_cfg)
        vec_im = ContourOverlay.render_overlay_rgba(
            reg_cfg, lons=lons, lats=lats, mslp_values=mslp,
            u_wind=u, v_wind=v, draw_hl=bool(lcfg.get("draw_hl", True)),
            barb_step=bstep, smooth_sigma=float(lcfg["smooth_sigma"][model]),
            grid_proj=meta.get("grid_proj"),
        )
    elif kind == "bulk_shear_0_6km":
        from ..processing.derived import bulk_shear_kt
        u5, lats, lons, meta = GribReader.read_message(hour_paths[h][("UGRD", "500 mb", None)], 1, lat_b, lon_b)
        v5, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", "500 mb", None)], 1, lat_b, lon_b)
        u10, _, _, _ = GribReader.read_message(hour_paths[h][("UGRD", "10 m above ground", None)], 1, lat_b, lon_b)
        v10, _, _, _ = GribReader.read_message(hour_paths[h][("VGRD", "10 m above ground", None)], 1, lat_b, lon_b)
        vals = bulk_shear_kt(u5, v5, u10, v10)
    elif kind == "cin_sfc":
        vals, lats, lons, meta = GribReader.read_message(hour_paths[h][("CIN", "surface", None)], 1, lat_b, lon_b)
    elif kind == "lapse_rate_700_500":
        from ..processing.derived import lapse_rate_700_500_c_per_km
        t7, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", "700 mb", None)], 1, lat_b, lon_b)
        t5, _, _, _ = GribReader.read_message(hour_paths[h][("TMP", "500 mb", None)], 1, lat_b, lon_b)
        h7, _, _, _ = GribReader.read_message(hour_paths[h][("HGT", "700 mb", None)], 1, lat_b, lon_b)
        h5, _, _, _ = GribReader.read_message(hour_paths[h][("HGT", "500 mb", None)], 1, lat_b, lon_b)
        psfc, _, _, _ = GribReader.read_message(hour_paths[h][("PRES", "surface", None)], 1, lat_b, lon_b)
        vals = np.where(psfc < 70000.0, np.nan, lapse_rate_700_500_c_per_km(t7, t5, h5, h7))
    elif kind == "lcl_height":
        from ..processing.derived import lcl_height_m
        t2, lats, lons, meta = GribReader.read_message(hour_paths[h][("TMP", "2 m above ground", None)], 1, lat_b, lon_b)
        d2, _, _, _ = GribReader.read_message(hour_paths[h][("DPT", "2 m above ground", None)], 1, lat_b, lon_b)
        vals = lcl_height_m(t2 - 273.15, d2 - 273.15)
    elif kind == "mxuphl_6h_max":
        lv = lcfg.get("level", "3000-0 m above ground")
        vals, lats, lons, meta = GribReader.read_message(hour_paths[h][("MXUPHL", lv, None)], 1, lat_b, lon_b)
        for hr in range(max(1, h - 5), h):
            v_prev, _, _, _ = GribReader.read_message(hour_paths[hr][("MXUPHL", lv, None)], 1, lat_b, lon_b)
            vals = np.fmax(vals, v_prev)
    elif kind == "stp_fixed":
        cape, lats, lons, meta = GribReader.read_message(hour_paths[h][("CAPE", "surface", None)], 1, lat_b, lon_b)
        cin, _, _, _ = GribReader.read_message(hour_paths[h][("CIN", "surface", None)], 1, lat_b, lon_b)
        srh, _, _, _ = GribReader.read_message(hour_paths[h][("HLCY", "1000-0 m above ground", None)], 1, lat_b, lon_b)
        ushear, _, _, _ = GribReader.read_message(hour_paths[h][("VUCSH", "0-6000 m above ground", None)], 1, lat_b, lon_b)
        vshear, _, _, _ = GribReader.read_message(hour_paths[h][("VVCSH", "0-6000 m above ground", None)], 1, lat_b, lon_b)
        hgt_lcl, _, _, _ = GribReader.read_message(hour_paths[h][("HGT", "level of adiabatic condensation from sfc", None)], 1, lat_b, lon_b)
        hgt_sfc, _, _, _ = GribReader.read_message(hour_paths[h][("HGT", "surface", None)], 1, lat_b, lon_b)
        lcl_agl = np.maximum(0.0, hgt_lcl - hgt_sfc)
        lcl_term = np.where(lcl_agl < 1000.0, 1.0, np.where(lcl_agl > 2000.0, 0.0, (2000.0 - lcl_agl) / 1000.0))
        shear = np.hypot(ushear, vshear)
        shear_term = np.where(shear < 12.5, 0.0, np.where(shear > 30.0, 1.5, shear / 20.0))
        cin_term = np.where(cin > -50.0, 1.0, np.where(cin < -200.0, 0.0, (200.0 + cin) / 150.0))
        vals = np.maximum(0.0, (cape / 1500.0) * lcl_term * (np.maximum(0.0, srh) / 150.0) * shear_term * cin_term)
    elif kind == "scp_sfc":
        cape, lats, lons, meta = GribReader.read_message(hour_paths[h][("CAPE", "surface", None)], 1, lat_b, lon_b)
        srh, _, _, _ = GribReader.read_message(hour_paths[h][("HLCY", "3000-0 m above ground", None)], 1, lat_b, lon_b)
        ushear, _, _, _ = GribReader.read_message(hour_paths[h][("VUCSH", "0-6000 m above ground", None)], 1, lat_b, lon_b)
        vshear, _, _, _ = GribReader.read_message(hour_paths[h][("VVCSH", "0-6000 m above ground", None)], 1, lat_b, lon_b)
        shear = np.hypot(ushear, vshear)
        shear_term = np.where(shear < 10.0, 0.0, np.where(shear >= 20.0, 1.0, shear / 20.0))
        vals = np.maximum(0.0, (cape / 1000.0) * (np.maximum(0.0, srh) / 50.0) * shear_term)
    else:
        raise ValueError(f"Unsupported layer kind: {kind}")

    eff_reg_cfg = reg_cfg
    lon_min = float(np.nanmin(lons))
    lon_max = float(np.nanmax(lons))
    lat_min = float(np.nanmin(lats))
    lat_max = float(np.nanmax(lats))
    if reg_cfg.get("dynamic_bounds_from_grid"):
        import copy
        eff_reg_cfg = copy.deepcopy(reg_cfg)
        eff_reg_cfg["bounds"] = {
            "lon_min": round(lon_min, 4),
            "lon_max": round(lon_max, 4),
            "lat_min": round(lat_min, 4),
            "lat_max": round(lat_max, 4),
        }
        if lon_max > 180.0 or (lon_min <= 180.0 <= lon_max):
            eff_reg_cfg.setdefault("projection", {})["central_longitude"] = 180.0

    pal_id = (lcfg.get("model_colortables") or {}).get(model, lcfg["colortable"])
    dest_png = Path(job["dest_png"])
    FastTemperatureRenderer.render_frame(
        vals_f=vals, lats=lats, lons=lons,
        subtitle=make_subtitle(meta, h, job["cycle_str"]), dest_path=dest_png,
        region_cfg=eff_reg_cfg, colortables_cfg=job["colortables"], branding_cfg=job["branding"],
        model_id=model, model_display=job["model_display"], colortable_key=pal_id,
        title_text=(lcfg.get("title") or f"{{model_display}} {job['layer'].replace('_', ' ').upper()}").format(model_display=job["model_display"]),
        cbar_ticks=_resolve_cbar_ticks(lcfg, job["colortables"], model=model), cbar_label=lcfg.get("cbar_label", ""),
        under_white=bool(lcfg.get("under_white", False)), vector_overlay_im=vec_im,
        show_station_numbers=bool(lcfg.get("show_station_numbers", False)),
        allow_uniform=(
            (bool(lcfg.get("sparse", False)) and bool(np.any(np.isfinite(vals) & (vals > 0))))
            or (bool(lcfg.get("allow_uniform_f000", False)) and h == 0)
        ),
        grid_proj=meta.get("grid_proj"),
        nan_is_transparent=(str(lcfg.get("below_threshold", "")) == "transparent"),
        sparse=bool(lcfg.get("sparse", False)),
    )
    import resource
    return {
        "model": model,
        "layer": lid,
        "hour": h,
        "dest_png": str(dest_png),
        "grid_bounds": {"lat_min": round(lat_min, 4), "lat_max": round(lat_max, 4), "lon_min": round(lon_min, 4), "lon_max": round(lon_max, 4), "shape": list(vals.shape)},
        "elapsed_s": time.perf_counter() - t0,
        "pid": os.getpid(),
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0,
    }


def _value_qc_task(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker task: run independent xarray/cfgrib Value QC for one layer."""
    import resource
    t0 = time.perf_counter()
    extra_kw = {"all_frames": True} if job.get("all_frames") else {}
    val_qc = run_independent_value_qc(
        job["model"], job["layer"], job["lcfg"], job["hrs"], job["downloaded"], job["lat_b"], job["lon_b"],
        **extra_kw,
    )
    return {
        "model": job["model"],
        "layer": job["layer"],
        "value_qc": val_qc,
        "elapsed_s": time.perf_counter() - t0,
        "pid": os.getpid(),
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0,
    }


def _gif_segment_task(job: Dict[str, Any]) -> Dict[str, Any]:
    """Worker task: compile one GIF segment (with optional gif_target_width or >max_gif_mb 1200w fallback) and validate selected_file."""
    t0 = time.perf_counter()
    lid = job["layer"]
    seg_label = job["segment"]
    seg_frames = [Path(p) for p in job["seg_frames"]]
    gdir = Path(job["gdir"])
    ck = job["colortable_key"]
    colortables = job["colortables"]
    gif_qc_cfg = job.get("gif_qc", {})
    max_gif_mb = float(gif_qc_cfg.get("max_gif_mb", 8.0))
    mean_thresh_1400 = float(gif_qc_cfg.get("pass_mean_threshold", 4.0))
    mean_thresh_1200 = float(gif_qc_cfg.get("pass_mean_threshold_1200w", 4.0))
    cb_thresh = float(gif_qc_cfg.get("pass_cb_threshold", 6.0))

    raw_tw = job.get("gif_target_width")
    if isinstance(raw_tw, dict):
        raw_tw = raw_tw.get(job["model"])
    initial_width = int(raw_tw) if raw_tw is not None else 1400

    primary_name = f"{lid}_{seg_label}.gif" if initial_width == 1400 else f"{lid}_{seg_label}_{initial_width}w.gif"
    gp_primary = gdir / primary_name
    GifGenerator.create_gif(
        seg_frames, gp_primary, colortables_cfg=colortables, colortable_key=ck, target_width=initial_width, return_resized=False
    )
    bytes_primary = gp_primary.stat().st_size
    mb_primary = bytes_primary / (1024.0 * 1024.0)

    selected_path = gp_primary
    selected_width = initial_width
    mean_thresh = mean_thresh_1200 if initial_width <= 1200 else mean_thresh_1400
    if initial_width > 1200 and mb_primary > max_gif_mb:
        gname_1200 = f"{lid}_{seg_label}_1200w.gif"
        gp_1200 = gdir / gname_1200
        GifGenerator.create_gif(
            seg_frames, gp_1200, colortables_cfg=colortables, colortable_key=ck, target_width=1200, return_resized=False
        )
        selected_path = gp_1200
        selected_width = 1200
        mean_thresh = mean_thresh_1200

    sel_bytes = selected_path.stat().st_size
    sel_mb = sel_bytes / (1024.0 * 1024.0)
    qc_ok = True
    try:
        GifGenerator.validate_gif(
            selected_path,
            seg_frames,
            pass_mean_threshold=mean_thresh,
            pass_cb_threshold=cb_thresh,
            pre_resized_images=None,
        )
    except Exception:
        qc_ok = False

    import resource
    return {
        "model": job["model"],
        "layer": lid,
        "seg_idx": job["seg_idx"],
        "selected_name": selected_path.name,
        "seg_meta": {
            "segment": seg_label,
            "file": primary_name,
            "selected_file": selected_path.name,
            "width": selected_width,
            "bytes": sel_bytes,
            "gif_mb": round(sel_mb, 2),
            "gif_1400_mb": round(mb_primary, 2) if initial_width == 1400 else None,
            "mb_unit": "MiB (1024^2)",
            "over_limit": sel_mb > max_gif_mb,
            "qc_mean_threshold": mean_thresh,
            "frames": len(seg_frames),
            "qc_passed": qc_ok,
        },
        "qc_ok": qc_ok,
        "elapsed_s": time.perf_counter() - t0,
        "pid": os.getpid(),
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0,
    }


def _resolve_cbar_ticks(lcfg: Dict[str, Any], colortables: Dict[str, Any], model: Optional[str] = None) -> List[float]:
    raw = lcfg.get("cbar_ticks")
    if isinstance(raw, list):
        return [float(x) for x in raw]
    ck = (lcfg.get("model_colortables") or {}).get(model, lcfg.get("colortable")) if model else lcfg.get("colortable")
    ct = colortables.get(str(ck or ""), {}) or {}
    if isinstance(ct.get("ticks"), list):
        return [float(x) for x in ct["ticks"]]
    if isinstance(ct.get("stops"), list) and ct["stops"]:
        return [float(s[0]) for s in ct["stops"]]
    if isinstance(ct.get("levels"), list) and ct["levels"]:
        return [float(x) for x in ct["levels"]]
    return [0.0, 25.0, 50.0, 75.0, 100.0]


def _prebuild_static_overlays(layer_specs: List[Dict[str, Any]], settings: Settings) -> float:
    """Pre-build every unique static map/colorbar overlay once in the coordinator before workers start."""
    t0 = time.perf_counter()
    seen = set()
    for spec in layer_specs:
        if spec["reg_cfg"].get("dynamic_bounds_from_grid"):
            continue
        lcfg = spec["lcfg"]
        ck = (lcfg.get("model_colortables") or {}).get(spec["model"], lcfg["colortable"])
        ticks = tuple(_resolve_cbar_ticks(lcfg, settings.colortables, model=spec["model"]))
        raw_title = lcfg.get("title") or f"{{model_display}} {str(spec.get('layer') or 'layer').replace('_', ' ').upper()}"
        title = raw_title.format(model_display=spec["model_display"])
        under_white = bool(lcfg.get("under_white", False))
        dedup_key = (spec["model"], spec["region"], ck, title, ticks, under_white)
        if dedup_key in seen:
            continue
        seen.add(dedup_key)
        FastTemperatureRenderer.get_or_build_static_assets(
            model_id=spec["model"],
            model_display=spec["model_display"],
            region_cfg=spec["reg_cfg"],
            colortables_cfg=settings.colortables,
            branding_cfg=settings.branding,
            colortable_key=ck,
            title_text=title,
            cbar_ticks=list(ticks),
            cbar_label=lcfg.get("cbar_label", ""),
            under_white=under_white,
        )
    return time.perf_counter() - t0


def _sample_pids_rss_mib(pids: List[int]) -> float:
    """Measure live total RSS in MiB across main + active worker PIDs via ps."""
    if not pids:
        return 0.0
    try:
        import subprocess
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", ",".join(str(p) for p in pids)], text=True)
        kb = sum(int(tok) for tok in out.split() if tok.strip().isdigit())
        return kb / 1024.0
    except Exception:
        return 0.0


def _resolve_storm_and_cycle_from_nomads(
    model: str,
    mcfg: Dict[str, Any],
    hours: List[int],
    now_utc: Optional[datetime] = None,
    lookback_days: int = 2,
) -> Tuple[str, str, str]:
    """Discover latest complete cycle + active storm ID from NOMADS directory listing for `{storm}` models."""
    return HAFSAdapter.resolve_storm_and_cycle(
        model=model, mcfg=mcfg, hours=hours, now_utc=now_utc, lookback_days=lookback_days
    )


def build_execution_plan(
    project_root: Path,
    models: List[str],
    mode: str = "full",
    max_hour: Optional[int] = None,
    layers: Optional[List[str]] = None,
    cycle_override: Optional[str] = None,
    max_storms: Optional[int] = None,
    profile: str = "full",
    hours_override: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Compute --plan report without any network calls, downloads, or renders.

    Download size estimates use measured MiB/hour rates from `data/raw/`:
      - GFS 19-layer subset: 3.45 MiB/hr (~0.182 MiB/layer-frame)
      - HRRR 5-layer subset: 8.85 MiB/hr (~1.77 MiB/layer-frame)
      - HAFS storm.atm subset: ~7.94 MiB/hr per storm (7.48-8.39 MiB/hr measured),
        multiplied by `storms_per_cycle` (`max_storms_per_cycle` in models.yaml).
    CPU seconds/frame are assumed estimates from benchmark runs.
    """
    settings, pipeline_layers, _ = _get_cached_configs(project_root / "config")
    eff_max_h = max_hour if mode == "verify" else None
    plan_rows: List[Dict[str, Any]] = []
    total_pngs = 0
    total_dl_mb = 0.0
    total_cpu_s = 0.0

    # Measured MiB per forecast hour from data/raw/ GRIB caches (shared across layers in an hour)
    measured_mib_per_hr_full = {
        "gfs": (3.45, 19),     # 445 MiB / 129 hrs across 19 layers
        "hrrr": (8.85, 5),     # 8.85 MiB/hr across 5 layers
        "hafsa": (7.48, 4),    # 7.48 MiB/hr per storm in 97s storm/atm
        "hafsb": (8.39, 4),    # 8.39 MiB/hr per storm in 96c storm/atm
    }

    for model in models:
        mcfg = settings.models[model]
        by_cyc = mcfg.get("hours_by_cycle") or {}
        if cycle_override:
            cyc_samples = [str(cycle_override).lower().rstrip("z").zfill(2)]
        elif by_cyc:
            # Show representative synoptic vs non-synoptic cycle for HRRR
            syn = [k for k in by_cyc.keys() if k != "default_hourly"]
            cyc_samples = [syn[0] if syn else "00", "default_hourly"] if "default_hourly" in by_cyc else [syn[0]]
        else:
            cyc_samples = ["all"]

        storms_mult = (
            int(max_storms if max_storms is not None else mcfg.get("max_storms_per_cycle", 3))
            if model.startswith("hafs")
            else 1
        )

        for cyc_lbl in cyc_samples:
            cyc_arg = None if cyc_lbl in ("all", "default_hourly") else cyc_lbl
            if cyc_lbl == "default_hourly":
                cyc_arg = "01"
            active, hrs_map = get_model_layer_plan(
                settings, pipeline_layers, model, cycle=cyc_arg, max_hour=eff_max_h,
                layers_filter=layers, profile=profile, hours_override=hours_override,
            )
            unique_hrs = sorted({h for hrs in hrs_map.values() for h in hrs})
            pngs_cyc = sum(len(v) for v in hrs_map.values()) * storms_mult

            base_hr_mib, ref_layers = measured_mib_per_hr_full.get(model, (3.45, 10))
            layer_scale = min(1.0, max(1, len(active)) / max(1, ref_layers))
            dl_mb = round(len(unique_hrs) * base_hr_mib * layer_scale * storms_mult, 1)
            cpu_per_f = 1.0 if model.startswith("hafs") else 1.51  # assumed from benchmark
            cpu_s = round(pngs_cyc * cpu_per_f, 1)

            if cyc_lbl == "default_hourly":
                cyc_type_str = "hourly (non-synoptic)"
            elif cyc_arg and by_cyc:
                cyc_type_str = f"synoptic ({cyc_lbl}z)"
            elif storms_mult > 1:
                cyc_type_str = f"all cycles ({storms_mult} storms)"
            else:
                cyc_type_str = "all cycles"
            plan_rows.append({
                "model": model,
                "cycle_type": cyc_type_str,
                "layers": len(active),
                "storms": storms_mult,
                "frames_per_layer": {lid: len(hrs) for lid, hrs in hrs_map.items()},
                "total_pngs": pngs_cyc,
                "est_dl_mb": dl_mb,
                "est_cpu_s": cpu_s,
                "dl_basis": "measured_raw_grib",
                "cpu_basis": "assumed_benchmark",
            })
            # Count primary cycle once per model in totals
            if cyc_lbl == cyc_samples[0]:
                total_pngs += pngs_cyc
                total_dl_mb += dl_mb
                total_cpu_s += cpu_s

    return {
        "plan_only": True,
        "mode": mode,
        "max_hour": eff_max_h,
        "rows": plan_rows,
        "total_pngs": total_pngs,
        "est_dl_mb": round(total_dl_mb, 1),
        "est_cpu_s": round(total_cpu_s, 1),
        "notes": [
            "Download estimates (MiB) are measured from data/raw/ GRIB caches (GFS 3.45 MiB/hr, HRRR 8.85 MiB/hr, HAFS-A 7.48 MiB/hr/storm, HAFS-B 8.39 MiB/hr/storm).",
            "CPU time estimates (s) are assumed from prior worker benchmarks (1.51s/frame GFS/HRRR, 1.0s/frame HAFS).",
        ],
    }


def run_latest(
    project_root: Path,
    models: List[str],
    dry_run: bool = False,
    now_utc: Optional[datetime] = None,
    workers: Optional[int] = None,
    output_root: Optional[Path] = None,
    raw_cache_dir: Optional[Path] = None,
    value_qc_all_frames: bool = False,
    storm_overrides: Optional[Dict[str, str]] = None,
    in_process: bool = False,
    mode: str = "full",
    max_hour: Optional[int] = None,
    layers: Optional[List[str]] = None,
    plan_only: bool = False,
    cycle_override: Optional[str] = None,
    progressive: bool = False,
    max_storms: Optional[int] = None,
    gif_workers: Optional[int] = None,
    loop_workers: Optional[int] = None,
    profile: str = "full",
    hours_override: Optional[List[int]] = None,
    no_gif: bool = False,
    no_video: bool = False,
    skip_lock: bool = False,
    update_pointers: Optional[bool] = None,
) -> Dict[str, Any]:
    """Execute --plan, dry-run, verify mode, or full latest-cycle parallel pipeline."""
    if plan_only:
        plan_kwargs: Dict[str, Any] = dict(
            project_root=project_root,
            models=models,
            mode=mode,
            max_hour=max_hour,
            layers=layers,
            cycle_override=cycle_override,
            max_storms=max_storms,
        )
        if profile != "full":
            plan_kwargs["profile"] = profile
        if hours_override is not None:
            plan_kwargs["hours_override"] = hours_override
        return build_execution_plan(**plan_kwargs)

    import resource
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

    t_wall0 = time.perf_counter()
    ot0 = os.times()

    if mode not in ("full", "verify"):
        raise ValueError(f"Unsupported mode: {mode!r} (expected 'full' or 'verify')")
    update_pointers = (mode == "full") if update_pointers is None else bool(update_pointers)
    eff_max_hour = max_hour if mode == "verify" else None

    lock_fh = None
    if not skip_lock:
        lock_base = Path(os.environ["SCRATCH_DIR"]).expanduser() if os.environ.get("SCRATCH_DIR") else (project_root / "data")
        lock_path = lock_base / "cache" / ".run_latest.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_fh = lock_path.open("w")
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another run_latest.py instance is already running ({lock_path})") from e

    try:
        settings, pipeline_layers, raw_settings_cfg = _get_cached_configs(project_root / "config")
        if not dry_run and not in_process and "CONUS_mercator" in settings.regions:
            from ..visualization.fast_renderer import verify_projection_and_overlays
            verify_projection_and_overlays(settings.regions)
        from ..core.config import get_runtime_env_config
        env_cfg = get_runtime_env_config(raw_settings_cfg, project_root=project_root)
        scratch_dir = env_cfg.scratch_dir
        if output_root is not None:
            eff_output_root = Path(output_root)
        elif mode == "verify":
            eff_output_root = project_root / "data" / "review"
        else:
            eff_output_root = scratch_dir / "output"
        raw_dir = Path(raw_cache_dir) if raw_cache_dir is not None else (scratch_dir / "raw")

        pcfg = settings.app.get("pipeline", {})
        eff_workers = int(workers if workers is not None else pcfg.get("max_concurrent_workers", 4))
        eff_workers = max(1, eff_workers)
        eff_gif_workers = max(1, int(gif_workers if gif_workers is not None else pcfg.get("gif_concurrent_workers", 2)))
        eff_loop_workers = max(1, int(loop_workers if loop_workers is not None else pcfg.get("loop_concurrent_workers", 1)))
        max_memory_mb = int(pcfg.get("max_memory_mb", 6144))
        dl_threads = max(1, int(pcfg.get("download_threads", 6)))
        per_source_max = max(1, int(pcfg.get("per_source_max_concurrent", 4)))
        omp_threads = max(1, int(pcfg.get("omp_threads_per_worker", 1)))
        retry_attempts = int(pcfg.get("retry_attempts", 3))
        backoff_factor = float(pcfg.get("backoff_factor", 2.0))
        req_timeout = int(pcfg.get("request_timeout_seconds", 90))

        disk_check_path = scratch_dir if scratch_dir.exists() else project_root
        disk = shutil.disk_usage(disk_check_path)
        free_gb = disk.free / (1024 ** 3)
        low_disk_paused = (not dry_run) and (mode == "full") and (free_gb < env_cfg.min_free_disk_gb)
        if low_disk_paused:
            logger.error(
                "Low disk space on %s: %.2f GiB < %.2f GiB (MIN_FREE_DISK_GB); pausing new downloads",
                disk_check_path, free_gb, env_cfg.min_free_disk_gb,
            )
        retention_cfg = (yaml.safe_load((project_root / "config" / "models.yaml").read_text(encoding="utf-8")) or {}).get("retention", {})
        ret_preview = RetentionManager.cleanup_outputs(eff_output_root, retention_cfg, dry_run=True)
        s3_backend = _get_cached_s3_backend(raw_settings_cfg) if (mode == "full" and not dry_run) else None

        results: List[Dict[str, Any]] = []
        est_mb_total = 0.0

        model_contexts: Dict[str, Dict[str, Any]] = {}
        layer_states: Dict[Tuple[str, str], Dict[str, Any]] = {}
        layer_specs_for_overlays: List[Dict[str, Any]] = []

        # 1. Resolve complete cycles and plan active layers per model
        for model in models:
            try:
                mcfg = settings.models[model]
                region = mcfg.get("default_region", settings.branding.get("default_region", "CONUS_mercator"))
                reg_cfg = settings.regions[region]
                model_display = mcfg.get("name", model.upper())
                cyc_init = (str(cycle_override).split("_")[-1].rstrip("z").zfill(2) if cycle_override else None)
                plan_kw1: Dict[str, Any] = dict(cycle=cyc_init, max_hour=eff_max_hour, layers_filter=layers)
                if profile != "full":
                    plan_kw1["profile"] = profile
                if hours_override is not None:
                    plan_kw1["hours_override"] = hours_override
                active_layers, hours_by_layer = get_model_layer_plan(
                    settings, pipeline_layers, model, **plan_kw1
                )

                src_cfg_prim = mcfg["sources"]["primary"]
                src_cfg_fb = mcfg["sources"].get("fallback")
                if src_cfg_prim.get("type") == "noaa_nomads":
                    src_primary = NOAANOMADSSource(base_url=src_cfg_prim["base_url"], timeout=req_timeout)
                else:
                    src_primary = AWSS3Source(bucket_name=src_cfg_prim["bucket"], timeout=req_timeout)
                src_fallback = (
                    NOAANOMADSSource(base_url=src_cfg_fb["base_url"], timeout=req_timeout)
                    if isinstance(src_cfg_fb, dict) and src_cfg_fb.get("base_url")
                    else None
                )
                source_mgr = SourceManager(
                    primary=src_primary,
                    fallback=src_fallback,
                    max_retries=retry_attempts,
                    backoff_factor=backoff_factor,
                    per_source_max_concurrent=per_source_max,
                )

                storm_id_cfg = (storm_overrides or {}).get(model) or mcfg.get("storm_id")
                idx_pat = mcfg["file_patterns"]["index"]
                if "{storm}" in idx_pat:
                    if not storm_id_cfg or storm_id_cfg == "auto":
                        all_hrs_m = sorted({h for hrs in hours_by_layer.values() for h in hrs})
                        storm_targets = HAFSAdapter.discover_active_storms(
                            model=model,
                            mcfg=mcfg,
                            hours=all_hrs_m,
                            now_utc=now_utc,
                            max_storms=max_storms,
                            progressive=progressive,
                            cycle_override=cycle_override,
                        )
                    else:
                        formatted_mcfg = dict(mcfg)
                        formatted_mcfg["file_patterns"] = {
                            k: (v.replace("{storm}", storm_id_cfg) if isinstance(v, str) else v)
                            for k, v in mcfg["file_patterns"].items()
                        }
                        d_s, c_s = resolve_latest_complete_cycle(
                            model=model, model_cfg=formatted_mcfg, source_mgr=source_mgr,
                            hours_by_layer=hours_by_layer, pipeline_layers=pipeline_layers, now_utc=now_utc,
                            cycle_override=cycle_override, max_hour=eff_max_hour, progressive=progressive,
                        )
                        storm_targets = [(d_s, c_s, storm_id_cfg)]
                else:
                    d_s, c_s = resolve_latest_complete_cycle(
                        model=model, model_cfg=mcfg, source_mgr=source_mgr,
                        hours_by_layer=hours_by_layer, pipeline_layers=pipeline_layers, now_utc=now_utc,
                        cycle_override=cycle_override, max_hour=eff_max_hour, progressive=progressive,
                    )
                    storm_targets = [(d_s, c_s, None)]

                for date_str, cycle_str, storm_id in storm_targets:
                    ctx_key = f"{model}:{storm_id}" if storm_id else model
                    model_path = f"{model}/{storm_id}" if storm_id else model
                    base_model_display = mcfg.get("name", model.upper())
                    eff_model_display = f"{base_model_display} ({storm_id.upper()})" if storm_id else base_model_display

                    # Re-expand hours using the resolved cycle (e.g. HRRR 00/06/12/18z -> f48 vs hourly -> f18)
                    plan_kw2: Dict[str, Any] = dict(cycle=cycle_str, max_hour=eff_max_hour, layers_filter=layers)
                    if profile != "full":
                        plan_kw2["profile"] = profile
                    if hours_override is not None:
                        plan_kw2["hours_override"] = hours_override
                    active_layers, hours_by_layer = get_model_layer_plan(
                        settings, pipeline_layers, model, **plan_kw2
                    )
                    run_id = f"{date_str}_{cycle_str}z"

                    avail_set: Optional[set[int]] = None
                    if progressive:
                        all_hrs_cyc = sorted({h for hrs in hours_by_layer.values() for h in hrs})
                        avail_set = set()
                        for hh in all_hrs_cyc:
                            ok_h, _ = source_mgr.check_availability(
                                idx_pat.format(date=date_str, cycle=cycle_str, hour=hh, storm=storm_id or "")
                            )
                            if ok_h:
                                avail_set.add(hh)

                    pending_layers: List[str] = []
                    for lid in active_layers:
                        hrs = hours_by_layer[lid]
                        old_cyc = read_old_latest_cycle(eff_output_root, model_path, lid, region)
                        if hours_override is not None and not hrs:
                            results.append({
                                "model": model, "layer": lid, "old_cycle": old_cyc, "new_cycle": run_id,
                                "storm_id": storm_id,
                                "status": "SKIPPED (outside window)", "reason": "hour outside layer window",
                                "dl_s": 0.0, "ren_s": 0.0, "gif_s": 0.0,
                            })
                            continue
                        if hours_override is not None:
                            sdir_chk = eff_output_root / model_path / lid / region / "single" / run_id
                            gdir_chk = eff_output_root / model_path / lid / region / "gif" / run_id
                            vdir_chk = eff_output_root / model_path / lid / region / "video" / run_id
                            pngs_done = bool(hrs) and (
                                all(
                                    (sdir_chk / f"f{hh:03d}.png").exists() and validate_single_frame(sdir_chk / f"f{hh:03d}.png")
                                    for hh in hrs
                                )
                                or (
                                    s3_backend is not None
                                    and all(
                                        s3_backend.exists(f"{model_path}/{lid}/{region}/single/{run_id}/f{hh:03d}.png")
                                        for hh in hrs
                                    )
                                )
                            )
                            gif_done = no_gif or len(hrs) <= 1 or (gdir_chk.is_dir() and any(gdir_chk.glob("*.gif")))
                            vid_done = no_video or len(hrs) <= 1 or (vdir_chk.is_dir() and any(vdir_chk.glob("*.mp4")))
                            already_done = pngs_done and gif_done and vid_done
                        else:
                            already_done = is_cycle_already_passed(
                                eff_output_root, model_path, lid, region, run_id, len(hrs), s3_backend=s3_backend
                            )
                        if already_done:
                            if update_pointers and (old_cyc == "none" or run_id > old_cyc) and (eff_output_root / model_path / lid / region / "single" / run_id / "manifest.json").exists():
                                if not dry_run:
                                    sdir = eff_output_root / model_path / lid / region / "single" / run_id
                                    mdata = json.loads((sdir / "manifest.json").read_text())
                                    gnames = [s.get("selected_file") or s.get("file", f"{lid}_{s['segment']}.gif") for s in mdata.get("summary", {}).get("segments", [])]
                                    update_pointers_if_valid(eff_output_root, model_path, lid, region, run_id, [f"f{h:03d}.png" for h in hrs], gnames, mdata, True, s3_backend=s3_backend)
                            results.append({
                                "model": model, "layer": lid, "old_cycle": old_cyc, "new_cycle": run_id,
                                "storm_id": storm_id,
                                "status": "SKIPPED (already passed)", "reason": "", "dl_s": 0.0, "ren_s": 0.0, "gif_s": 0.0,
                            })
                        elif low_disk_paused:
                            results.append({
                                "model": model, "layer": lid, "old_cycle": old_cyc, "new_cycle": run_id,
                                "storm_id": storm_id,
                                "status": "PAUSED_LOW_DISK", "reason": f"free_gb={free_gb:.2f} < min={env_cfg.min_free_disk_gb:.2f}",
                                "dl_s": 0.0, "ren_s": 0.0, "gif_s": 0.0,
                            })
                        else:
                            pending_layers.append(lid)
                            est_mb_total += len(hrs) * (1.77 if model == "hrrr" else (1.98 if model.startswith("hafs") else 0.18))

                    if dry_run:
                        for lid in pending_layers:
                            hrs = hours_by_layer[lid]
                            old_cyc = read_old_latest_cycle(eff_output_root, model_path, lid, region)
                            results.append({
                                "model": model, "layer": lid, "old_cycle": old_cyc, "new_cycle": run_id,
                                "storm_id": storm_id,
                                "status": f"WOULD_BUILD ({len(hrs)}f)", "reason": "", "dl_s": 0.0, "ren_s": 0.0, "gif_s": 0.0,
                            })
                        continue

                    if not pending_layers:
                        continue

                    bounds = reg_cfg["bounds"]
                    pad = 25.0
                    lat_b = (max(-90.0, bounds["lat_min"] - pad), min(90.0, bounds["lat_max"] + pad)) if model == "gfs" else None
                    lon_b = (bounds["lon_min"] - pad, bounds["lon_max"] + pad) if model == "gfs" else None
                    dm = DownloadManager(source_manager=source_mgr, raw_cache_dir=raw_dir)

                    # Gather unique GRIB queries per hour across all pending layers of this model/storm
                    q_by_h: Dict[int, Dict[Tuple[str, Optional[str], Optional[str]], Dict[str, Any]]] = {}
                    hour_dependents: Dict[int, set[Tuple[str, str]]] = {}

                    for lid in pending_layers:
                        lcfg = pipeline_layers[lid]
                        hrs = hours_by_layer[lid]
                        old_cyc = read_old_latest_cycle(eff_output_root, model_path, lid, region)
                        sdir = eff_output_root / model_path / lid / region / "single" / run_id
                        gdir = eff_output_root / model_path / lid / region / "gif" / run_id
                        sdir.mkdir(parents=True, exist_ok=True)
                        gdir.mkdir(parents=True, exist_ok=True)

                        if avail_set is not None:
                            avail_hrs = [h for h in hrs if set(_required_hours_for_frame(model, lcfg, h)).issubset(avail_set)]
                        else:
                            avail_hrs = list(hrs)
                        is_partial = len(avail_hrs) < len(hrs)

                        frame_deps: Dict[int, List[int]] = {}
                        frames_done_pre: Dict[int, Path] = {}
                        frames_sub_pre: set[int] = set()
                        for h in avail_hrs:
                            existing_png = sdir / f"f{h:03d}.png"
                            if existing_png.exists() and validate_single_frame(existing_png):
                                frames_done_pre[h] = existing_png
                                frames_sub_pre.add(h)
                                continue
                            deps = _required_hours_for_frame(model, lcfg, h)
                            frame_deps[h] = deps
                            for dh in deps:
                                hour_dependents.setdefault(dh, set()).add((ctx_key, lid))
                            for q in required_queries_for_layer_hour(model, lid, lcfg, h):
                                target_h = int(q.pop("__extra_hour", h))
                                if model == "hrrr" and lcfg.get("hrrr_stream"):
                                    q["stream"] = str(lcfg["hrrr_stream"])
                                elif model == "rrfs" and lcfg.get("rrfs_stream"):
                                    q["stream"] = str(lcfg["rrfs_stream"])
                                key = (q["var"], q["level"], q.get("ftime"))
                                q_by_h.setdefault(target_h, {})[key] = q

                        check_hrs, vqc_deps = _required_hours_for_value_qc(model, lcfg, avail_hrs or hrs, all_frames=value_qc_all_frames)
                        if avail_hrs:
                            for dh in vqc_deps:
                                hour_dependents.setdefault(dh, set()).add((ctx_key, lid))
                                for q in required_queries_for_layer_hour(model, lid, lcfg, dh):
                                    target_h = int(q.pop("__extra_hour", dh))
                                    if model == "hrrr" and lcfg.get("hrrr_stream"):
                                        q["stream"] = str(lcfg["hrrr_stream"])
                                    elif model == "rrfs" and lcfg.get("rrfs_stream"):
                                        q["stream"] = str(lcfg["rrfs_stream"])
                                    key = (q["var"], q["level"], q.get("ftime"))
                                    q_by_h.setdefault(target_h, {})[key] = q
                        else:
                            vqc_deps = []

                        # Define expected GIF segments upfront so each segment queues as soon as its frames finish
                        seg_specs: List[Tuple[str, List[int]]] = []
                        if len(hrs) > 1 and not is_partial:
                            is_seg = bool((lcfg.get("hours") or {}).get(model, {}).get("segmented", False))
                            if is_seg and mcfg.get("forecast_schedule", {}).get("animation_segments"):
                                hrs_set = set(hrs)
                                for seg in mcfg["forecast_schedule"]["animation_segments"]:
                                    sf_hrs = [hh for hh in range(seg["start_hour"], seg["end_hour"] + 1, seg["step"]) if hh in hrs_set]
                                    if sf_hrs:
                                        seg_name = seg["name"] if len(sf_hrs) == int(seg.get("target_frames", len(sf_hrs))) else f"f{sf_hrs[0]:03d}-f{sf_hrs[-1]:03d}"
                                        seg_specs.append((seg_name, sf_hrs))
                            else:
                                seg_specs.append((f"f{hrs[0]:03d}-f{hrs[-1]:03d}", list(hrs)))

                        layer_specs_for_overlays.append({
                            "model": model, "layer": lid, "model_display": eff_model_display, "region": region, "reg_cfg": reg_cfg, "lcfg": lcfg
                        })
                        layer_states[(ctx_key, lid)] = {
                            "ctx_key": ctx_key,
                            "model": model,
                            "model_path": model_path,
                            "layer": lid,
                            "lcfg": lcfg,
                            "hrs": list(hrs),
                            "avail_hrs": list(avail_hrs),
                            "is_partial": is_partial,
                            "expected_count": len(hrs),
                            "old_cycle": old_cyc,
                            "run_id": run_id,
                            "date_str": date_str,
                            "storm_id": storm_id,
                            "region": region,
                            "reg_cfg": reg_cfg,
                            "model_display": eff_model_display,
                            "base_model_display": base_model_display,
                            "cycle_str": cycle_str,
                            "sdir": sdir,
                            "gdir": gdir,
                            "lat_b": lat_b,
                            "lon_b": lon_b,
                            "frame_deps": frame_deps,
                            "vqc_deps": vqc_deps,
                            "seg_specs": seg_specs,
                            "frames_submitted": frames_sub_pre,
                            "frames_done": frames_done_pre,       # h -> Path
                            "grid_bounds_by_hour": {},
                            "vqc_submitted": False if avail_hrs else True,
                            "vqc_result": None if avail_hrs else {"status": "PASS", "frames_checked": 0, "points_compared": 0, "max_diff": 0.0, "tolerance": 1e-3, "per_frame_diffs": {}},
                            "segs_submitted": set(), # seg_idx
                            "segs_done": {},         # seg_idx -> result dict
                            "failed_reason": None,
                            "finalized": False,
                            "ren_cpu_s": 0.0,
                            "gif_cpu_s": 0.0,
                        }

                    model_contexts[ctx_key] = {
                        "model": model,
                        "mcfg": mcfg,
                        "date_str": date_str,
                        "cycle_str": cycle_str,
                        "storm_id": storm_id,
                        "dm": dm,
                        "q_by_h": q_by_h,
                        "hour_dependents": hour_dependents,
                        "downloaded": {},
                        "ready_hours": set(),
                        "dl_t0": None,
                        "dl_total_s": 0.0,
                        "dl_pending_count": len(q_by_h),
                        "pending_layers_count": len(pending_layers),
                    }

            except Exception as me:
                logger.exception("Model %s failed: %s", model, me)
                results.append({
                    "model": model, "layer": "*", "old_cycle": "n/a", "new_cycle": "n/a",
                    "status": "FAILED", "reason": str(me)[:80], "dl_s": 0.0, "ren_s": 0.0, "gif_s": 0.0,
                })

        if dry_run or not layer_states:
            return {
                "dry_run": dry_run,
                "free_gb": round(free_gb, 2),
                "est_mb_needed": round(est_mb_total, 1),
                "retention_preview": ret_preview,
                "results": results,
            }

        # 2. Build static overlays ONCE safely in coordinator before workers start
        base_overlay_s = _prebuild_static_overlays(layer_specs_for_overlays, settings)

        def _download_hour_job(ctx_key: str, hr: int, qs_dict: Dict[Tuple[str, Optional[str], Optional[str]], Dict[str, Any]]):
            ctx = model_contexts[ctx_key]
            model_name = ctx["model"]
            dm_inst: DownloadManager = ctx["dm"]
            mcfg_m = ctx["mcfg"]
            d_s = ctx["date_str"]
            c_s = ctx["cycle_str"]
            st_s = ctx.get("storm_id") or ""
            grib_rel = mcfg_m["file_patterns"]["grib"].format(date=d_s, cycle=c_s, hour=hr, storm=st_s)
            idx_rel = mcfg_m["file_patterns"]["index"].format(date=d_s, cycle=c_s, hour=hr, storm=st_s)
            qs_list = list(qs_dict.values())
            cache_model = f"{model_name}_{st_s}" if st_s else model_name
            by_stream: Dict[str, List[Dict[str, Any]]] = {}
            for q in qs_list:
                by_stream.setdefault(str(q.get("stream") or ""), []).append(q)
            paths_map: Dict[Tuple[str, str], Path] = {}
            for stream_name, sub_qs in by_stream.items():
                s_grib = _apply_stream_name(grib_rel, stream_name, model_name)
                s_idx = _apply_stream_name(idx_rel, stream_name, model_name)
                try:
                    sub_map = dm_inst.download_hour_fields(
                        model=cache_model, date=d_s, cycle=c_s, forecast_hour=hr,
                        relative_grib_path=s_grib, relative_idx_path=s_idx, queries=sub_qs,
                        allow_missing=True,
                    )
                except TypeError:
                    sub_map = dm_inst.download_hour_fields(
                        model=cache_model, date=d_s, cycle=c_s, forecast_hour=hr,
                        relative_grib_path=s_grib, relative_idx_path=s_idx, queries=sub_qs,
                    )
                paths_map.update(sub_map)
            res_hr: Dict[Tuple[str, str, Optional[str]], Path] = {}
            for q in qs_list:
                fname = DownloadManager.build_cache_filename(cache_model, d_s, c_s, hr, q["var"], q["level"], tag=q.get("tag"))
                cpath = dm_inst._get_hour_cache_dir(cache_model, d_s, c_s) / fname
                if not cpath.exists():
                    if (q["var"], q["level"]) not in paths_map:
                        continue
                    cpath = paths_map[(q["var"], q["level"])]
                res_hr[(q["var"], q["level"], q.get("ftime"))] = cpath
            return ctx_key, hr, res_hr

        def _maybe_finalize_layer(lk: Tuple[str, str]) -> None:
            st = layer_states[lk]
            if st["finalized"]:
                return

            ctx_key = st["ctx_key"]
            model_name = st["model"]
            model_path = st["model_path"]
            lid = st["layer"]
            ctx = model_contexts[ctx_key]
            dl_s = ctx["dl_total_s"] / max(1, ctx["pending_layers_count"])

            if st["failed_reason"] is not None:
                st["finalized"] = True
                results.append({
                    "model": model_name, "layer": lid, "old_cycle": st["old_cycle"], "new_cycle": st["run_id"],
                    "storm_id": st.get("storm_id"),
                    "status": "FAILED", "reason": str(st["failed_reason"])[:80],
                    "dl_s": dl_s, "ren_s": st["ren_cpu_s"], "gif_s": st["gif_cpu_s"],
                })
                return

            avail_hrs = st["avail_hrs"]
            is_partial = st["is_partial"]
            all_frames_done = len(st["frames_done"]) == len(avail_hrs)
            all_segs_done = len(st["segs_done"]) == len(st["seg_specs"])
            vqc_done = st["vqc_result"] is not None
            if not (all_frames_done and all_segs_done and vqc_done):
                return

            st["finalized"] = True
            lcfg = st["lcfg"]
            hrs = st["hrs"]
            frames = [st["frames_done"][h] for h in avail_hrs]
            val_qc = st["vqc_result"]
            val_ok = val_qc["status"] == "PASS"

            gif_or_single_ok = True
            segments_meta: List[Dict[str, Any]] = []
            gif_names: List[str] = []
            video_names: List[str] = []
            if len(frames) == 1 and not is_partial:
                gif_or_single_ok = validate_single_frame(frames[0])
            elif not is_partial:
                for idx in range(len(st["seg_specs"])):
                    sr = st["segs_done"][idx]
                    segments_meta.append(sr["seg_meta"])
                    gif_names.append(sr["selected_name"])
                    if not sr["qc_ok"]:
                        gif_or_single_ok = False
                if not no_video and len(frames) > 1 and frames[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n":
                    from ..outputs.loop_generator import LoopGenerator
                    vdir = eff_output_root / model_path / lid / st["region"] / "video" / st["run_id"]
                    v_name = f"{lid}_{frames[0].stem}-{frames[-1].stem}"
                    v_res = LoopGenerator.create_loops(frames, vdir, layer_name=v_name, formats=["mp4"])
                    if "mp4" in v_res and "filename" in v_res["mp4"]:
                        video_names.append(v_res["mp4"]["filename"])

            all_qc_passed = gif_or_single_ok and val_ok
            manifest_status = "partial" if is_partial else ("complete" if all_qc_passed else "qc_failed")
            manifest = {
                "summary": {
                    "model": model_name,
                    "layer": lid,
                    "region": st["region"],
                    "run_id": st["run_id"],
                    "storm_id": st.get("storm_id"),
                    "palette_confirmation": resolve_palette_confirmation(
                        project_root, model_name, lid, lcfg, model_contexts[ctx_key]["mcfg"]
                    ),
                    "status": manifest_status,
                    "frames_expected": len(hrs),
                    "frames_succeeded": len(frames),
                    "frames_skipped": max(0, len(hrs) - len(avail_hrs)),
                    "frames_failed": 0 if all_qc_passed else 1,
                    "qc_passed": (all_qc_passed and not is_partial),
                    "gif_or_single_qc": "PASS" if gif_or_single_ok else "FAIL",
                    "single_frame_qc_rule": "PNG exists >= 50KB, RGB >= 900x600, std > 5.0, Value QC <= 0.001" if len(frames) == 1 else "GIF validate_gif on selected file",
                    "value_qc": val_qc,
                    "palette": lcfg["colortable"],
                    "xarray_diff": val_qc["max_diff"],
                    "grid_bounds_by_hour": st["grid_bounds_by_hour"],
                    "timing": {"dl_s": round(dl_s, 2), "render_s": round(st["ren_cpu_s"], 2), "gif_s": round(st["gif_cpu_s"], 2)},
                    "segments": segments_meta,
                }
            }
            if is_partial:
                (st["sdir"] / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                status_str = "PARTIAL"
            elif update_pointers:
                try:
                    advanced = update_pointers_if_valid(
                        eff_output_root, model_path, lid, st["region"], st["run_id"],
                        [f.name for f in frames], gif_names, manifest, all_qc_passed,
                        s3_backend=s3_backend, video_names=video_names,
                    )
                    status_str = "UPDATED" if advanced else ("QC_FAILED" if not all_qc_passed else "KEPT_NEWER")
                except StorageError as s3_exc:
                    logger.error("S3 publish/verify failed for %s.%s %s: %s", model_name, lid, st["run_id"], s3_exc)
                    status_str = "S3_UPLOAD_FAILED"
                    all_qc_passed = False
            else:
                (st["sdir"] / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                status_str = "VERIFIED (review)" if all_qc_passed else "QC_FAILED"
            results.append({
                "model": model_name, "layer": lid, "old_cycle": st["old_cycle"], "new_cycle": st["run_id"],
                "storm_id": st.get("storm_id"),
                "status": status_str, "reason": "" if all_qc_passed else "QC failed",
                "dl_s": dl_s, "ren_s": st["ren_cpu_s"], "gif_s": st["gif_cpu_s"],
            })

        # 3. Execute separate render ProcessPoolExecutor + GIF ProcessPoolExecutor + bounded ThreadPoolExecutor DAG
        pool_cls = _InlineExecutor if in_process else ProcessPoolExecutor
        pool_kwargs = {} if in_process else {
            "max_workers": eff_workers,
            "initializer": _worker_init,
            "initargs": (omp_threads, str(project_root)),
        }
        gif_pool_kwargs = {} if in_process else {
            "max_workers": eff_gif_workers,
            "initializer": _worker_init,
            "initargs": (omp_threads, str(project_root)),
        }

        peak_total_rss_mib = 0.0
        known_pids: set[int] = {os.getpid()}
        worker_peak_rss_by_pid: Dict[int, float] = {}

        with ThreadPoolExecutor(max_workers=dl_threads) as dl_pool, pool_cls(**pool_kwargs) as proc_pool, pool_cls(**gif_pool_kwargs) as gif_pool:
            active_futures: Dict[Any, Tuple[str, Any]] = {}

            # Queue all per-hour downloads cleanly across models (or submit ready layers if all frames pre-exist)
            def _submit_ready_for_model(ctx_key: str) -> None:
                ctx = model_contexts[ctx_key]
                ready = ctx["ready_hours"]
                for lk, st in layer_states.items():
                    if lk[0] != ctx_key or st["failed_reason"] is not None or st["finalized"]:
                        continue
                    model_name = st["model"]
                    # Value QC submission once required hours are ready
                    if not st["vqc_submitted"] and set(st["vqc_deps"]).issubset(ready):
                        st["vqc_submitted"] = True
                        vjob = {
                            "model": model_name, "layer": st["layer"], "lcfg": st["lcfg"],
                            "hrs": st["avail_hrs"],
                            "downloaded": {dh: ctx["downloaded"][dh] for dh in st["vqc_deps"]},
                            "lat_b": st["lat_b"], "lon_b": st["lon_b"],
                            "all_frames": value_qc_all_frames,
                        }
                        vfut = proc_pool.submit(_value_qc_task, vjob)
                        active_futures[vfut] = ("vqc", lk)

                    _submit_ready_segments(lk)

                    # Frame render submission for every ready hour
                    for h in st["avail_hrs"]:
                        if h in st["frames_submitted"]:
                            continue
                        deps = st["frame_deps"][h]
                        if set(deps).issubset(ready):
                            st["frames_submitted"].add(h)
                            fjob = {
                                "model": model_name,
                                "layer": st["layer"],
                                "hour": h,
                                "lcfg": st["lcfg"],
                                "reg_cfg": st["reg_cfg"],
                                "lat_b": st["lat_b"],
                                "lon_b": st["lon_b"],
                                "hour_paths": {dh: ctx["downloaded"][dh] for dh in deps},
                                "dest_png": str(st["sdir"] / f"f{h:03d}.png"),
                                "date_str": st["date_str"],
                                "cycle_str": st["cycle_str"],
                                "storm_id": st.get("storm_id"),
                                "colortables": settings.colortables,
                                "branding": settings.branding,
                                "model_display": st["model_display"],
                                "base_model_display": st["base_model_display"],
                                "subtitle_tag": f"Storm {st['storm_id'].upper()}" if st.get("storm_id") else None,
                            }
                            ffut = proc_pool.submit(_render_frame_task, fjob)
                            active_futures[ffut] = ("frame", (ctx_key, st["layer"], h))

            def _submit_ready_segments(lk: Tuple[str, str]) -> None:
                st = layer_states[lk]
                if st["failed_reason"] is not None or st["finalized"] or st["is_partial"]:
                    return
                for seg_idx, (seg_name, seg_hrs) in enumerate(st["seg_specs"]):
                    if seg_idx in st["segs_submitted"]:
                        continue
                    if all(hh in st["frames_done"] for hh in seg_hrs):
                        st["segs_submitted"].add(seg_idx)
                        gjob = {
                            "model": st["model"],
                            "layer": st["layer"],
                            "seg_idx": seg_idx,
                            "segment": seg_name,
                            "seg_frames": [str(st["frames_done"][hh]) for hh in seg_hrs],
                            "gdir": str(st["gdir"]),
                            "colortable_key": st["lcfg"]["colortable"],
                            "colortables": settings.colortables,
                            "gif_qc": settings.app.get("gif_qc", {}),
                            "gif_target_width": st["lcfg"].get("gif_target_width"),
                        }
                        gfut = gif_pool.submit(_gif_segment_task, gjob)
                        active_futures[gfut] = ("gif", (st["ctx_key"], st["layer"], seg_idx))

            for ctx_key, ctx in model_contexts.items():
                ctx["dl_t0"] = time.perf_counter()
                if ctx["q_by_h"]:
                    for hr, qd in sorted(ctx["q_by_h"].items()):
                        fut = dl_pool.submit(_download_hour_job, ctx_key, hr, qd)
                        active_futures[fut] = ("dl", (ctx_key, hr))
                else:
                    _submit_ready_for_model(ctx_key)

            # Main event loop
            last_rss_check = 0.0
            while active_futures:
                done, _ = wait(active_futures.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    kind_tag, meta_id = active_futures.pop(fut)
                    if kind_tag == "dl":
                        model_name, hr = meta_id
                        ctx = model_contexts[model_name]
                        ctx["dl_pending_count"] -= 1
                        if ctx["dl_pending_count"] == 0:
                            ctx["dl_total_s"] = time.perf_counter() - ctx["dl_t0"]
                        try:
                            _, _, res_hr = fut.result()
                            ctx["downloaded"][hr] = res_hr
                            ctx["ready_hours"].add(hr)
                            _submit_ready_for_model(model_name)
                        except Exception as exc:
                            logger.exception("Download %s f%03d failed: %s", model_name, hr, exc)
                            for lk in ctx["hour_dependents"].get(hr, set()):
                                st = layer_states[lk]
                                if st["failed_reason"] is None:
                                    st["failed_reason"] = f"dl f{hr:03d}: {exc}"
                                    _maybe_finalize_layer(lk)
                    elif kind_tag == "frame":
                        model_name, lid, h = meta_id
                        lk = (model_name, lid)
                        st = layer_states[lk]
                        try:
                            res = fut.result()
                            pid = int(res["pid"])
                            known_pids.add(pid)
                            if "rss_mib" in res and pid != os.getpid():
                                worker_peak_rss_by_pid[pid] = max(worker_peak_rss_by_pid.get(pid, 0.0), float(res["rss_mib"]))
                            st["frames_done"][h] = Path(res["dest_png"])
                            st["grid_bounds_by_hour"][int(h)] = res.get("grid_bounds")
                            st["ren_cpu_s"] += float(res["elapsed_s"])
                            _submit_ready_segments(lk)
                            _maybe_finalize_layer(lk)
                        except Exception as exc:
                            logger.exception("Frame %s.%s f%03d failed: %s", model_name, lid, h, exc)
                            if st["failed_reason"] is None:
                                st["failed_reason"] = f"frame f{h:03d}: {exc}"
                                _maybe_finalize_layer(lk)
                    elif kind_tag == "vqc":
                        lk = meta_id
                        st = layer_states[lk]
                        try:
                            res = fut.result()
                            pid = int(res["pid"])
                            known_pids.add(pid)
                            if "rss_mib" in res and pid != os.getpid():
                                worker_peak_rss_by_pid[pid] = max(worker_peak_rss_by_pid.get(pid, 0.0), float(res["rss_mib"]))
                            st["vqc_result"] = res["value_qc"]
                            _maybe_finalize_layer(lk)
                        except Exception as exc:
                            logger.exception("Value QC %s.%s failed: %s", lk[0], lk[1], exc)
                            if st["failed_reason"] is None:
                                st["failed_reason"] = f"value_qc: {exc}"
                                _maybe_finalize_layer(lk)
                    elif kind_tag == "gif":
                        model_name, lid, seg_idx = meta_id
                        lk = (model_name, lid)
                        st = layer_states[lk]
                        try:
                            res = fut.result()
                            pid = int(res["pid"])
                            known_pids.add(pid)
                            if "rss_mib" in res and pid != os.getpid():
                                worker_peak_rss_by_pid[pid] = max(worker_peak_rss_by_pid.get(pid, 0.0), float(res["rss_mib"]))
                            st["segs_done"][seg_idx] = res
                            st["gif_cpu_s"] += float(res["elapsed_s"])
                            _maybe_finalize_layer(lk)
                        except Exception as exc:
                            logger.exception("GIF %s.%s seg %s failed: %s", model_name, lid, seg_idx, exc)
                            if st["failed_reason"] is None:
                                st["failed_reason"] = f"gif seg {seg_idx}: {exc}"
                                _maybe_finalize_layer(lk)

                now_t = time.perf_counter()
                if now_t - last_rss_check >= 1.5 or not active_futures:
                    last_rss_check = now_t
                    rss_now = _sample_pids_rss_mib(sorted(known_pids))
                    if rss_now > peak_total_rss_mib:
                        peak_total_rss_mib = rss_now

            # Final pass in case any zero-hour edge layer needs finalization
            for lk in list(layer_states):
                _maybe_finalize_layer(lk)

        if not dry_run and mode == "full" and s3_backend is not None and update_pointers:
            for ctx_key, ctx in model_contexts.items():
                ctx_model = ctx["model"]
                ctx_storm = ctx.get("storm_id")
                ctx_run = ctx["run_id"]
                ctx_res = [
                    r for r in results
                    if r["model"] == ctx_model
                    and r.get("storm_id") == ctx_storm
                    and r["new_cycle"] == ctx_run
                ]
                if ctx_res and all(
                    r["status"] in ("UPDATED", "KEPT_NEWER", "SKIPPED (already passed)")
                    for r in ctx_res
                ):
                    from ..storage.archive import manage_s3_runs_index
                    keep_n = int(os.environ.get("S3_KEEP_RUNS") or settings.models.get(ctx_model, {}).get("keep_runs", 12))
                    manage_s3_runs_index(
                        s3_backend=s3_backend,
                        model_path=ctx["model_path"],
                        keep_runs=keep_n,
                        new_runs=[{
                            "cycle": ctx_run,
                            "status": "complete",
                            "layer_count": len(ctx_res),
                        }],
                        latest_run_id=ctx_run if any(r["status"] == "UPDATED" for r in ctx_res) else None,
                    )
                    ArchiveManager.cleanup_verified_s3_cycle_local(
                        output_root=eff_output_root,
                        raw_root=raw_dir,
                        model_path=ctx["model_path"],
                        run_id=ctx_run,
                        raw_files=list(ctx["downloaded"].values()),
                    )

        if not dry_run and mode == "full" and settings.app.get("viewer", {}).get("interactive", False):
            from ..outputs.demo_viewer import write_demo_viewer
            write_demo_viewer(eff_output_root, project_root, s3_backend=s3_backend)

        wall_clock_s = time.perf_counter() - t_wall0
        ot1 = os.times()
        cpu_time_s = (ot1.user - ot0.user) + (ot1.system - ot0.system) + (ot1.children_user - ot0.children_user) + (ot1.children_system - ot0.children_system)
        self_peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576.0
        reported_workers_rss = sum(worker_peak_rss_by_pid.values()) + self_peak_mib
        peak_rss_mib = max(peak_total_rss_mib, reported_workers_rss)

        return {
            "dry_run": dry_run,
            "free_gb": round(free_gb, 2),
            "est_mb_needed": round(est_mb_total, 1),
            "retention_preview": ret_preview,
            "workers": eff_workers,
            "gif_workers": eff_gif_workers,
            "loop_workers": eff_loop_workers,
            "memory_limit_mb": max_memory_mb,
            "base_overlay_s": round(base_overlay_s, 2),
            "wall_clock_s": round(wall_clock_s, 2),
            "cpu_time_s": round(cpu_time_s, 2),
            "peak_rss_mib": round(peak_rss_mib, 2),
            "results": results,
        }
    finally:
        if lock_fh is not None:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()
