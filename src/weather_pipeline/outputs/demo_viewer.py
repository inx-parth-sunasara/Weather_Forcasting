"""Self-contained static HTML viewer (demo.html + demo_config.json) for weather outputs."""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from ..core.palette_status import resolve_palette_confirmation

_FRAME_RE = re.compile(r"^f(\d{3})\.png$")

CATEGORY_ORDER: Tuple[str, ...] = (
    "Temperature",
    "Wind",
    "Precipitation",
    "Severe weather",
    "Upper air",
    "Tropical",
)

LAYER_CATEGORY_MAP: Dict[str, str] = {
    # Temperature
    "temperature_2m": "Temperature",
    "temp_2m": "Temperature",
    "temp_2m_max": "Temperature",
    "temp_2m_min": "Temperature",
    "temp_850mb": "Temperature",
    "temp_700mb": "Temperature",
    "temp_925mb": "Temperature",
    "dewpoint_2m": "Temperature",
    "heat_index": "Temperature",
    "wind_chill": "Temperature",
    "temp_2m_anom": "Temperature",
    "temp_2m_anom_1d_c": "Temperature",
    "temp_2m_anom_1d_f": "Temperature",
    "temp_2m_anom_5d_c": "Temperature",
    "temp_2m_anom_5d_f": "Temperature",
    "temp_2m_anom_7d_c": "Temperature",
    "temp_2m_anom_7d_f": "Temperature",
    "temp_adv_700mb": "Temperature",
    "temp_adv_850mb": "Temperature",
    "lapse_rate_700_500": "Temperature",
    # Wind
    "wind_10m": "Wind",
    "wind_10m_mslp": "Wind",
    "gust_10m": "Wind",
    "wind_850mb": "Wind",
    "wind_700mb": "Wind",
    "wind_500mb": "Wind",
    "wind_300mb": "Wind",
    "wind_250mb": "Wind",
    "wind_200mb": "Wind",
    "wind_shear_deep": "Wind",
    "mslp_wind_10m": "Wind",
    # Precipitation
    "precip_1h": "Precipitation",
    "precip_3h": "Precipitation",
    "precip_6h": "Precipitation",
    "precip_12h": "Precipitation",
    "precip_24h": "Precipitation",
    "precip_48h": "Precipitation",
    "precip_120h": "Precipitation",
    "precip_total": "Precipitation",
    "precip_mslp": "Precipitation",
    "precip_type": "Precipitation",
    "precip_type_mslp": "Precipitation",
    "precip_pct_normal": "Precipitation",
    "precip_anom": "Precipitation",
    "pwat": "Precipitation",
    "pwat_anom": "Precipitation",
    "pwat_pct_anom": "Precipitation",
    "ivt": "Precipitation",
    "snow_depth": "Precipitation",
    "snowfall": "Precipitation",
    "snowfall_24h": "Precipitation",
    "cloud_cover_total": "Precipitation",
    "clouds": "Precipitation",
    "ir_sat": "Precipitation",
    "wv_sat": "Precipitation",
    "dswrf_sfc": "Precipitation",
    "rh_2m": "Precipitation",
    "rh_850mb": "Precipitation",
    "rh_700mb": "Precipitation",
    "rh_500mb": "Precipitation",
    "rh_700_300_mean": "Precipitation",
    # Severe weather
    "cape_sfc": "Severe weather",
    "mucape": "Severe weather",
    "cin": "Severe weather",
    "li": "Severe weather",
    "lcl": "Severe weather",
    "helicity_0_3km": "Severe weather",
    "refc": "Severe weather",
    "hail_sfc": "Severe weather",
    "lightning": "Severe weather",
    "supercell_comp": "Severe weather",
    "smoke_near_sfc": "Severe weather",
    # Upper air
    "hgt_500mb": "Upper air",
    "hgt_500mb_anom": "Upper air",
    "z_norm_anom_500mb": "Upper air",
    "thickness_1000_500": "Upper air",
    "mslp": "Upper air",
    "mslp_24h_change": "Upper air",
    "vort_500mb": "Upper air",
    "vort_850mb": "Upper air",
    "pv_330k": "Upper air",
    "trop_press": "Upper air",
    "trop_theta": "Upper air",
    "temp_wind_mslp_700mb": "Upper air",
    "temp_wind_mslp_850mb": "Upper air",
    # Tropical
    "refc_mslp": "Tropical",
    "mslp_pwat": "Tropical",
    "height_850_wind": "Tropical",
    "height_700_wind": "Tropical",
    "sim_ir": "Tropical",
}


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _catalog_lookup(catalog_cfg: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Map normalized layer name/id -> {name, category} from config/layer_catalog.yaml."""
    out: Dict[str, Dict[str, str]] = {}
    for _mkey, items in (catalog_cfg.get("models") or {}).items():
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            cat = str(item.get("category") or "other")
            norm = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            out[norm] = {"name": name, "category": cat}
    return out


def _palette_status_for_layer(
    lcfg: Dict[str, Any],
    project_root: Optional[Path] = None,
    model_id: str = "",
    layer_id: str = "",
    mcfg: Optional[Dict[str, Any]] = None,
) -> str:
    """Palette status for the viewer; same resolution as manifests, never defaults to verified."""
    root = project_root or Path(__file__).resolve().parents[3]
    return resolve_palette_confirmation(root, model_id, layer_id, lcfg, mcfg)


def _layer_category(lid: str, model_id: str) -> str:
    if lid in LAYER_CATEGORY_MAP:
        return LAYER_CATEGORY_MAP[lid]
    if model_id in ("hafsa", "hafsb"):
        return "Tropical"
    if any(k in lid for k in ("temp", "dewpoint", "heat_index", "wind_chill", "lapse")):
        return "Temperature"
    if any(k in lid for k in ("wind", "gust")):
        return "Wind"
    if any(k in lid for k in ("precip", "snow", "pwat", "cloud", "rh_", "sat", "ivt", "dswrf")):
        return "Precipitation"
    if any(k in lid for k in ("cape", "cin", "helicity", "refc", "hail", "lightning", "supercell", "smoke")):
        return "Severe weather"
    return "Upper air"


def _find_logo_source(project_root: Path) -> Optional[Path]:
    branding = _load_yaml(project_root / "config" / "branding.yaml").get("branding") or {}
    gfs_logo = ((branding.get("models") or {}).get("gfs") or {}).get("logo") or {}
    asset_name = str(gfs_logo.get("asset") or "Spartan Icon Medium.png")
    candidates = [
        project_root / "src" / "weather_pipeline" / "visualization" / "assets" / asset_name,
        project_root / "src" / "weather_pipeline" / "visualization" / "assets" / "Spartan Icon Small.png",
        project_root / "assets" / asset_name,
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def build_demo_config(
    output_root: Path,
    project_root: Path,
    asset_prefix: str = "",
    logo_rel: str = "",
) -> Dict[str, Any]:
    """Scan output_root + configs and return demo_config.json payload."""
    models_doc = _load_yaml(project_root / "config" / "models.yaml")
    models_cfg = models_doc.get("models") or {}
    layers_doc = _load_yaml(project_root / "config" / "layers.yaml")
    layers_cfg = layers_doc.get("pipeline_layers") or layers_doc.get("layers") or layers_doc or {}
    catalog_doc = _load_yaml(project_root / "config" / "layer_catalog.yaml")
    cat_map = _catalog_lookup(catalog_doc)

    def _scan_dir_layers(base_dir: Path, ordered_layers: List[str], model_id: str) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        for lid in ordered_layers:
            lcfg = layers_cfg.get(lid) if isinstance(layers_cfg, dict) else {}
            if not isinstance(lcfg, dict):
                lcfg = {}
            ldir = base_dir / lid
            regions_map: Dict[str, Any] = {}
            palette_status = _palette_status_for_layer(lcfg, project_root, model_id, lid, models_cfg.get(model_id))
            if ldir.exists():
                for rdir in sorted(p for p in ldir.iterdir() if p.is_dir()):
                    cycles_map: Dict[str, Any] = {}
                    sdir = rdir / "single"
                    gdir = rdir / "gif"
                    vdir = rdir / "video"
                    if sdir.exists():
                        for cdir in sorted((p for p in sdir.iterdir() if p.is_dir()), reverse=True):
                            hrs: List[int] = []
                            for f in sorted(cdir.iterdir()):
                                m = _FRAME_RE.match(f.name)
                                if m:
                                    hrs.append(int(m.group(1)))
                            if not hrs:
                                continue
                            manifest_status = "complete"
                            mpath = cdir / "manifest.json"
                            if mpath.exists():
                                try:
                                    mdata = json.loads(mpath.read_text(encoding="utf-8"))
                                    summary = mdata.get("summary") or mdata
                                    manifest_status = str(summary.get("status") or "complete").lower()
                                except Exception:
                                    pass
                            gifs = sorted(p.name for p in (gdir / cdir.name).glob("*.gif")) if (gdir / cdir.name).exists() else []
                            videos = sorted(p.name for p in (vdir / cdir.name).glob("*.mp4")) if (vdir / cdir.name).exists() else []
                            cycles_map[cdir.name] = {
                                "hours": sorted(hrs),
                                "gifs": gifs,
                                "videos": videos,
                                "status": manifest_status,
                            }
                    if cycles_map:
                        regions_map[rdir.name] = {"cycles": cycles_map}

            cat_info = cat_map.get(lid, {})
            group = _layer_category(lid, model_id)
            display_name = str(lcfg.get("display_name") or lcfg.get("name") or cat_info.get("name") or lid)
            entries.append(
                {
                    "id": lid,
                    "name": display_name,
                    "group": group,
                    "palette_status": palette_status,
                    "regions": regions_map,
                }
            )
        return entries

    models_out: Dict[str, Any] = {}
    for model_id in ("gfs", "hrrr", "rrfs", "hafsa", "hafsb"):
        mcfg = models_cfg.get(model_id)
        mdir = output_root / model_id
        if not mcfg and not mdir.exists():
            continue
        active_order = list((mcfg or {}).get("active_layers") or [])
        active_set = set(active_order)

        if model_id in ("hafsa", "hafsb"):
            storm_dirs = (
                sorted(p for p in mdir.iterdir() if p.is_dir() and p.name not in active_set)
                if mdir.exists()
                else []
            )
            storms_map: Dict[str, Any] = {}
            for sdir_root in storm_dirs:
                found_l = sorted(p.name for p in sdir_root.iterdir() if p.is_dir())
                ord_l = [lid for lid in active_order if lid in found_l or mcfg]
                for lid in found_l:
                    if lid not in ord_l:
                        ord_l.append(lid)
                s_entries = _scan_dir_layers(sdir_root, ord_l, model_id)
                if any(e.get("regions") for e in s_entries):
                    storms_map[sdir_root.name] = {
                        "id": sdir_root.name,
                        "label": sdir_root.name.upper(),
                        "layers": s_entries,
                    }
            # Also scan legacy flat HAFS directories (e.g. hafsa/<layer>/... = 97s, hafsb/<layer>/... = 96c)
            flat_l = sorted(p.name for p in mdir.iterdir() if p.is_dir() and p.name in active_set) if mdir.exists() else []
            if flat_l:
                ord_flat = [lid for lid in active_order if lid in flat_l]
                for lid in flat_l:
                    if lid not in ord_flat:
                        ord_flat.append(lid)
                flat_entries = _scan_dir_layers(mdir, ord_flat, model_id)
                if any(e.get("regions") for e in flat_entries):
                    flat_id = "97s" if model_id == "hafsa" else "96c"
                    flat_lbl = "97S (27 Nov sample)" if model_id == "hafsa" else "96C (26 Nov sample)"
                    storms_map[flat_id] = {
                        "id": flat_id,
                        "label": flat_lbl,
                        "flat": True,
                        "layers": flat_entries,
                    }
            if storms_map:
                first_storm = next(iter(storms_map.values()))
                is_sample = model_id == "hafsb" and all(
                    sid == "96c" or any("20261126" in c for l in s["layers"] for r in l["regions"].values() for c in r["cycles"])
                    for sid, s in storms_map.items()
                )
                models_out[model_id] = {
                    "label": "HAFS-A" if model_id == "hafsa" else "HAFS-B",
                    "default_region": str((mcfg or {}).get("default_region") or "HAFS_storm"),
                    "status": "sample_only" if is_sample else "active",
                    "note": "No active storm (sample from 26 Nov)" if is_sample else "",
                    "storms": storms_map,
                    "layers": first_storm["layers"],
                }
            else:
                models_out[model_id] = {
                    "label": "HAFS-A" if model_id == "hafsa" else "HAFS-B",
                    "default_region": str((mcfg or {}).get("default_region") or "HAFS_storm"),
                    "status": "no_active_storm",
                    "note": "No active storm" if model_id == "hafsb" else "No data yet",
                    "storms": {},
                    "layers": [],
                }
            continue

        found_layers: List[str] = []
        if mdir.exists():
            found_layers = sorted(p.name for p in mdir.iterdir() if p.is_dir())
        ordered_layers = [lid for lid in active_order if lid in found_layers or mcfg]
        for lid in found_layers:
            if lid not in ordered_layers:
                ordered_layers.append(lid)

        layer_entries = _scan_dir_layers(mdir, ordered_layers, model_id)
        has_any = any(e.get("regions") for e in layer_entries)
        models_out[model_id] = {
            "label": model_id.upper(),
            "default_region": str((mcfg or {}).get("default_region") or "CONUS_mercator"),
            "status": "active" if has_any else "no_data",
            "note": "" if has_any else "No data yet",
            "layers": layer_entries,
        }

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "refresh_interval_s": 60,
        "asset_prefix": asset_prefix.strip("/"),
        "logo_path": logo_rel,
        "category_order": list(CATEGORY_ORDER),
        "models": models_out,
    }


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spartan Weather — Forecast Maps</title>
<style>
  :root {
    --bg: #070d14;
    --sidebar: #0c141d;
    --panel: #101a25;
    --panel-2: #152230;
    --border: #1e3144;
    --text: #e6eef7;
    --muted: #8298ae;
    --accent: #14b8a6;
    --accent-dim: rgba(20, 184, 166, 0.14);
    --accent-border: rgba(20, 184, 166, 0.45);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    min-height: 100vh;
    display: flex;
    flex-direction: column;
  }
  .topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 12px 22px;
    background: var(--sidebar);
    border-bottom: 1px solid var(--border);
  }
  .brand-wrap { display: flex; align-items: center; gap: 14px; }
  .brand-logo { height: 34px; width: auto; display: block; object-fit: contain; }
  .brand-wordmark { font-weight: 800; font-size: 14px; letter-spacing: 1.4px; color: var(--accent); }
  .title-block .kicker {
    font-size: 10px; font-weight: 700; letter-spacing: 1.3px; color: var(--accent); text-transform: uppercase;
  }
  .title-block h1 { margin: 2px 0 0; font-size: 20px; font-weight: 700; letter-spacing: -0.2px; }
  .topbar-right { display: flex; align-items: center; gap: 10px; font-size: 12px; color: var(--muted); }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
    font-size: 11px; font-weight: 600; background: var(--accent-dim); color: #5eead4; border: 1px solid var(--accent-border);
  }
  .layout {
    display: grid;
    grid-template-columns: 230px 1fr;
    flex: 1;
    min-height: 0;
  }
  @media (max-width: 920px) { .layout { grid-template-columns: 1fr; } }
  .sidebar {
    background: var(--sidebar);
    border-right: 1px solid var(--border);
    padding: 14px 12px;
    overflow-y: auto;
  }
  .sidebar-title {
    font-size: 11px; font-weight: 700; letter-spacing: 1px; color: var(--muted);
    text-transform: uppercase; margin: 4px 8px 10px;
  }
  .phase-label {
    font-size: 10px; font-weight: 700; letter-spacing: 0.9px; color: var(--muted);
    text-transform: uppercase; margin: 14px 8px 6px; opacity: 0.8;
  }
  .model-btn {
    width: 100%;
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 8px 10px;
    margin-bottom: 4px;
    border-radius: 7px;
    border: 1px solid transparent;
    background: transparent;
    color: var(--text);
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    text-align: left;
  }
  .model-btn:hover:not(:disabled) { background: var(--panel); border-color: var(--border); }
  .model-btn.active { background: var(--accent-dim); border-color: var(--accent-border); color: #5eead4; }
  .model-btn:disabled { color: #55697e; cursor: not-allowed; opacity: 0.72; }
  .model-sub { font-size: 10px; font-weight: 500; color: var(--muted); margin-left: 6px; text-transform: uppercase; }
  .lock-icon { width: 13px; height: 13px; flex-shrink: 0; opacity: 0.75; }
  .content { padding: 16px 20px; display: flex; flex-direction: column; gap: 14px; min-width: 0; }
  .controls-bar {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .field { display: flex; flex-direction: column; gap: 5px; }
  .field label {
    font-size: 10px; font-weight: 700; letter-spacing: 0.9px; color: var(--muted); text-transform: uppercase;
  }
  select, button.nav-btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 13px;
  }
  select:focus { outline: none; border-color: var(--accent); }
  .stage {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    display: flex;
    flex-direction: column;
    gap: 12px;
  }
  .stage-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 10px;
  }
  .stage-title { font-size: 17px; font-weight: 700; }
  .stage-meta { font-size: 12px; color: var(--muted); margin-top: 3px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .mode-tabs { display: flex; gap: 6px; }
  .mode-tab {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 6px 12px; border-radius: 7px; border: 1px solid var(--border);
    background: var(--panel-2); color: var(--text); font-size: 12px; font-weight: 600;
  }
  .mode-tab.active { background: var(--accent-dim); border-color: var(--accent-border); color: #5eead4; }
  .mode-tab:disabled { color: #647b91; cursor: not-allowed; opacity: 0.75; }
  .map-frame {
    background: #04080e;
    border: 1px solid var(--border);
    border-radius: 8px;
    min-height: 440px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 8px;
    position: relative;
  }
  .map-frame img { max-width: 100%; height: auto; display: block; border-radius: 4px; }
  .empty-state { color: var(--muted); font-size: 14px; text-align: center; padding: 36px 18px; }
  .nav-row {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .nav-btns { display: flex; gap: 8px; }
  button.nav-btn { cursor: pointer; font-weight: 600; padding: 6px 14px; }
  button.nav-btn:hover:not(:disabled) { border-color: var(--accent); color: #5eead4; }
  button.nav-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  .hours-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    max-height: 120px;
    overflow-y: auto;
    padding-top: 4px;
  }
  .hour-chip {
    padding: 4px 8px;
    border-radius: 5px;
    border: 1px solid var(--border);
    background: var(--panel-2);
    color: var(--muted);
    font-size: 11px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    cursor: pointer;
  }
  .hour-chip:hover { border-color: var(--accent); color: var(--text); }
  .hour-chip.active { background: var(--accent); color: #05201d; border-color: var(--accent); font-weight: 700; }
  .footer {
    padding: 10px 20px;
    border-top: 1px solid var(--border);
    background: var(--sidebar);
    color: var(--muted);
    font-size: 11px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }
</style>
</head>
<body>
  <header class="topbar">
    <div class="brand-wrap">
      <img id="brandLogo" class="brand-logo" alt="Spartan Weather" style="display:none;">
      <span id="brandWordmark" class="brand-wordmark">SPARTAN WEATHER</span>
      <div class="title-block">
        <div class="kicker">Numerical Weather Prediction</div>
        <h1>Forecast Maps</h1>
      </div>
    </div>
    <div class="topbar-right">
      <span id="updatedAt">Loading...</span>
      <span class="pill" id="modelNotePill" style="display:none;"></span>
    </div>
  </header>

  <div class="layout">
    <aside class="sidebar">
      <div class="sidebar-title">Weather models</div>
      <div class="phase-label">Phase 1</div>
      <div id="phase1List"></div>
      <div class="phase-label">Phase 2</div>
      <div id="phase2List"></div>
    </aside>

    <main class="content">
      <section class="controls-bar">
        <div class="field" id="stormField" style="display:none;">
          <label for="stormSelect">Storm</label>
          <select id="stormSelect"></select>
        </div>
        <div class="field">
          <label for="cycleSelect">Model Cycle / Run</label>
          <select id="cycleSelect"></select>
        </div>
        <div class="field">
          <label for="regionSelect">Region</label>
          <select id="regionSelect"></select>
        </div>
        <div class="field">
          <label for="layerSelect">Forecast Parameter</label>
          <select id="layerSelect"></select>
        </div>
      </section>

      <section class="stage">
        <div class="stage-head">
          <div>
            <div class="stage-title" id="stageTitle">Select a model and parameter</div>
            <div class="stage-meta" id="stageMeta"></div>
          </div>
          <div class="mode-tabs">
            <button type="button" class="mode-tab active" id="tabSingle">Single image</button>
            <button type="button" class="mode-tab" id="tabLoop">Loop (MP4)</button>
            <button type="button" class="mode-tab" id="tabGif">GIF</button>
          </div>
        </div>

        <div class="map-frame">
          <img id="frameImg" alt="Forecast map" loading="lazy" style="display:none;">
          <video id="frameVideo" controls loop muted playsinline style="display:none; max-width:100%; height:auto; border-radius:4px;"></video>
          <div id="emptyState" class="empty-state">Loading forecast maps...</div>
        </div>

        <div class="nav-row">
          <div class="nav-btns">
            <button type="button" class="nav-btn" id="prevBtn">&larr; Prev</button>
            <button type="button" class="nav-btn" id="nextBtn">Next &rarr;</button>
          </div>
          <div class="stage-meta" id="frameCounter"></div>
        </div>
        <div class="hours-wrap" id="hoursGrid"></div>
      </section>
    </main>
  </div>

  <footer class="footer">
    <span>Demo forecast - not for operational use</span>
    <span id="footerGen"></span>
  </footer>

<script>
(() => {
  const LOCK_SVG = '<svg class="lock-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4"/></svg>';
  const PHASE1_MODELS = [
    { id: 'gfs', label: 'GFS', sub: 'Global' },
    { id: 'hrrr', label: 'HRRR', sub: 'CONUS 3km' },
    { id: 'hafsa', label: 'HAFS-A', sub: 'Hurricane' },
    { id: 'hafsb', label: 'HAFS-B', sub: 'Hurricane' }
  ];
  const PHASE2_ACTIVE = [
    { id: 'rrfs', label: 'RRFS', sub: 'CONUS 3km' }
  ];
  const PHASE2_LOCKED = [
    'UKMET', 'HIRESW', 'ICON', 'CMC', 'RAP', 'NBM', 'RTMA',
    'NAVGEM', 'HWRF', 'HMON', 'HREF', 'GFS Waves', 'CFS'
  ];

  const state = {
    cfg: null,
    model: 'gfs',
    storm: '',
    layer: '',
    region: '',
    cycle: '',
    mode: 'single',
    hourIdx: 0,
    mediaIdx: 0
  };
  const preloadCache = new Image();
  const el = (id) => document.getElementById(id);

  function pad3(n) { return String(n).padStart(3, '0'); }

  function formatCycleLabel(cyc) {
    const m = /^(\\d{4})(\\d{2})(\\d{2})_(\\d{2})z$/.exec(cyc || '');
    if (!m) return cyc || '';
    return m[1] + '-' + m[2] + '-' + m[3] + ' ' + m[4] + 'z';
  }

  function formatInitValid(cyc, fhour) {
    const m = /^(\\d{4})(\\d{2})(\\d{2})_(\\d{2})z$/.exec(cyc || '');
    if (!m) return { init: cyc || '-', valid: '-' };
    const initDt = new Date(Date.UTC(Number(m[1]), Number(m[2]) - 1, Number(m[3]), Number(m[4]), 0, 0));
    const validDt = new Date(initDt.getTime() + Number(fhour || 0) * 3600000);
    const fmt = (d) => d.toISOString().slice(0, 16).replace('T', ' ') + ' UTC';
    return { init: fmt(initDt), valid: fmt(validDt) };
  }

  function getActiveModelObj() {
    return (state.cfg && state.cfg.models && state.cfg.models[state.model]) || null;
  }

  function getLayersList() {
    const mobj = getActiveModelObj();
    if (!mobj) return [];
    if (mobj.storms && Object.keys(mobj.storms).length) {
      const sobj = mobj.storms[state.storm] || Object.values(mobj.storms)[0];
      return (sobj && sobj.layers) || [];
    }
    return mobj.layers || [];
  }

  function getLayerObj() {
    return getLayersList().find(l => l.id === state.layer) || null;
  }

  function getCycleObj() {
    const lobj = getLayerObj();
    if (!lobj || !lobj.regions || !lobj.regions[state.region]) return null;
    const cycs = lobj.regions[state.region].cycles || {};
    return cycs[state.cycle] || null;
  }

  function frameUrl(hour) {
    const prefix = (state.cfg && state.cfg.asset_prefix) ? (state.cfg.asset_prefix + '/') : '';
    const mobj = getActiveModelObj();
    const sobj = (mobj && mobj.storms && state.storm) ? mobj.storms[state.storm] : null;
    const useStorm = state.storm && !(sobj && sobj.flat);
    const baseParts = useStorm
      ? [state.model, state.storm, state.layer, state.region]
      : [state.model, state.layer, state.region];
    return prefix + baseParts.join('/') + '/single/' + state.cycle + '/f' + pad3(hour) + '.png';
  }

  async function loadConfig() {
    try {
      const res = await fetch('./demo_config.json?t=' + Date.now());
      if (!res.ok) throw new Error('demo_config.json HTTP ' + res.status);
      state.cfg = await res.json();
    } catch (err) {
      try {
        const idxRes = await fetch('./runs_index.json?t=' + Date.now());
        if (idxRes.ok) {
          const idx = await idxRes.json();
          state.cfg = { generated_at: idx.updated_at || '', asset_prefix: '', models: {} };
        }
      } catch (_) {}
      if (!state.cfg) {
        el('emptyState').textContent = 'Could not load demo_config.json (' + err.message + ')';
        return;
      }
    }

    if (state.cfg.logo_path) {
      const logo = el('brandLogo');
      logo.src = state.cfg.logo_path;
      logo.style.display = 'block';
      el('brandWordmark').style.display = 'none';
    }
    el('updatedAt').textContent = state.cfg.generated_at ? ('Updated ' + state.cfg.generated_at) : '';
    el('footerGen').textContent = state.cfg.generated_at ? ('Generated ' + state.cfg.generated_at) : '';

    const avail = Object.keys(state.cfg.models || {});
    if (!avail.includes(state.model) && avail.length) {
      state.model = avail[0];
    }
    renderSidebar();
    syncSelectors();
  }

  function renderSidebar() {
    const models = (state.cfg && state.cfg.models) || {};
    const makeBtn = (m) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'model-btn' + (state.model === m.id ? ' active' : '');
      const left = document.createElement('span');
      left.textContent = m.label;
      if (m.sub) {
        const sub = document.createElement('span');
        sub.className = 'model-sub';
        sub.textContent = m.sub;
        left.appendChild(sub);
      }
      b.appendChild(left);
      b.onclick = () => {
        state.model = m.id;
        state.storm = '';
        state.layer = '';
        state.region = '';
        state.cycle = '';
        state.hourIdx = 0;
        renderSidebar();
        syncSelectors();
      };
      return b;
    };

    const p1 = el('phase1List');
    p1.innerHTML = '';
    PHASE1_MODELS.forEach(m => p1.appendChild(makeBtn(m)));

    const p2 = el('phase2List');
    p2.innerHTML = '';
    PHASE2_ACTIVE.forEach(m => p2.appendChild(makeBtn(m)));
    PHASE2_LOCKED.forEach(name => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'model-btn';
      b.disabled = true;
      b.title = 'Coming in Phase 2';
      b.innerHTML = '<span>' + name + '</span>' + LOCK_SVG;
      p2.appendChild(b);
    });
  }

  function syncSelectors() {
    const mobj = getActiveModelObj();
    const notePill = el('modelNotePill');
    if (mobj && mobj.note) {
      notePill.textContent = mobj.note;
      notePill.style.display = 'inline-flex';
    } else {
      notePill.style.display = 'none';
    }

    // Storms (HAFS)
    const stormField = el('stormField');
    const stormSel = el('stormSelect');
    stormSel.innerHTML = '';
    const storms = (mobj && mobj.storms) ? Object.keys(mobj.storms) : [];
    if (storms.length) {
      stormField.style.display = 'flex';
      storms.forEach(sid => {
        const o = document.createElement('option');
        o.value = sid;
        o.textContent = mobj.storms[sid].label || sid.toUpperCase();
        stormSel.appendChild(o);
      });
      if (!storms.includes(state.storm)) state.storm = storms[0];
      stormSel.value = state.storm;
      stormSel.onchange = () => {
        state.storm = stormSel.value;
        state.layer = '';
        state.region = '';
        state.cycle = '';
        state.hourIdx = 0;
        syncSelectors();
      };
    } else {
      stormField.style.display = 'none';
      state.storm = '';
    }

    const layers = getLayersList().filter(l => Object.keys(l.regions || {}).length > 0);
    const layerSel = el('layerSelect');
    const regSel = el('regionSelect');
    const cycSel = el('cycleSelect');
    layerSel.innerHTML = '';
    regSel.innerHTML = '';
    cycSel.innerHTML = '';

    if (!layers.length) {
      const msg = (mobj && mobj.note) ? mobj.note : (state.model === 'hafsb' ? 'No active storm' : 'No data yet');
      showEmpty(msg);
      return;
    }

    // Group parameters by category
    const catOrder = (state.cfg && state.cfg.category_order) || [];
    const grouped = new Map();
    catOrder.forEach(c => grouped.set(c, []));
    layers.forEach(l => {
      const g = l.group || 'Other';
      if (!grouped.has(g)) grouped.set(g, []);
      grouped.get(g).push(l);
    });
    for (const [cat, items] of grouped.entries()) {
      if (!items.length) continue;
      const og = document.createElement('optgroup');
      og.label = cat;
      items.forEach(l => {
        const o = document.createElement('option');
        o.value = l.id;
        o.textContent = l.name;
        og.appendChild(o);
      });
      layerSel.appendChild(og);
    }
    if (!layers.some(l => l.id === state.layer)) {
      state.layer = layers[0].id;
    }
    layerSel.value = state.layer;
    layerSel.onchange = () => {
      state.layer = layerSel.value;
      state.hourIdx = 0;
      syncRegionAndCycle();
      renderFrame();
    };

    syncRegionAndCycle();
    renderFrame();
  }

  function syncRegionAndCycle() {
    const lobj = getLayerObj();
    const regSel = el('regionSelect');
    const cycSel = el('cycleSelect');
    regSel.innerHTML = '';
    cycSel.innerHTML = '';
    if (!lobj) return;

    const regs = Object.keys(lobj.regions || {});
    regs.forEach(r => {
      const o = document.createElement('option');
      o.value = r;
      o.textContent = r;
      regSel.appendChild(o);
    });
    const defReg = (getActiveModelObj() || {}).default_region;
    if (!regs.includes(state.region)) {
      state.region = regs.includes(defReg) ? defReg : (regs[0] || '');
    }
    regSel.value = state.region;
    regSel.onchange = () => {
      state.region = regSel.value;
      state.hourIdx = 0;
      syncCycleOnly();
      renderFrame();
    };
    syncCycleOnly();
  }

  function syncCycleOnly() {
    const lobj = getLayerObj();
    const cycSel = el('cycleSelect');
    cycSel.innerHTML = '';
    if (!lobj || !lobj.regions || !lobj.regions[state.region]) return;
    const cycs = Object.keys(lobj.regions[state.region].cycles || {}).sort().reverse();
    cycs.forEach(c => {
      const o = document.createElement('option');
      o.value = c;
      o.textContent = formatCycleLabel(c);
      cycSel.appendChild(o);
    });
    if (!cycs.includes(state.cycle)) state.cycle = cycs[0] || '';
    cycSel.value = state.cycle;
    cycSel.onchange = () => {
      state.cycle = cycSel.value;
      state.hourIdx = 0;
      renderFrame();
    };
  }

  function mediaUrl(kind, fname) {
    const prefix = (state.cfg && state.cfg.asset_prefix) ? (state.cfg.asset_prefix + '/') : '';
    const mobj = getActiveModelObj();
    const sobj = (mobj && mobj.storms && state.storm) ? mobj.storms[state.storm] : null;
    const useStorm = state.storm && !(sobj && sobj.flat);
    const baseParts = useStorm
      ? [state.model, state.storm, state.layer, state.region]
      : [state.model, state.layer, state.region];
    return prefix + baseParts.join('/') + '/' + kind + '/' + state.cycle + '/' + fname;
  }

  function showEmpty(msg) {
    const mobj = getActiveModelObj();
    const mlabel = (mobj && mobj.label) ? mobj.label : state.model.toUpperCase();
    el('stageTitle').textContent = mlabel;
    el('stageMeta').textContent = '';
    el('frameImg').style.display = 'none';
    const vid = el('frameVideo');
    vid.pause();
    vid.removeAttribute('src');
    vid.style.display = 'none';
    el('emptyState').style.display = 'block';
    el('emptyState').textContent = msg;
    el('hoursGrid').innerHTML = '';
    el('frameCounter').textContent = '';
    el('prevBtn').disabled = true;
    el('nextBtn').disabled = true;
  }

  function updateModeTabs() {
    el('tabSingle').classList.toggle('active', state.mode === 'single');
    el('tabLoop').classList.toggle('active', state.mode === 'loop');
    el('tabGif').classList.toggle('active', state.mode === 'gif');
  }

  function renderFrame() {
    updateModeTabs();
    const mobj = getActiveModelObj();
    const lobj = getLayerObj();
    const cobj = getCycleObj();
    if (!mobj || !lobj || !cobj) {
      showEmpty((mobj && mobj.note) ? mobj.note : 'No data yet');
      return;
    }

    const img = el('frameImg');
    const vid = el('frameVideo');
    const grid = el('hoursGrid');
    const mlabel = mobj.label || state.model.toUpperCase();
    const stormTag = state.storm ? (' (' + state.storm.toUpperCase() + ')') : '';
    el('stageTitle').textContent = mlabel + stormTag + ' - ' + lobj.name;

    if (state.mode === 'loop') {
      img.style.display = 'none';
      const vids = cobj.videos || [];
      if (!vids.length) {
        vid.pause();
        vid.removeAttribute('src');
        vid.style.display = 'none';
        el('emptyState').style.display = 'block';
        el('emptyState').textContent = 'No MP4 loop available for this cycle';
        el('stageMeta').textContent = 'Init: ' + formatCycleLabel(state.cycle);
        el('frameCounter').textContent = '';
        grid.innerHTML = '';
        el('prevBtn').disabled = true;
        el('nextBtn').disabled = true;
        return;
      }
      if (state.mediaIdx >= vids.length) state.mediaIdx = 0;
      const vname = vids[state.mediaIdx];
      el('emptyState').style.display = 'none';
      vid.src = mediaUrl('video', vname);
      vid.style.display = 'block';
      el('stageMeta').textContent = 'Init: ' + formatCycleLabel(state.cycle) + '   |   Loop: ' + vname;
      el('frameCounter').textContent = 'Video ' + (state.mediaIdx + 1) + ' / ' + vids.length;
      el('prevBtn').disabled = vids.length <= 1;
      el('nextBtn').disabled = vids.length <= 1;
      grid.innerHTML = '';
      vids.forEach((name, idx) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'hour-chip' + (idx === state.mediaIdx ? ' active' : '');
        b.textContent = name;
        b.onclick = () => { state.mediaIdx = idx; renderFrame(); };
        grid.appendChild(b);
      });
      return;
    }

    vid.pause();
    vid.removeAttribute('src');
    vid.style.display = 'none';

    if (state.mode === 'gif') {
      const gifs = cobj.gifs || [];
      if (!gifs.length) {
        img.style.display = 'none';
        el('emptyState').style.display = 'block';
        el('emptyState').textContent = 'No GIF available for this cycle';
        el('stageMeta').textContent = 'Init: ' + formatCycleLabel(state.cycle);
        el('frameCounter').textContent = '';
        grid.innerHTML = '';
        el('prevBtn').disabled = true;
        el('nextBtn').disabled = true;
        return;
      }
      if (state.mediaIdx >= gifs.length) state.mediaIdx = 0;
      const gname = gifs[state.mediaIdx];
      el('emptyState').style.display = 'none';
      img.src = mediaUrl('gif', gname);
      img.style.display = 'block';
      el('stageMeta').textContent = 'Init: ' + formatCycleLabel(state.cycle) + '   |   GIF: ' + gname;
      el('frameCounter').textContent = 'GIF ' + (state.mediaIdx + 1) + ' / ' + gifs.length;
      el('prevBtn').disabled = gifs.length <= 1;
      el('nextBtn').disabled = gifs.length <= 1;
      grid.innerHTML = '';
      gifs.forEach((name, idx) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'hour-chip' + (idx === state.mediaIdx ? ' active' : '');
        b.textContent = name;
        b.onclick = () => { state.mediaIdx = idx; renderFrame(); };
        grid.appendChild(b);
      });
      return;
    }

    if (!cobj.hours || !cobj.hours.length) {
      showEmpty((mobj && mobj.note) ? mobj.note : 'No data yet');
      return;
    }
    if (state.hourIdx >= cobj.hours.length) state.hourIdx = 0;
    const hr = cobj.hours[state.hourIdx];
    const times = formatInitValid(state.cycle, hr);
    el('stageMeta').textContent =
      'Init: ' + times.init + '   |   Valid: ' + times.valid + '   |   Forecast Hour: f' + pad3(hr);

    img.src = frameUrl(hr);
    img.style.display = 'block';
    el('emptyState').style.display = 'none';

    if (cobj.hours.length > 1) {
      const nextHr = cobj.hours[(state.hourIdx + 1) % cobj.hours.length];
      preloadCache.src = frameUrl(nextHr);
    }

    el('frameCounter').textContent = 'Frame ' + (state.hourIdx + 1) + ' / ' + cobj.hours.length;
    el('prevBtn').disabled = cobj.hours.length <= 1;
    el('nextBtn').disabled = cobj.hours.length <= 1;

    grid.innerHTML = '';
    cobj.hours.forEach((h, idx) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'hour-chip' + (idx === state.hourIdx ? ' active' : '');
      b.textContent = 'f' + pad3(h);
      b.onclick = () => {
        state.hourIdx = idx;
        renderFrame();
      };
      grid.appendChild(b);
    });
  }

  function step(delta) {
    const cobj = getCycleObj();
    if (!cobj) return;
    if (state.mode === 'loop') {
      const n = (cobj.videos || []).length;
      if (!n) return;
      state.mediaIdx = (state.mediaIdx + delta + n) % n;
      renderFrame();
      return;
    }
    if (state.mode === 'gif') {
      const n = (cobj.gifs || []).length;
      if (!n) return;
      state.mediaIdx = (state.mediaIdx + delta + n) % n;
      renderFrame();
      return;
    }
    if (!cobj.hours || !cobj.hours.length) return;
    state.hourIdx = (state.hourIdx + delta + cobj.hours.length) % cobj.hours.length;
    renderFrame();
  }

  el('tabSingle').onclick = () => { state.mode = 'single'; renderFrame(); };
  el('tabLoop').onclick = () => { state.mode = 'loop'; state.mediaIdx = 0; renderFrame(); };
  el('tabGif').onclick = () => { state.mode = 'gif'; state.mediaIdx = 0; renderFrame(); };
  el('prevBtn').onclick = () => step(-1);
  el('nextBtn').onclick = () => step(1);

  loadConfig();
})();
</script>
</body>
</html>
"""


def write_demo_viewer(
    output_root: Path,
    project_root: Path,
    s3_backend: Optional[Any] = None,
    html_dir: Optional[Path] = None,
    asset_prefix: str = "",
) -> Tuple[Path, Path]:
    """Generate demo_config.json and self-contained demo.html."""
    output_root.mkdir(parents=True, exist_ok=True)
    target_dir = html_dir or output_root
    target_dir.mkdir(parents=True, exist_ok=True)

    logo_rel = ""
    logo_src = _find_logo_source(project_root)
    if logo_src is not None:
        logo_dst = (target_dir / asset_prefix / "spartan_logo.png") if asset_prefix else (target_dir / "spartan_logo.png")
        logo_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(logo_src, logo_dst)
        logo_rel = f"{asset_prefix.strip('/')}/spartan_logo.png" if asset_prefix.strip("/") else "spartan_logo.png"

    cfg = build_demo_config(output_root, project_root, asset_prefix=asset_prefix, logo_rel=logo_rel)
    cfg_path = target_dir / "demo_config.json"
    html_path = target_dir / "demo.html"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    html_path.write_text(_DEMO_HTML, encoding="utf-8")

    if s3_backend is not None:
        s3_backend.upload_file(cfg_path, "demo_config.json", content_type="application/json")
        s3_backend.upload_file(html_path, "demo.html", content_type="text/html; charset=utf-8")

    return html_path, cfg_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    out = root / "data" / "output"
    h, c = write_demo_viewer(out, root)
    print(f"Wrote {h} and {c}")
