"""Self-contained static HTML viewer (demo.html + demo_config.json) for weather outputs."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

_FRAME_RE = re.compile(r"^f(\d{3})\.png$")


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _catalog_lookup(catalog_cfg: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Map normalized layer name/id -> {name, category} from config/layer_catalog.yaml."""
    out: Dict[str, Dict[str, str]] = {}
    for mkey, items in (catalog_cfg.get("models") or {}).items():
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


def _palette_status_for_layer(lcfg: Dict[str, Any]) -> str:
    st = str(lcfg.get("palette_status") or lcfg.get("palette_confirmation") or "").strip().lower()
    if st:
        return st
    ct = str(lcfg.get("colortable") or "")
    if ct.startswith("tmp_"):
        return "temporary_copy"
    return "verified"


def build_demo_config(output_root: Path, project_root: Path) -> Dict[str, Any]:
    """Scan output_root + configs and return demo_config.json payload."""
    models_doc = _load_yaml(project_root / "config" / "models.yaml")
    models_cfg = models_doc.get("models") or {}
    layers_doc = _load_yaml(project_root / "config" / "layers.yaml")
    layers_cfg = layers_doc.get("layers") or layers_doc or {}
    catalog_doc = _load_yaml(project_root / "config" / "layer_catalog.yaml")
    cat_map = _catalog_lookup(catalog_doc)

    # Known aliases from layer_id -> layer_catalog category
    group_hints = {
        "temperature_2m": "direct",
        "dewpoint_2m": "direct",
        "wind_10m_mslp": "direct",
        "cloud_cover_total": "direct",
        "pwat": "direct",
        "precip_total": "direct",
        "precip_3h": "direct",
        "precip_6h": "direct",
        "precip_12h": "direct",
        "precip_24h": "direct",
        "precip_48h": "direct",
        "precip_120h": "direct",
        "dswrf_sfc": "direct",
        "gust_10m": "direct",
        "refc": "direct",
        "hail_sfc": "direct",
        "lightning": "direct",
        "smoke_near_sfc": "direct",
        "wv_sat": "direct",
        "rh_850mb": "pressure_level",
        "rh_700mb": "pressure_level",
        "rh_500mb": "pressure_level",
        "wind_200mb": "pressure_level",
        "wind_300mb": "pressure_level",
        "hgt_500mb": "pressure_level",
        "rh_700_300_mean": "derived",
        "heat_index": "derived",
        "wind_chill": "derived",
        "cape_sfc": "derived",
        "helicity_0_3km": "derived",
    }

    def _scan_dir_layers(base_dir: Path, ordered_layers: List[str]) -> List[Dict[str, Any]]:
        entries: List[Dict[str, Any]] = []
        for lid in ordered_layers:
            lcfg = layers_cfg.get(lid) if isinstance(layers_cfg, dict) else {}
            if not isinstance(lcfg, dict):
                lcfg = {}
            ldir = base_dir / lid
            regions_map: Dict[str, Any] = {}
            palette_status = _palette_status_for_layer(lcfg)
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
                                    pconf = str(summary.get("palette_confirmation") or "").strip().lower()
                                    if pconf:
                                        palette_status = pconf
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
            group = group_hints.get(lid) or cat_info.get("category") or "other"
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
                s_entries = _scan_dir_layers(sdir_root, ord_l)
                if any(e.get("regions") for e in s_entries):
                    storms_map[sdir_root.name] = {
                        "id": sdir_root.name,
                        "label": sdir_root.name.upper(),
                        "layers": s_entries,
                    }
            if storms_map:
                first_storm = next(iter(storms_map.values()))
                models_out[model_id] = {
                    "label": model_id.upper(),
                    "default_region": str((mcfg or {}).get("default_region") or "HAFS_storm"),
                    "storms": storms_map,
                    "layers": first_storm["layers"],
                }
            else:
                models_out[model_id] = {
                    "label": model_id.upper(),
                    "default_region": str((mcfg or {}).get("default_region") or "HAFS_storm"),
                    "status": "no_active_storm",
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

        layer_entries = _scan_dir_layers(mdir, ordered_layers)
        if layer_entries:
            models_out[model_id] = {
                "label": model_id.upper(),
                "default_region": str((mcfg or {}).get("default_region") or "CONUS_mercator"),
                "layers": layer_entries,
            }

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "refresh_interval_s": 60,
        "models": models_out,
    }


_DEMO_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Weather Model Forecast Viewer</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; padding: 12px 18px; background: var(--panel); border-bottom: 1px solid var(--border); }
  .brand { font-weight: 700; font-size: 16px; letter-spacing: 0.3px; }
  .tabs { display: flex; gap: 6px; }
  .tab { padding: 6px 14px; border-radius: 6px; border: 1px solid var(--border); background: transparent; color: var(--text); cursor: pointer; font-weight: 600; }
  .tab.active { background: var(--accent); color: #0f172a; border-color: var(--accent); }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 10px; padding: 10px 18px; background: #162032; border-bottom: 1px solid var(--border); }
  label { font-size: 12px; color: var(--muted); display: flex; flex-direction: column; gap: 4px; }
  select, button { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 10px; font-size: 13px; }
  button { cursor: pointer; }
  button:hover { border-color: var(--accent); }
  button.primary { background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 600; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; text-transform: uppercase; background: #334155; color: var(--text); }
  .badge.verified, .badge.complete { background: rgba(34,197,94,0.2); color: #86efac; border: 1px solid rgba(34,197,94,0.4); }
  .badge.pending_reference, .badge.temporary_copy, .badge.in_progress, .badge.partial { background: rgba(245,158,11,0.2); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
  .badge.placeholder, .badge.failed { background: rgba(239,68,68,0.2); color: #fca5a5; border: 1px solid rgba(239,68,68,0.4); }
  .main { display: grid; grid-template-columns: 1fr 290px; gap: 14px; padding: 14px 18px; align-items: start; }
  @media (max-width: 900px) { .main { grid-template-columns: 1fr; } }
  .viewer-box { background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 10px; text-align: center; min-height: 420px; display: flex; flex-direction: column; align-items: center; justify-content: center; }
  .viewer-box img { max-width: 100%; height: auto; border-radius: 4px; }
  .sidebar { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 12px; }
  .hours-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(54px, 1fr)); gap: 5px; max-height: 320px; overflow-y: auto; }
  .hr-btn { padding: 5px 4px; font-size: 12px; border-radius: 5px; border: 1px solid var(--border); background: var(--bg); color: var(--text); cursor: pointer; }
  .hr-btn.active { background: var(--accent); color: #0f172a; border-color: var(--accent); font-weight: 700; }
  .media-links { display: flex; flex-direction: column; gap: 6px; font-size: 12px; }
  .media-links a { color: var(--accent); text-decoration: none; word-break: break-all; }
  .media-links a:hover { text-decoration: underline; }
  .meta-row { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<header>
  <div class="brand">Weather Forecast Viewer</div>
  <div class="tabs" id="modelTabs"></div>
  <div class="meta-row">
    <span id="refreshMeta">Auto-refresh: 60s</span>
    <button id="refreshBtn" type="button">Refresh</button>
  </div>
</header>

<section class="controls">
  <label id="stormLabel" style="display:none">Storm
    <select id="stormSelect"></select>
  </label>
  <label>Run (Cycle)
    <select id="runSelect"></select>
  </label>
  <span id="runBadge" class="badge"></span>
  <label>Layer
    <select id="layerSelect"></select>
  </label>
  <span id="paletteBadge" class="badge"></span>
  <label>Region
    <select id="regionSelect"></select>
  </label>
  <div style="display:flex; gap:6px; align-items:flex-end; margin-top:14px;">
    <button id="prevBtn" type="button">&larr; Prev</button>
    <button id="playBtn" type="button" class="primary">Play</button>
    <button id="nextBtn" type="button">Next &rarr;</button>
    <select id="speedSelect" title="Playback Speed">
      <option value="1200">0.5x</option>
      <option value="600" selected>1x</option>
      <option value="300">2x</option>
      <option value="150">4x</option>
    </select>
  </div>
</section>

<main class="main">
  <div class="viewer-box">
    <div id="frameTitle" class="meta-row" style="margin-bottom:8px;">Loading...</div>
    <img id="frameImg" alt="Forecast Map" />
  </div>
  <aside class="sidebar">
    <div style="font-weight:600; font-size:13px;">Forecast Hours</div>
    <div class="hours-grid" id="hoursGrid"></div>
    <div style="font-weight:600; font-size:13px;">Loops &amp; Video</div>
    <div class="media-links" id="mediaLinks">None for this cycle</div>
  </aside>
</main>

<script>
(function() {
  let config = null;
  let runsByModel = {};
  let state = { model: null, storm: null, cycle: null, layer: null, region: null, hourIdx: 0, playing: false, timer: null };

  const el = (id) => document.getElementById(id);
  const pad3 = (n) => String(n).padStart(3, '0');

  async function fetchJson(url) {
    const res = await fetch(url + '?_t=' + Date.now(), { cache: 'no-store' });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    return res.json();
  }

  async function loadAll(preserveSelection) {
    try {
      config = await fetchJson('./demo_config.json');
      const mkeys = Object.keys(config.models || {});
      for (const mk of mkeys) {
        try {
          runsByModel[mk] = await fetchJson('./' + mk + '/runs_index.json');
        } catch (_) {
          runsByModel[mk] = null;
        }
      }
      if (!preserveSelection || !state.model || !config.models[state.model]) {
        state.model = mkeys[0] || null;
      }
      renderTabs();
      populateControls(preserveSelection);
      el('refreshMeta').textContent = 'Updated ' + (config.generated_at || '') + ' (60s)';
    } catch (e) {
      el('frameTitle').textContent = 'Failed to load demo_config.json: ' + e.message;
    }
  }

  function renderTabs() {
    const wrap = el('modelTabs');
    wrap.innerHTML = '';
    for (const [mk, mv] of Object.entries(config.models || {})) {
      const b = document.createElement('button');
      b.className = 'tab' + (mk === state.model ? ' active' : '');
      b.textContent = mv.label || mk.toUpperCase();
      b.onclick = () => {
        stopPlay();
        state.model = mk;
        state.storm = null;
        state.cycle = null;
        state.layer = null;
        state.region = null;
        state.hourIdx = 0;
        renderTabs();
        populateControls(false);
      };
      wrap.appendChild(b);
    }
  }

  function activeLayersForModel(mk) {
    const mobj = (config && config.models && config.models[mk]) || {};
    if (mobj.storms && state.storm && mobj.storms[state.storm]) {
      return mobj.storms[state.storm].layers || [];
    }
    return mobj.layers || [];
  }

  function getAvailableCycles(mk) {
    const mobj = (config && config.models && config.models[mk]) || {};
    if (!mobj.storms) {
      const ridx = runsByModel[mk];
      if (ridx && Array.isArray(ridx.runs) && ridx.runs.length) {
        return { latestComplete: ridx.latest_complete, runs: ridx.runs };
      }
    }
    const seen = new Map();
    const layers = activeLayersForModel(mk);
    for (const l of layers) {
      for (const rv of Object.values(l.regions || {})) {
        for (const [cid, cv] of Object.entries(rv.cycles || {})) {
          if (!seen.has(cid)) seen.set(cid, { cycle: cid, status: cv.status || 'complete' });
        }
      }
    }
    const sorted = Array.from(seen.values()).sort((a, b) => b.cycle.localeCompare(a.cycle));
    const latest = sorted.find(r => r.status === 'complete')?.cycle || (sorted[0]?.cycle || null);
    return { latestComplete: latest, runs: sorted };
  }

  function populateControls(preserveSelection) {
    if (!state.model) return;
    const mobj = config.models[state.model];
    const stormLbl = el('stormLabel');
    const stormSel = el('stormSelect');
    const stormKeys = mobj && mobj.storms ? Object.keys(mobj.storms) : [];
    if (stormKeys.length > 0) {
      stormLbl.style.display = '';
      stormSel.innerHTML = '';
      for (const sk of stormKeys) {
        const opt = document.createElement('option');
        opt.value = sk;
        opt.textContent = (mobj.storms[sk].label || sk.toUpperCase());
        stormSel.appendChild(opt);
      }
      if (!preserveSelection || !stormKeys.includes(state.storm)) {
        state.storm = stormKeys[0];
      }
      stormSel.value = state.storm;
      stormSel.onchange = () => { stopPlay(); state.storm = stormSel.value; state.cycle = null; state.hourIdx = 0; populateControls(true); };
    } else {
      stormLbl.style.display = 'none';
      stormSel.innerHTML = '';
      state.storm = null;
    }

    const { latestComplete, runs } = getAvailableCycles(state.model);

    const runSel = el('runSelect');
    runSel.innerHTML = '';
    for (const r of runs) {
      const opt = document.createElement('option');
      opt.value = r.cycle;
      const isLatest = r.cycle === latestComplete;
      opt.textContent = r.cycle + (isLatest ? ' (latest complete)' : '') + ' [' + r.status + ']';
      runSel.appendChild(opt);
    }
    if (!preserveSelection || !runs.some(r => r.cycle === state.cycle)) {
      state.cycle = latestComplete || (runs[0] && runs[0].cycle) || null;
    }
    if (state.cycle) runSel.value = state.cycle;
    runSel.onchange = () => { stopPlay(); state.cycle = runSel.value; state.hourIdx = 0; updateRunBadge(runs, latestComplete); renderLayerOptions(true); renderFrame(); };
    updateRunBadge(runs, latestComplete);

    renderLayerOptions(preserveSelection);
    renderFrame();
  }

  function updateRunBadge(runs, latestComplete) {
    const r = runs.find(x => x.cycle === state.cycle);
    const b = el('runBadge');
    if (!r) { b.textContent = ''; b.className = 'badge'; return; }
    b.textContent = (r.cycle === latestComplete ? 'latest complete' : r.status);
    b.className = 'badge ' + r.status;
  }

  function renderLayerOptions(preserveSelection) {
    const layers = activeLayersForModel(state.model).filter(l => Object.keys(l.regions || {}).length > 0);
    const layerSel = el('layerSelect');
    layerSel.innerHTML = '';
    const groups = {};
    for (const l of layers) {
      const g = l.group || 'other';
      (groups[g] = groups[g] || []).push(l);
    }
    for (const [g, list] of Object.entries(groups)) {
      const og = document.createElement('optgroup');
      og.label = g.replace(/_/g, ' ').toUpperCase();
      for (const l of list) {
        const opt = document.createElement('option');
        opt.value = l.id;
        opt.textContent = l.name + ' (' + l.id + ')';
        og.appendChild(opt);
      }
      layerSel.appendChild(og);
    }
    if (!preserveSelection || !layers.some(l => l.id === state.layer)) {
      state.layer = layers[0] ? layers[0].id : null;
    }
    if (state.layer) layerSel.value = state.layer;
    layerSel.onchange = () => { stopPlay(); state.layer = layerSel.value; state.hourIdx = 0; renderRegionOptions(true); renderFrame(); };
    renderRegionOptions(preserveSelection);
  }

  function renderRegionOptions(preserveSelection) {
    const mobj = config.models[state.model];
    const lobj = activeLayersForModel(state.model).find(l => l.id === state.layer);
    const regSel = el('regionSelect');
    regSel.innerHTML = '';
    const pb = el('paletteBadge');
    if (lobj) {
      pb.textContent = 'palette: ' + (lobj.palette_status || 'unknown');
      pb.className = 'badge ' + (lobj.palette_status || '');
    } else {
      pb.textContent = '';
    }
    const regs = lobj ? Object.keys(lobj.regions || {}) : [];
    for (const r of regs) {
      const opt = document.createElement('option');
      opt.value = r;
      opt.textContent = r;
      regSel.appendChild(opt);
    }
    if (!preserveSelection || !regs.includes(state.region)) {
      state.region = regs.includes(mobj.default_region) ? mobj.default_region : (regs[0] || null);
    }
    if (state.region) regSel.value = state.region;
    regSel.onchange = () => { stopPlay(); state.region = regSel.value; state.hourIdx = 0; renderFrame(); };
  }

  function getCycleObj() {
    const lobj = activeLayersForModel(state.model).find(l => l.id === state.layer);
    const robj = lobj && lobj.regions && lobj.regions[state.region];
    return robj && robj.cycles && robj.cycles[state.cycle];
  }

  function renderFrame() {
    const mobj = config && config.models[state.model];
    const cobj = getCycleObj();
    const grid = el('hoursGrid');
    const links = el('mediaLinks');
    grid.innerHTML = '';
    links.innerHTML = '';

    if (mobj && mobj.status === 'no_active_storm') {
      el('frameTitle').textContent = state.model.toUpperCase() + ': no active storm';
      el('frameImg').removeAttribute('src');
      return;
    }
    if (!cobj || !cobj.hours || !cobj.hours.length) {
      el('frameTitle').textContent = 'No frames rendered for ' + [state.model, state.storm, state.layer, state.region, state.cycle].filter(Boolean).join(' / ');
      el('frameImg').removeAttribute('src');
      return;
    }

    if (state.hourIdx >= cobj.hours.length) state.hourIdx = 0;
    const hrs = cobj.hours;
    const h = hrs[state.hourIdx];
    const fstr = 'f' + pad3(h);
    const baseParts = state.storm ? [state.model, state.storm, state.layer, state.region] : [state.model, state.layer, state.region];
    const imgUrl = './' + baseParts.concat(['single', state.cycle, fstr + '.png']).join('/');
    el('frameImg').src = imgUrl;
    el('frameTitle').textContent = [state.model.toUpperCase(), state.storm ? state.storm.toUpperCase() : null, state.layer, state.region, state.cycle, fstr].filter(Boolean).join(' | ');

    hrs.forEach((hv, idx) => {
      const btn = document.createElement('button');
      btn.className = 'hr-btn' + (idx === state.hourIdx ? ' active' : '');
      btn.textContent = 'f' + pad3(hv);
      btn.onclick = () => { stopPlay(); state.hourIdx = idx; renderFrame(); };
      grid.appendChild(btn);
    });

    const gifs = cobj.gifs || [];
    const videos = cobj.videos || [];
    if (!gifs.length && !videos.length) {
      links.textContent = 'No GIF/MP4 loops for this cycle yet';
    } else {
      for (const g of gifs) {
        const a = document.createElement('a');
        a.href = './' + baseParts.concat(['gif', state.cycle, g]).join('/');
        a.target = '_blank';
        a.textContent = 'GIF: ' + g;
        links.appendChild(a);
      }
      for (const v of videos) {
        const a = document.createElement('a');
        a.href = './' + baseParts.concat(['video', state.cycle, v]).join('/');
        a.target = '_blank';
        a.textContent = 'MP4: ' + v;
        links.appendChild(a);
      }
    }
  }

  function step(delta) {
    const cobj = getCycleObj();
    if (!cobj || !cobj.hours.length) return;
    state.hourIdx = (state.hourIdx + delta + cobj.hours.length) % cobj.hours.length;
    renderFrame();
  }

  function stopPlay() {
    if (state.timer) { clearInterval(state.timer); state.timer = null; }
    state.playing = false;
    el('playBtn').textContent = 'Play';
  }

  el('prevBtn').onclick = () => { stopPlay(); step(-1); };
  el('nextBtn').onclick = () => { stopPlay(); step(1); };
  el('playBtn').onclick = () => {
    if (state.playing) {
      stopPlay();
    } else {
      state.playing = true;
      el('playBtn').textContent = 'Pause';
      const ms = parseInt(el('speedSelect').value, 10) || 600;
      state.timer = setInterval(() => step(1), ms);
    }
  };
  el('speedSelect').onchange = () => {
    if (state.playing) { stopPlay(); el('playBtn').click(); }
  };
  el('refreshBtn').onclick = () => loadAll(true);

  loadAll(false);
  setInterval(() => loadAll(true), 60000);
})();
</script>
</body>
</html>
"""


def write_demo_viewer(
    output_root: Path,
    project_root: Path,
    s3_backend: Optional[Any] = None,
) -> Tuple[Path, Path]:
    """Generate demo_config.json and self-contained demo.html in output_root (and upload to S3)."""
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = build_demo_config(output_root, project_root)
    cfg_path = output_root / "demo_config.json"
    html_path = output_root / "demo.html"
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
