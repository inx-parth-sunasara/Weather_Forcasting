#!/usr/bin/env python3
"""Generate data/review/demo.html + data/review/thumbs/ reusing scripts/demo_report.py helpers."""

from __future__ import annotations

import argparse
import html
import io
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from scripts.demo_report import (  # noqa: E402
    compute_cycle_age_and_stale,
    load_configs,
    read_manifest_details,
)

REVIEW_DIR = PROJECT_ROOT / "data" / "review"
THUMBS_DIR = REVIEW_DIR / "thumbs"

CATEGORY_ORDER = [
    "Pressure Level: Temperature",
    "Pressure Level: Height",
    "Pressure Level: Wind + Vorticity",
    "Pressure Level: Humidity",
    "Severe Weather",
    "Surface: Temperature",
    "Surface: Precipitation & Snow",
    "Surface: Wind",
    "Surface: Moisture",
    "Surface: Clouds & Radiation",
]

LAYER_GROUP_MAP: Dict[str, str] = {
    "temp_925mb": "Pressure Level: Temperature",
    "temp_850mb": "Pressure Level: Temperature",
    "temp_700mb": "Pressure Level: Temperature",
    "temp_adv_850mb": "Pressure Level: Temperature",
    "temp_adv_700mb": "Pressure Level: Temperature",
    "hgt_500mb": "Pressure Level: Height",
    "thickness_1000_500": "Pressure Level: Height",
    "tropopause_pres": "Pressure Level: Height",
    "tropopause_theta": "Pressure Level: Height",
    "wind_200mb": "Pressure Level: Wind + Vorticity",
    "wind_250mb": "Pressure Level: Wind + Vorticity",
    "wind_300mb": "Pressure Level: Wind + Vorticity",
    "wind_500mb": "Pressure Level: Wind + Vorticity",
    "wind_700mb": "Pressure Level: Wind + Vorticity",
    "wind_850mb": "Pressure Level: Wind + Vorticity",
    "vort_500mb": "Pressure Level: Wind + Vorticity",
    "vort_500mb_rel": "Pressure Level: Wind + Vorticity",
    "vort_850mb": "Pressure Level: Wind + Vorticity",
    "vort_850mb_rel": "Pressure Level: Wind + Vorticity",
    "height_700_wind": "Pressure Level: Wind + Vorticity",
    "height_850_wind": "Pressure Level: Wind + Vorticity",
    "bulk_shear_0_6km": "Pressure Level: Wind + Vorticity",
    "rh_500mb": "Pressure Level: Humidity",
    "rh_700mb": "Pressure Level: Humidity",
    "rh_850mb": "Pressure Level: Humidity",
    "rh_700_300_mean": "Pressure Level: Humidity",
    "cape_sfc": "Severe Weather",
    "mu_cape": "Severe Weather",
    "cin_sfc": "Severe Weather",
    "lifted_index": "Severe Weather",
    "lcl_height": "Severe Weather",
    "helicity_0_3km": "Severe Weather",
    "lapse_rate_700_500": "Severe Weather",
    "reflectivity_comp": "Severe Weather",
    "refc_mslp": "Severe Weather",
    "hail_sfc": "Severe Weather",
    "lightning": "Severe Weather",
    "temperature_2m": "Surface: Temperature",
    "heat_index": "Surface: Temperature",
    "wind_chill": "Surface: Temperature",
    "precip_total": "Surface: Precipitation & Snow",
    "precip_1h": "Surface: Precipitation & Snow",
    "precip_3h": "Surface: Precipitation & Snow",
    "precip_6h": "Surface: Precipitation & Snow",
    "precip_12h": "Surface: Precipitation & Snow",
    "precip_24h": "Surface: Precipitation & Snow",
    "precip_48h": "Surface: Precipitation & Snow",
    "precip_120h": "Surface: Precipitation & Snow",
    "precip_type": "Surface: Precipitation & Snow",
    "snow_depth": "Surface: Precipitation & Snow",
    "wind_10m_mslp": "Surface: Wind",
    "mslp_wind_10m": "Surface: Wind",
    "gusts_10m": "Surface: Wind",
    "mslp_change_24h": "Surface: Wind",
    "dewpoint_2m": "Surface: Moisture",
    "pwat": "Surface: Moisture",
    "mslp_pwat": "Surface: Moisture",
    "cloud_cover_total": "Surface: Clouds & Radiation",
    "dswrf_sfc": "Surface: Clouds & Radiation",
    "ir_sat": "Surface: Clouds & Radiation",
    "wv_sat": "Surface: Clouds & Radiation",
    "smoke_colmd": "Surface: Clouds & Radiation",
}


def _make_thumb(src_png: Optional[Path], raw_bytes: Optional[bytes], dest_thumb: Path, width: int = 160) -> bool:
    try:
        if src_png is not None and src_png.exists():
            im = Image.open(src_png).convert("RGB")
        elif raw_bytes is not None:
            im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        else:
            return False
        w, h = im.size
        nh = max(1, int(round(h * (width / float(w)))))
        im.resize((width, nh), Image.Resampling.LANCZOS).save(dest_thumb, optimize=True)
        return True
    except Exception:
        return False


def _pick_frame(hours: List[int]) -> Optional[int]:
    if not hours:
        return None
    ge24 = [h for h in sorted(hours) if h >= 24]
    return ge24[0] if ge24 else sorted(hours)[-1]


def _blocked_catalog_entries(model: str, active_set: set[str]) -> List[Dict[str, str]]:
    cat_path = PROJECT_ROOT / "config" / "layer_catalog.yaml"
    if not cat_path.exists():
        return []
    cat = (yaml.safe_load(cat_path.read_text(encoding="utf-8")) or {}).get("models", {}).get(model.upper(), [])
    blocked: List[Dict[str, str]] = []
    for item in cat:
        nm = str(item.get("name") or "")
        sv = str(item.get("source_variable") or "")
        # Heuristic reason for catalog items not in active_set
        if "_clim" in sv or "anom" in nm.lower() or "% of normal" in nm.lower():
            reason = "anomaly baseline pending"
        elif "UPP" in sv or "250mb hemisphere" in nm.lower():
            reason = "field absent in GRIB / THREDDS"
        elif any(x in nm.lower() for x in ("snowfall", "supercell", "vapor transport", "precip & mslp")):
            reason = "formula not implemented"
        else:
            continue
        grp = "Severe Weather" if "supercell" in nm.lower() else ("Surface: Precipitation & Snow" if "snow" in nm.lower() or "precip" in nm.lower() else "Surface: Temperature")
        if "500mb" in nm.lower() or "850" in nm.lower():
            grp = "Pressure Level: Height" if "500mb h" in nm.lower() or "z norm" in nm.lower() else "Pressure Level: Temperature"
        blocked.append({"id": nm, "name": nm, "group": grp, "reason": reason})
    return blocked


def _scan_local_model(
    model: str,
    mcfg: Dict[str, Any],
    output_root: Path,
    pl: Dict[str, Any],
    pal_sources: Dict[str, Any],
    base_url: str,
) -> Dict[str, Any]:
    region = str(mcfg.get("default_region") or "CONUS_mercator")
    active = list(mcfg.get("active_layers") or [])
    stale_h = float(mcfg.get("stale_hours", 12.0))
    mdir = output_root / model
    scan_roots: List[Tuple[Optional[str], Path]] = [(None, mdir)]
    if model in ("hafsa", "hafsb"):
        # Check for any storm subdirs
        storm_dirs = sorted([p for p in mdir.iterdir() if p.is_dir() and p.name not in active], key=lambda p: p.name) if mdir.exists() else []
        if not storm_dirs and not (mdir / (active[0] if active else "")).exists():
            return {"model": model, "status": "no_active_storm", "cycle": "none", "layers": [], "blocked": []}
        if storm_dirs:
            scan_roots = [(p.name, p) for p in storm_dirs]

    cards: List[Dict[str, Any]] = []
    cycles_seen: set[str] = set()
    frames_done = 0
    frames_expected = 0
    gif_count = 0
    mp4_count = 0
    rendered_cnt = 0
    skipped_cnt = 0
    failed_cnt = 0

    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    for storm_id, root_dir in scan_roots:
      for lid in active:
        lcfg = pl.get(lid) or {}
        ct = str(lcfg.get("colortable") or "n/a")
        p_status = str((pal_sources.get("palettes") or {}).get(ct, {}).get("status") or "VERIFIED")
        lroot = root_dir / lid / region
        lptr = lroot / "single" / "latest.json"
        cycle = None
        if lptr.exists():
            try:
                cycle = json.loads(lptr.read_text(encoding="utf-8")).get("run_id")
            except Exception:
                cycle = None
        if not cycle and (lroot / "single").exists():
            cands = sorted([p.name for p in (lroot / "single").iterdir() if p.is_dir()], reverse=True)
            cycle = cands[0] if cands else None

        if not cycle:
            skipped_cnt += 1
            cards.append({"id": lid, "storm_id": storm_id, "name": f"[{storm_id.upper()}] {lid}" if storm_id else lid, "group": LAYER_GROUP_MAP.get(lid, "Surface: Temperature"), "status": "skipped", "palette_status": p_status, "qc": "NO DATA"})
            continue

        cycles_seen.add(cycle)
        sdir = lroot / "single" / cycle
        gdir = lroot / "gif" / cycle
        vdir = lroot / "video" / cycle
        pngs = sorted(sdir.glob("f*.png"))
        hrs = []
        for p in pngs:
            try:
                hrs.append(int(p.stem[1:]))
            except Exception:
                pass
        pick_h = _pick_frame(hrs)
        thumb_rel = None
        png_url = None
        url_prefix = f"{base_url.rstrip('/')}/{model}/{storm_id}" if storm_id else f"{base_url.rstrip('/')}/{model}"
        if pick_h is not None:
            src_png = sdir / f"f{pick_h:03d}.png"
            tname = f"{model}_{storm_id + '_' if storm_id else ''}{lid}_{cycle}_f{pick_h:03d}.png"
            if _make_thumb(src_png, None, THUMBS_DIR / tname):
                thumb_rel = f"thumbs/{tname}"
            png_url = f"{url_prefix}/{lid}/{region}/single/{cycle}/f{pick_h:03d}.png"

        mpath = sdir / "manifest.json"
        md = read_manifest_details(mpath, lid, gdir)
        summ = {}
        if mpath.exists():
            try:
                summ = (json.loads(mpath.read_text(encoding="utf-8"))).get("summary", {})
            except Exception:
                pass
        fsuc = int(summ.get("frames_succeeded") or len(hrs))
        fexp = int(summ.get("frames_expected") or len(hrs))
        frames_done += fsuc
        frames_expected += fexp
        gifs = sorted(gdir.glob("*.gif")) if gdir.exists() else []
        mp4s = sorted(vdir.glob("*.mp4")) if vdir.exists() else []
        gif_count += len(gifs)
        mp4_count += len(mp4s)
        qc_ok = summ.get("qc_passed", True)
        if fsuc > 0:
            rendered_cnt += 1
        else:
            failed_cnt += 1
        if not qc_ok:
            failed_cnt += 1

        age_s, stale_s = compute_cycle_age_and_stale(cycle, stale_h)
        cards.append({
            "id": lid,
            "name": str(lcfg.get("title") or lid).replace("{model_display}", "").strip(),
            "group": LAYER_GROUP_MAP.get(lid, "Surface: Temperature"),
            "status": "rendered" if fsuc > 0 else "failed",
            "palette": ct,
            "palette_status": p_status,
            "cycle": cycle,
            "age": age_s,
            "stale": stale_s,
            "frames": f"{fsuc}/{fexp}",
            "gif_qc": md["gif_qc"],
            "val_qc": md["val_qc"],
            "qc": "PASS" if qc_ok else "FAIL",
            "thumb": thumb_rel,
            "png_url": png_url,
            "gif_urls": [f"{base_url.rstrip('/')}/{model}/{lid}/{region}/gif/{cycle}/{g.name}" for g in gifs],
            "mp4_urls": [f"{base_url.rstrip('/')}/{model}/{lid}/{region}/video/{cycle}/{v.name}" for v in mp4s],
        })

    blocked = _blocked_catalog_entries(model, set(active))
    return {
        "model": model,
        "status": "ok" if cards else "empty",
        "cycle": sorted(cycles_seen)[-1] if cycles_seen else "none",
        "frames_done": frames_done,
        "frames_expected": frames_expected,
        "rendered": rendered_cnt,
        "skipped": skipped_cnt,
        "failed": failed_cnt,
        "blocked_count": len(blocked),
        "gifs": gif_count,
        "mp4s": mp4_count,
        "layers": cards,
        "blocked": blocked,
    }


def _scan_s3_model(
    model: str,
    mcfg: Dict[str, Any],
    s3_client: Any,
    bucket: str,
    prefix: str,
    pl: Dict[str, Any],
    pal_sources: Dict[str, Any],
    base_url: str,
) -> Dict[str, Any]:
    region = str(mcfg.get("default_region") or "CONUS_mercator")
    active = list(mcfg.get("active_layers") or [])
    stale_h = float(mcfg.get("stale_hours", 12.0))
    pfx_root = f"{prefix.strip('/')}/{model}/"
    paginator = s3_client.get_paginator("list_objects_v2")
    keys: List[str] = []
    for pg in paginator.paginate(Bucket=bucket, Prefix=pfx_root):
        for o in pg.get("Contents", []):
            keys.append(o["Key"])

    if not keys and model in ("hafsa", "hafsb"):
        return {"model": model, "status": "no_active_storm", "cycle": "none", "layers": [], "blocked": []}

    cards: List[Dict[str, Any]] = []
    cycles_seen: set[str] = set()
    frames_done = 0
    frames_expected = 0
    gif_count = 0
    mp4_count = 0
    rendered_cnt = 0
    skipped_cnt = 0
    failed_cnt = 0

    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    for lid in active:
        lcfg = pl.get(lid) or {}
        ct = str(lcfg.get("colortable") or "n/a")
        p_status = str((pal_sources.get("palettes") or {}).get(ct, {}).get("status") or "VERIFIED")
        lpfx = f"{pfx_root}{lid}/{region}/"
        lkeys = [k for k in keys if k.startswith(lpfx)]
        skeys = [k for k in lkeys if "/single/" in k and k.endswith(".png")]
        cyc_by_k: Dict[str, List[int]] = defaultdict(list)
        for k in skeys:
            parts = k.split("/")
            # .../<model>/<lid>/<region>/single/<cycle>/f000.png
            try:
                idx = parts.index("single")
                cyc = parts[idx + 1]
                hr = int(Path(k).stem[1:])
                cyc_by_k[cyc].append(hr)
            except Exception:
                pass
        if not cyc_by_k:
            skipped_cnt += 1
            cards.append({"id": lid, "name": lid, "group": LAYER_GROUP_MAP.get(lid, "Surface: Temperature"), "status": "skipped", "palette_status": p_status, "qc": "NO DATA"})
            continue

        cycle = sorted(cyc_by_k.keys())[-1]
        cycles_seen.add(cycle)
        hrs = sorted(cyc_by_k[cycle])
        pick_h = _pick_frame(hrs)
        thumb_rel = None
        png_url = None
        if pick_h is not None:
            k_png = f"{lpfx}single/{cycle}/f{pick_h:03d}.png"
            tname = f"{model}_{lid}_{cycle}_f{pick_h:03d}.png"
            try:
                raw_b = s3_client.get_object(Bucket=bucket, Key=k_png)["Body"].read()
                if _make_thumb(None, raw_b, THUMBS_DIR / tname):
                    thumb_rel = f"thumbs/{tname}"
            except Exception:
                pass
            png_url = f"{base_url.rstrip('/')}/{model}/{lid}/{region}/single/{cycle}/f{pick_h:03d}.png"

        gifs = sorted([Path(k).name for k in lkeys if f"/gif/{cycle}/" in k and k.endswith(".gif")])
        mp4s = sorted([Path(k).name for k in lkeys if f"/video/{cycle}/" in k and k.endswith(".mp4")])
        gif_count += len(gifs)
        mp4_count += len(mp4s)
        fsuc = len(hrs)
        fexp = fsuc
        qc_ok = True
        k_man = f"{lpfx}single/{cycle}/manifest.json"
        if k_man in lkeys:
            try:
                mobj = json.loads(s3_client.get_object(Bucket=bucket, Key=k_man)["Body"].read())
                summ = mobj.get("summary", {})
                fsuc = int(summ.get("frames_succeeded") or fsuc)
                fexp = int(summ.get("frames_expected") or fexp)
                qc_ok = bool(summ.get("qc_passed", True))
            except Exception:
                pass
        frames_done += fsuc
        frames_expected += fexp
        if fsuc > 0:
            rendered_cnt += 1
        else:
            failed_cnt += 1
        if not qc_ok:
            failed_cnt += 1
        age_s, stale_s = compute_cycle_age_and_stale(cycle, stale_h)
        cards.append({
            "id": lid,
            "name": str(lcfg.get("title") or lid).replace("{model_display}", "").strip(),
            "group": LAYER_GROUP_MAP.get(lid, "Surface: Temperature"),
            "status": "rendered" if fsuc > 0 else "failed",
            "palette": ct,
            "palette_status": p_status,
            "cycle": cycle,
            "age": age_s,
            "stale": stale_s,
            "frames": f"{fsuc}/{fexp}",
            "gif_qc": "PASS" if gifs else "n/a",
            "val_qc": "PASS" if qc_ok else "FAIL",
            "qc": "PASS" if qc_ok else "FAIL",
            "thumb": thumb_rel,
            "png_url": png_url,
            "gif_urls": [f"{base_url.rstrip('/')}/{model}/{lid}/{region}/gif/{cycle}/{g}" for g in gifs],
            "mp4_urls": [f"{base_url.rstrip('/')}/{model}/{lid}/{region}/video/{cycle}/{v}" for v in mp4s],
        })

    blocked = _blocked_catalog_entries(model, set(active))
    return {
        "model": model,
        "status": "ok" if cards else "empty",
        "cycle": sorted(cycles_seen)[-1] if cycles_seen else "none",
        "frames_done": frames_done,
        "frames_expected": frames_expected,
        "rendered": rendered_cnt,
        "skipped": skipped_cnt,
        "failed": failed_cnt,
        "blocked_count": len(blocked),
        "gifs": gif_count,
        "mp4s": mp4_count,
        "layers": cards,
        "blocked": blocked,
    }


def render_report_html(regions: Dict[str, Any], model_reports: List[Dict[str, Any]], now_iso: str) -> str:
    tot_ren = sum(m.get("rendered", 0) for m in model_reports)
    tot_skp = sum(m.get("skipped", 0) for m in model_reports)
    tot_fld = sum(m.get("failed", 0) for m in model_reports)
    tot_blk = sum(m.get("blocked_count", 0) for m in model_reports)

    proj_items = []
    for rname in ("CONUS_hrrr", "CONUS_mercator", "HAFS_storm"):
        r = regions.get(rname) or {}
        b = r.get("bounds") or {}
        proj_items.append(
            f"<li><strong>{html.escape(rname)}</strong>: {html.escape(str(r.get('projection', 'Mercator')))} | "
            f"Extent: <code>[{b.get('lon_min')}, {b.get('lon_max')}, {b.get('lat_min')}, {b.get('lat_max')}]</code></li>"
        )

    summary_rows = []
    for mr in model_reports:
        if mr["status"] == "no_active_storm":
            summary_rows.append(
                f"<tr><td><strong>{mr['model'].upper()}</strong></td><td colspan='7'>No active storm</td></tr>"
            )
            continue
        summary_rows.append(
            f"<tr><td><strong>{mr['model'].upper()}</strong></td><td><code>{html.escape(str(mr.get('cycle', 'none')))}</code></td>"
            f"<td>{mr.get('frames_done', 0)}/{mr.get('frames_expected', 0)}</td>"
            f"<td>{mr.get('rendered', 0)}</td><td>{mr.get('skipped', 0)}</td><td>{mr.get('failed', 0)}</td>"
            f"<td>{mr.get('blocked_count', 0)}</td><td>{mr.get('gifs', 0)} GIF / {mr.get('mp4s', 0)} MP4</td></tr>"
        )

    sections_html = []
    for mr in model_reports:
        m_upper = mr["model"].upper()
        if mr["status"] == "no_active_storm":
            sections_html.append(f"<section class='box'><h2>{m_upper}</h2><p class='muted'>No active storm — model idle.</p></section>")
            continue
        sec_head = (
            f"<section class='box'><h2>{m_upper} — Cycle <code>{html.escape(str(mr.get('cycle')))}</code></h2>"
            f"<div class='sub'>Frames: <strong>{mr.get('frames_done', 0)}/{mr.get('frames_expected', 0)}</strong> | "
            f"Rendered: <strong>{mr.get('rendered', 0)}</strong> | Skipped: <strong>{mr.get('skipped', 0)}</strong> | "
            f"Failed: <strong>{mr.get('failed', 0)}</strong> | Blocked: <strong>{mr.get('blocked_count', 0)}</strong> | "
            f"Loops: <strong>{mr.get('gifs', 0)} GIF / {mr.get('mp4s', 0)} MP4</strong></div>"
        )
        by_grp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for c in mr.get("layers", []):
            by_grp[c.get("group", "Surface: Temperature")].append(c)
        for b in mr.get("blocked", []):
            by_grp[b.get("group", "Surface: Temperature")].append({"id": b["id"], "name": b["name"], "status": "blocked", "reason": b["reason"]})

        grp_blocks = []
        for gname in CATEGORY_ORDER + sorted(g for g in by_grp if g not in CATEGORY_ORDER):
            items = by_grp.get(gname)
            if not items:
                continue
            cards_html = []
            for it in items:
                if it.get("status") == "blocked":
                    cards_html.append(
                        f"<div class='card card-blocked'><div class='thumb-ph'>BLOCKED</div>"
                        f"<div class='card-body'><div class='lname'>{html.escape(it['name'])}</div>"
                        f"<span class='badge badge-warn'>{html.escape(it['reason'])}</span></div></div>"
                    )
                else:
                    t_img = f"<img src='{html.escape(it['thumb'])}' alt='{html.escape(it['id'])}' loading='lazy'/>" if it.get("thumb") else "<div class='thumb-ph'>NO IMG</div>"
                    p_cls = "badge-ok" if it.get("palette_status") == "VERIFIED" else "badge-pending"
                    q_cls = "badge-ok" if it.get("qc") == "PASS" else "badge-warn"
                    links = []
                    gifs_list = it.get("gif_urls", [])
                    for idx_g, g in enumerate(gifs_list, 1):
                        lbl = "GIF" if len(gifs_list) == 1 else f"GIF {idx_g}"
                        links.append(f"<a href='{html.escape(g)}' target='_blank'>{lbl}</a>")
                    mp4s_list = it.get("mp4_urls", [])
                    for idx_v, v in enumerate(mp4s_list, 1):
                        lbl = "MP4" if len(mp4s_list) == 1 else f"MP4 {idx_v}"
                        links.append(f"<a href='{html.escape(v)}' target='_blank'>{lbl}</a>")
                    if it.get("png_url"):
                        links.append(f"<a href='{html.escape(it['png_url'])}' target='_blank'>PNG</a>")
                    hrs_html = ""
                    if it.get("png_urls"):
                        h_links = " ".join(f"<a href='{html.escape(u)}' target='_blank'>{html.escape(lbl)}</a>" for lbl, u in it["png_urls"])
                        hrs_html = f"<details class='links'><summary>PNG hours ({len(it['png_urls'])})</summary><div>{h_links}</div></details>"
                    miss_html = ""
                    if it.get("missing_files"):
                        miss_html = f"<div class='badge badge-warn'>Missing: {html.escape(', '.join(it['missing_files']))}</div>"
                    cards_html.append(
                        f"<div class='card'><a href='{html.escape(it.get('png_url') or '#')}' target='_blank'>{t_img}</a>"
                        f"<div class='card-body'><div class='lname'>{html.escape(it['id'])}</div>"
                        f"<div><span class='badge {p_cls}'>{html.escape(it.get('palette_status', ''))}</span>"
                        f"<span class='badge {q_cls}'>{html.escape(it.get('qc', ''))}</span></div>"
                        f"<div class='links'>{' | '.join(links) if links else 'n/a'}</div>{hrs_html}{miss_html}</div></div>"
                    )
            grp_blocks.append(f"<h3>{html.escape(gname)}</h3><div class='thumb-grid'>{''.join(cards_html)}</div>")
        sections_html.append(sec_head + "".join(grp_blocks) + "</section>")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Spartan Weather — QA Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f6f8fa; color: #1f2328; }}
  h1 {{ margin-bottom: 4px; }}
  h2 {{ margin-top: 0; border-bottom: 1px solid #eaeef2; padding-bottom: 8px; }}
  h3 {{ margin: 16px 0 8px 0; font-size: 14px; color: #24292f; }}
  .sub {{ color: #57606a; margin-bottom: 14px; font-size: 13px; }}
  .box {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #eaeef2; padding: 7px 10px; text-align: left; }}
  th {{ background: #f6f8fa; font-weight: 600; }}
  .thumb-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr)); gap: 12px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 6px; overflow: hidden; font-size: 12px; }}
  .card-blocked {{ opacity: 0.65; background: #f6f8fa; }}
  .card img {{ width: 100%; height: auto; display: block; }}
  .thumb-ph {{ height: 96px; display: flex; align-items: center; justify-content: center; background: #eaeef2; color: #57606a; font-weight: 600; }}
  .card-body {{ padding: 8px; }}
  .lname {{ font-weight: 600; margin-bottom: 4px; word-break: break-word; }}
  .links {{ margin-top: 4px; font-size: 11px; }}
  .links a {{ color: #0969da; text-decoration: none; }}
  .badge {{ padding: 2px 6px; border-radius: 10px; font-size: 10px; font-weight: 600; display: inline-block; margin-right: 3px; }}
  .badge-ok {{ background: #dafbe1; color: #1a7f37; }}
  .badge-warn {{ background: #ffebe9; color: #cf222e; }}
  .badge-pending {{ background: #fff8c5; color: #9a6700; }}
  .muted {{ color: #8c959f; font-size: 13px; }}
</style>
</head>
<body>
  <h1>Spartan Weather — QA Report</h1>
  <div class="sub">Generated UTC: <strong>{html.escape(now_iso)}</strong> | Rendered: <strong>{tot_ren}</strong> | Skipped: <strong>{tot_skp}</strong> | Failed: <strong>{tot_fld}</strong> | Blocked: <strong>{tot_blk}</strong></div>
  <div class="box">
    <h3>Projection Facts</h3>
    <ul>{''.join(proj_items)}</ul>
    <table>
      <thead><tr><th>Model</th><th>Cycle</th><th>Frames</th><th>Rendered</th><th>Skipped</th><th>Failed</th><th>Blocked</th><th>Loops</th></tr></thead>
      <tbody>{''.join(summary_rows)}</tbody>
    </table>
  </div>
  {''.join(sections_html)}
</body>
</html>"""


def export_public_demo(
    output_root: Path,
    export_dir: Path,
    models_cfg: Dict[str, Any],
    regions: Dict[str, Any],
    pl: Dict[str, Any],
    pal_sources: Dict[str, Any],
    layers_filter: Optional[List[str]] = None,
    max_png_hours: int = 1,
    skip_loops: bool = False,
) -> Tuple[Path, List[str]]:
    """Export a self-contained static public_demo/ folder with relative links only."""
    import re
    import shutil

    export_dir.mkdir(parents=True, exist_ok=True)
    assets_dir = export_dir / "assets"
    thumbs_out = export_dir / "thumbs"
    assets_dir.mkdir(parents=True, exist_ok=True)
    thumbs_out.mkdir(parents=True, exist_ok=True)

    filter_set = set(layers_filter) if layers_filter else None
    reports: List[Dict[str, Any]] = []
    for m in ("gfs", "hrrr", "rrfs", "hafsa", "hafsb"):
        rep = _scan_local_model(m, models_cfg.get(m, {}), output_root, pl, pal_sources, "assets")
        kept_cards: List[Dict[str, Any]] = []
        for card in rep.get("layers", []):
            lid = card["id"]
            if filter_set is not None and lid not in filter_set:
                continue
            if card.get("status") != "rendered":
                continue
            cyc = card["cycle"]
            storm_id = card.get("storm_id")
            # Locate region from png_url: assets/{model}/[{storm}/]{lid}/{region}/single/{cycle}/...
            parts = Path(card["png_url"]).parts
            if storm_id:
                if len(parts) < 7:
                    continue
                reg = parts[4]
                src_layer = output_root / m / storm_id / lid / reg
                dst_layer = assets_dir / m / storm_id / lid / reg
                asset_rel_base = f"assets/{m}/{storm_id}/{lid}/{reg}"
            else:
                if len(parts) < 6:
                    continue
                reg = parts[3]
                src_layer = output_root / m / lid / reg
                dst_layer = assets_dir / m / lid / reg
                asset_rel_base = f"assets/{m}/{lid}/{reg}"

            # Copy thumbnail
            if card.get("thumb"):
                t_src = REVIEW_DIR / card["thumb"]
                if t_src.exists():
                    t_dst = thumbs_out / t_src.name
                    shutil.copy2(t_src, t_dst)

            # Copy PNGs (max_png_hours <= 0 copies ALL hours)
            s_src = src_layer / "single" / cyc
            chosen: List[Path] = []
            if s_src.exists():
                pngs = sorted(s_src.glob("f*.png"))
                if int(max_png_hours) <= 0:
                    chosen = pngs
                else:
                    chosen = pngs[: int(max_png_hours)]
                    rep_name = Path(card["png_url"]).name
                    rep_src = s_src / rep_name
                    if rep_src.exists() and rep_src not in chosen:
                        chosen = ([rep_src] + chosen)[: int(max_png_hours)]
                s_dst = dst_layer / "single" / cyc
                s_dst.mkdir(parents=True, exist_ok=True)
                for p in chosen:
                    shutil.copy2(p, s_dst / p.name)
                if chosen:
                    card["png_url"] = f"{asset_rel_base}/single/{cyc}/{chosen[0].name}"
                    card["png_urls"] = [(p.stem, f"{asset_rel_base}/single/{cyc}/{p.name}") for p in chosen]

            # Copy ALL GIF segments & ALL MP4s (unless skip_loops=True)
            new_gifs: List[str] = []
            if not skip_loops:
                for gurl in card.get("gif_urls", []):
                    gname = Path(gurl).name
                    gsrc = src_layer / "gif" / cyc / gname
                    if gsrc.exists():
                        gdst = dst_layer / "gif" / cyc
                        gdst.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(gsrc, gdst / gname)
                        new_gifs.append(f"{asset_rel_base}/gif/{cyc}/{gname}")
            card["gif_urls"] = new_gifs

            new_mp4s: List[str] = []
            if not skip_loops:
                for vurl in card.get("mp4_urls", []):
                    vname = Path(vurl).name
                    vsrc = src_layer / "video" / cyc / vname
                    if vsrc.exists():
                        vdst = dst_layer / "video" / cyc
                        vdst.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(vsrc, vdst / vname)
                        new_mp4s.append(f"{asset_rel_base}/video/{cyc}/{vname}")
            card["mp4_urls"] = new_mp4s

            missing: List[str] = []
            try:
                done_n, exp_n = [int(x) for x in str(card.get("frames", "0/0")).split("/", 1)]
                if exp_n > done_n:
                    missing.append(f"{exp_n - done_n} PNGs")
            except Exception:
                pass
            if not new_gifs:
                missing.append("GIF")
            if not new_mp4s:
                missing.append("MP4")
            card["missing_files"] = missing
            kept_cards.append(card)

        rep["layers"] = kept_cards
        rep["blocked"] = []
        rep["blocked_count"] = 0
        rep["rendered"] = len(kept_cards)
        rep["gifs"] = sum(len(c["gif_urls"]) for c in kept_cards)
        rep["mp4s"] = sum(len(c["mp4_urls"]) for c in kept_cards)
        reports.append(rep)

    from weather_pipeline.outputs.demo_viewer import write_demo_viewer

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    html_text = render_report_html(regions, reports, now_iso)
    qa_path = export_dir / "qa_report.html"
    qa_path.write_text(html_text, encoding="utf-8")

    demo_path, cfg_path = write_demo_viewer(
        output_root=assets_dir,
        project_root=PROJECT_ROOT,
        html_dir=export_dir,
        asset_prefix="assets",
    )
    idx_path = export_dir / "index.html"
    shutil.copy2(demo_path, idx_path)

    bad_links: List[str] = []
    for match in re.findall(r"""(?:src|href)=['"]([^'"]+)['"]""", html_text):
        if match == "#":
            continue
        if match.startswith(("/", "http://", "https://", "file://", "..")) or "/Users/" in match:
            bad_links.append(f"ABSOLUTE_OR_EXTERNAL:{match}")
        elif not (export_dir / match).exists():
            bad_links.append(f"MISSING:{match}")

    try:
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        logo_p = str(cfg_data.get("logo_path") or "")
        if logo_p and not (export_dir / logo_p).exists():
            bad_links.append(f"MISSING:{logo_p}")
    except Exception as exc:
        bad_links.append(f"CFG_ERROR:{exc}")
    return idx_path, bad_links


def main() -> None:
    ap = argparse.ArgumentParser(description="Build data/review/demo.html QA report.")
    ap.add_argument("--mode", choices=["local", "docker"], default="local")
    ap.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "data" / "output")
    ap.add_argument("--base-url", type=str, default=None)
    ap.add_argument("--s3-endpoint", type=str, default="http://localhost:9000")
    ap.add_argument("--s3-bucket", type=str, default=os.environ.get("S3_BUCKET", "weather-local"))
    ap.add_argument("--s3-prefix", type=str, default=os.environ.get("S3_PREFIX", "weather-output"))
    ap.add_argument("--export-public-demo", type=Path, default=None, help="Export self-contained static demo folder (e.g. public_demo)")
    ap.add_argument("--layers", type=str, default="all", help="Comma-separated layer IDs or 'all' for all active layers")
    ap.add_argument("--max-png-hours", type=int, default=0, help="Max PNG frames per layer (0 = all available hours)")
    ap.add_argument("--skip-loops", action="store_true", help="Skip copying GIF and MP4 files (single-image showcase mode)")
    args = ap.parse_args()

    regions, _pal, models_cfg, pal_sources = load_configs()
    layers_raw = yaml.safe_load((PROJECT_ROOT / "config" / "layers.yaml").read_text(encoding="utf-8")) or {}
    pl = layers_raw.get("pipeline_layers") or {}

    if args.export_public_demo is not None:
        raw_l = args.layers.strip()
        lfilter = None if raw_l.lower() in ("", "all") else [x.strip() for x in raw_l.split(",") if x.strip()]
        idx_path, bad_links = export_public_demo(
            output_root=args.output_root,
            export_dir=args.export_public_demo,
            models_cfg=models_cfg,
            regions=regions,
            pl=pl,
            pal_sources=pal_sources,
            layers_filter=lfilter,
            max_png_hours=args.max_png_hours,
            skip_loops=args.skip_loops,
        )
        print(f"Exported {idx_path} (bad_links={len(bad_links)})")
        for bl in bad_links:
            print(f"  BAD_LINK: {bl}")
        return

    reports: List[Dict[str, Any]] = []
    if args.mode == "docker":
        import boto3
        s3 = boto3.client(
            "s3",
            endpoint_url=args.s3_endpoint,
            region_name=os.environ.get("AWS_REGION", "us-east-1"),
            aws_access_key_id=os.environ.get("AWS_ACCESS_KEY_ID", "minioadmin"),
            aws_secret_access_key=os.environ.get("AWS_SECRET_ACCESS_KEY", "minioadmin"),
        )
        base = args.base_url or "http://localhost:8080/data/"
        for m in ("gfs", "hrrr", "rrfs", "hafsa", "hafsb"):
            reports.append(_scan_s3_model(m, models_cfg.get(m, {}), s3, args.s3_bucket, args.s3_prefix, pl, pal_sources, base))
    else:
        base = args.base_url or "../output"
        for m in ("gfs", "hrrr", "rrfs", "hafsa", "hafsb"):
            reports.append(_scan_local_model(m, models_cfg.get(m, {}), args.output_root, pl, pal_sources, base))

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    out_html = REVIEW_DIR / "demo.html"
    out_html.write_text(render_report_html(regions, reports, now_iso), encoding="utf-8")
    print(f"Wrote {out_html}")


if __name__ == "__main__":
    main()
