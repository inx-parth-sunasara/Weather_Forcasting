#!/usr/bin/env python3
"""Read-only client demo report: reads latest.json + manifest.json + models.yaml (zero rendering)."""

from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "data" / "output"
REVIEW_DIR = PROJECT_ROOT / "data" / "review"
HAFS_PILOT_ROOT = REVIEW_DIR / "hafs_pilot"
REGIONS_PATH = PROJECT_ROOT / "config" / "regions.yaml"
LAYERS_PATH = PROJECT_ROOT / "config" / "layers.yaml"
MODELS_PATH = PROJECT_ROOT / "config" / "models.yaml"
PALETTE_SOURCES_PATH = PROJECT_ROOT / "config" / "palette_sources.yaml"


def load_configs() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    regions = (yaml.safe_load(REGIONS_PATH.read_text(encoding="utf-8")) or {}).get("regions", {})
    layers_raw = yaml.safe_load(LAYERS_PATH.read_text(encoding="utf-8")) or {}
    palettes: Dict[str, str] = {}
    for section in ("layers", "pipeline_layers"):
        for lid, lcfg in (layers_raw.get(section) or {}).items():
            if isinstance(lcfg, dict) and lcfg.get("colortable"):
                palettes[lid] = str(lcfg["colortable"])
    models = (yaml.safe_load(MODELS_PATH.read_text(encoding="utf-8")) or {}).get("models", {})
    pal_sources = yaml.safe_load(PALETTE_SOURCES_PATH.read_text(encoding="utf-8")) if PALETTE_SOURCES_PATH.exists() else {}
    return regions, palettes, models, (pal_sources or {})


def compute_cycle_age_and_stale(cycle_str: str, stale_hours: float, now_utc: Optional[datetime] = None) -> Tuple[str, str]:
    """Compute cycle age in hours and STALE flag against config threshold."""
    ref = now_utc or datetime.now(timezone.utc)
    try:
        dt = datetime.strptime(cycle_str, "%Y%m%d_%Hz").replace(tzinfo=timezone.utc)
        age_h = max(0.0, (ref - dt).total_seconds() / 3600.0)
        return f"{age_h:.1f}h", ("YES" if age_h > stale_hours else "OK")
    except Exception:
        return "n/a", "n/a"


def read_manifest_details(
    manifest_path: Path,
    layer_id: str,
    gif_dir: Path,
) -> Dict[str, Any]:
    """Read GIF QC, Value QC, palette, and exact selected GIF segments cleanly from manifest.json."""
    if not manifest_path.exists():
        return {"gif_qc": "n/a", "val_qc": "n/a", "xarray_diff": "n/a", "palette": "n/a", "gifs": []}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        summ = data.get("summary", data)
        segs = summ.get("segments", [])
        gifs: List[Path] = []
        gif_qc = "n/a"

        if segs:
            matched_all = True
            all_pass = True
            total_f = 0
            for s in segs:
                gname = s.get("selected_file") or s.get("file") or f"{layer_id}_{s['segment']}.gif"
                gp = gif_dir / gname
                if gp.exists():
                    gifs.append(gp)
                else:
                    matched_all = False
                if s.get("qc_passed") is not True:
                    all_pass = False
                total_f += int(s.get("frames", 0))
            if matched_all and all_pass and total_f > 0:
                gif_qc = f"PASS ({total_f}f/{len(segs)}s)"
            elif "gif_or_single_qc" in summ:
                gif_qc = str(summ["gif_or_single_qc"])
        elif "gif_or_single_qc" in summ:
            gif_qc = str(summ["gif_or_single_qc"])
        elif "qc_passed" in summ:
            gif_qc = "PASS" if summ["qc_passed"] is True else "FAIL"

        vqc = summ.get("value_qc")
        if isinstance(vqc, dict):
            val_qc_str = f"{vqc.get('status', 'n/a')} (max={vqc.get('max_diff')}, {vqc.get('frames_checked')}f/{vqc.get('points_compared')}p)"
        else:
            val_qc_str = "n/a"

        return {
            "gif_qc": gif_qc,
            "val_qc": val_qc_str,
            "xarray_diff": str(summ.get("xarray_diff", "n/a")),
            "palette": str(summ.get("palette", "n/a")),
            "gifs": gifs,
        }
    except Exception:
        return {"gif_qc": "n/a", "val_qc": "n/a", "xarray_diff": "n/a", "palette": "n/a", "gifs": []}


def resolve_palette_status(
    model: str,
    layer: str,
    palette_name: str,
    pal_sources_cfg: Dict[str, Any],
) -> Tuple[str, str]:
    """Return (palette_status, palette_site) using config/palette_sources.yaml."""
    overrides = pal_sources_cfg.get("model_layer_overrides") or {}
    entry = overrides.get(f"{model}.{layer}")
    if entry is None:
        entry = (pal_sources_cfg.get("palettes") or {}).get(palette_name) or {}
    status = str(entry.get("status", "PENDING_REFERENCE"))
    site = str(entry.get("source", "unknown"))
    ref_rel = entry.get("reference_file")
    if status == "VERIFIED":
        if not ref_rel or not (PROJECT_ROOT / str(ref_rel)).exists():
            status = "PENDING_REFERENCE"
    return status, site


def scan_built_layers(
    palettes_cfg: Dict[str, str],
    models_cfg: Dict[str, Any],
    pal_sources_cfg: Optional[Dict[str, Any]] = None,
    root_dir: Path = OUTPUT_ROOT,
    is_pilot: bool = False,
    per_storm: bool = False,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not root_dir.exists():
        return rows

    now_utc = datetime.now(timezone.utc)
    if per_storm:
        candidates = sorted(root_dir.glob("*/*/*/*"))
    else:
        candidates = sorted(root_dir.glob("*/*/*"))

    for region_dir in candidates:
        if not region_dir.is_dir():
            continue
        if per_storm:
            model = region_dir.parents[2].name
            storm_id = region_dir.parents[1].name
            layer = region_dir.parent.name
            region = region_dir.name
        else:
            model = region_dir.parents[1].name
            storm_id = None
            layer = region_dir.parent.name
            region = region_dir.name

        single_root = region_dir / "single"
        if not single_root.exists():
            continue

        cycles = sorted([d.name for d in single_root.iterdir() if d.is_dir()])
        if not cycles:
            continue

        # Follow single/latest.json strictly if present
        cycle = cycles[-1]
        latest_ptr = single_root / "latest.json"
        if latest_ptr.exists():
            try:
                ptr_cycle = json.loads(latest_ptr.read_text(encoding="utf-8")).get("run_id")
                if ptr_cycle and (single_root / ptr_cycle).is_dir():
                    cycle = ptr_cycle
            except Exception:
                pass

        pngs = sorted((single_root / cycle).glob("f*.png"))
        if not pngs:
            continue

        frame_range = f"{pngs[0].stem}..{pngs[-1].stem}" if len(pngs) > 1 else pngs[0].stem
        frames_str = f"{len(pngs)} ({frame_range})"
        preview_png = pngs[min(len(pngs) // 2, len(pngs) - 1)]

        gif_dir = region_dir / "gif" / cycle
        m_info = read_manifest_details(single_root / cycle / "manifest.json", layer, gif_dir)
        gifs = m_info["gifs"]
        if not gifs and gif_dir.exists():
            # Fallback when legacy run lacks segments list in manifest
            gifs = sorted(g for g in gif_dir.glob("*.gif") if not g.stem.endswith("_1200w"))

        if gifs:
            total_mb = sum(g.stat().st_size for g in gifs) / 1048576.0
            gif_size_str = f"{total_mb:.2f} MB" if len(gifs) == 1 else f"{total_mb:.2f} MB ({len(gifs)} segs)"
        else:
            gif_size_str = "n/a"

        stale_thresh = float((models_cfg.get(model) or {}).get("stale_hours", 12.0))
        age_str, stale_str = compute_cycle_age_and_stale(cycle, stale_thresh, now_utc=now_utc)
        pal = m_info["palette"]
        if pal == "n/a":
            pal = palettes_cfg.get(layer, "n/a")
        pal_status, pal_site = resolve_palette_status(model, layer, pal, pal_sources_cfg or {})

        model_label = f"{model} ({storm_id.upper()})" if storm_id else model
        rows.append({
            "model": model_label,
            "raw_model": model,
            "storm_id": storm_id or "",
            "layer": layer,
            "region": region,
            "cycle": cycle,
            "age": age_str,
            "stale": stale_str,
            "frames": frames_str,
            "gif_size": gif_size_str,
            "gif_qc": m_info["gif_qc"],
            "val_qc": m_info["val_qc"],
            "xarray_diff": m_info["xarray_diff"],
            "palette": pal,
            "palette_status": pal_status,
            "palette_site": pal_site,
            "is_pilot": is_pilot,
            "preview_png": preview_png,
            "gifs": gifs,
        })
    return rows


def get_projection_facts(regions_cfg: Dict[str, Any], regions_used: List[str]) -> List[Dict[str, str]]:
    facts = []
    for rname in sorted(set(regions_used)):
        r = regions_cfg.get(rname, {})
        proj = r.get("projection", {})
        b = r.get("bounds", {})
        lon_min, lon_max = float(b.get("lon_min", -130.0)), float(b.get("lon_max", -60.0))
        lat_min, lat_max = float(b.get("lat_min", 20.0)), float(b.get("lat_max", 55.0))
        pos_70w = (-70.0 - lon_min) / (lon_max - lon_min) if lon_max > lon_min else 0.0
        facts.append({
            "region": rname,
            "projection": proj.get("type", "unknown"),
            "extent": f"[{lon_min:g}, {lon_max:g}, {lat_min:g}, {lat_max:g}]",
            "pos_70w": f"{pos_70w:.6f}",
        })
    return facts


def print_tables(rows: List[Dict[str, Any]], pilot_rows: List[Dict[str, Any]], proj_facts: List[Dict[str, str]]) -> None:
    headers = ["model", "layer", "region", "cycle", "age", "STALE", "frames", "GIF size", "GIF QC", "Value QC", "palette source", "palette status"]
    keys = ["model", "layer", "region", "cycle", "age", "stale", "frames", "gif_size", "gif_qc", "val_qc", "palette", "palette_status"]
    all_rows = rows + pilot_rows
    widths = [max(len(h), max((len(str(r[k])) for r in all_rows), default=0)) for h, k in zip(headers, keys)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print("\n=== BUILT WEATHER LAYERS (READ-ONLY REPORT) ===")
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        print(fmt.format(*(r[k] for k in keys)))
    print(sep)

    if pilot_rows:
        print("\n=== HAFS PILOT LAYERS (Pilot — data/review/hafs_pilot/) ===")
        print(sep)
        print(fmt.format(*headers))
        print(sep)
        for r in pilot_rows:
            print(fmt.format(*(r[k] for k in keys)))
        print(sep)

    print("\n=== PROJECTION FACTS ===")
    for pf in proj_facts:
        print(f"- {pf['region']}: projection={pf['projection']}, extent={pf['extent']}, "
              f"70W_position={pf['pos_70w']} of map width")
    print()


def _render_cards_and_rows(rows: List[Dict[str, Any]], dest: Path) -> Tuple[str, str]:
    table_rows_list: List[str] = []
    cards: List[str] = []
    for r in rows:
        pal_badge = (
            '<span class="badge-pending">Colours pending reference check</span>'
            if r.get("palette_status") != "VERIFIED"
            else '<span class="badge-ok">Verified</span>'
        )
        pilot_badge = '<span class="badge-pilot">Pilot</span>' if r.get("is_pilot") else ""
        table_rows_list.append(
            f"<tr><td>{html.escape(r['model'])} {pilot_badge}</td><td><code>{html.escape(r['layer'])}</code></td>"
            f"<td>{html.escape(r['region'])}</td><td>{html.escape(r['cycle'])}</td>"
            f"<td>{html.escape(r['age'])}</td><td>{html.escape(r['stale'])}</td>"
            f"<td>{html.escape(r['frames'])}</td><td>{html.escape(r['gif_size'])}</td>"
            f"<td>{html.escape(r['gif_qc'])}</td><td>{html.escape(r['val_qc'])}</td>"
            f"<td><code>{html.escape(r['palette'])}</code> {pal_badge}</td></tr>"
        )

        rel_png = os.path.relpath(r["preview_png"], dest.parent)
        gifs: List[Path] = r["gifs"]
        if len(gifs) == 1:
            g = gifs[0]
            gif_links = f'<a class="btn" href="{html.escape(os.path.relpath(g, dest.parent))}" target="_blank">GIF ({html.escape(r["gif_size"])})</a>'
        elif len(gifs) > 1:
            chips = []
            for g in gifs:
                seg_label = g.stem.replace(f"{r['layer']}_", "")
                mb = g.stat().st_size / 1048576.0
                chips.append(
                    f'<a class="btn btn-sm" href="{html.escape(os.path.relpath(g, dest.parent))}" '
                    f'target="_blank">{html.escape(seg_label)} ({mb:.1f} MB)</a>'
                )
            gif_links = " ".join(chips)
        else:
            gif_links = '<span class="muted">Single frame (no GIF)</span>'

        stale_badge = f'<span class="badge-warn">STALE ({html.escape(r["age"])})</span>' if r["stale"] == "YES" else f'<span class="badge-ok">{html.escape(r["age"])}</span>'
        cards.append(f"""
        <div class="card">
          <div class="card-head">
            <div><strong>{html.escape(r['layer'])}</strong> {pilot_badge} <span class="badge">{html.escape(r['model'].upper())} · {html.escape(r['cycle'])}</span> {stale_badge} {pal_badge}</div>
            <div class="gif-links">{gif_links}</div>
          </div>
          <a href="{html.escape(rel_png)}" target="_blank"><img src="{html.escape(rel_png)}" alt="{html.escape(r['layer'])}" loading="lazy"/></a>
          <div class="meta">
            Frames: <strong>{html.escape(r['frames'])}</strong> |
            GIF QC: <strong>{html.escape(r['gif_qc'])}</strong> |
            Value QC: <strong>{html.escape(r['val_qc'])}</strong> |
            Palette: <code>{html.escape(r['palette'])}</code> ({html.escape(r.get('palette_site', 'n/a'))})
          </div>
        </div>""")
    return "".join(table_rows_list), "".join(cards)


def write_demo_html(
    rows: List[Dict[str, Any]],
    pilot_rows: List[Dict[str, Any]],
    proj_facts: List[Dict[str, str]],
    dest: Path,
) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    proj_html = "".join(
        f"<li><strong>{html.escape(pf['region'])}</strong>: {html.escape(pf['projection'])} | "
        f"Extent: <code>{html.escape(pf['extent'])}</code> | "
        f"70°W position: <code>{html.escape(pf['pos_70w'])}</code> of map width</li>"
        for pf in proj_facts
    )
    table_rows_html, cards_html = _render_cards_and_rows(rows, dest)
    pilot_table_html, pilot_cards_html = _render_cards_and_rows(pilot_rows, dest)

    pilot_section = ""
    if pilot_rows:
        pilot_section = f"""
  <div class="box">
    <h2>HAFS Pilot (<code>hafsa</code> &amp; <code>hafsb</code> — Pilot)</h2>
    <div class="sub">Isolated review outputs from <code>data/review/hafsa/&lt;storm&gt;/...</code>, <code>data/review/hafsb/&lt;storm&gt;/...</code>, and <code>data/review/hafs_pilot/</code> (not promoted to production <code>data/output/</code>).</div>
    <table>
      <thead><tr><th>Model</th><th>Layer</th><th>Region</th><th>Cycle</th><th>Age</th><th>STALE</th><th>Frames</th><th>GIF Size</th><th>GIF QC</th><th>Value QC</th><th>Palette Source</th></tr></thead>
      <tbody>{pilot_table_html}</tbody>
    </table>
  </div>
  <div class="grid">{pilot_cards_html}</div>"""

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Spartan Weather — Built Layers Demo Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #f6f8fa; color: #1f2328; }}
  h1 {{ margin-bottom: 6px; }}
  .sub {{ color: #57606a; margin-bottom: 18px; }}
  .box {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; padding: 16px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #eaeef2; padding: 8px 10px; text-align: left; }}
  th {{ background: #f6f8fa; font-weight: 600; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px; margin-bottom: 24px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 8px; overflow: hidden; }}
  .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; padding: 10px 14px; background: #f6f8fa; border-bottom: 1px solid #eaeef2; }}
  .gif-links {{ display: flex; flex-wrap: wrap; gap: 4px; }}
  .card img {{ width: 100%; height: auto; display: block; }}
  .meta {{ padding: 10px 14px; font-size: 12px; color: #57606a; border-top: 1px solid #eaeef2; }}
  .badge {{ background: #ddf4ff; color: #0969da; padding: 2px 7px; border-radius: 12px; font-size: 11px; margin-left: 6px; }}
  .badge-ok {{ background: #dafbe1; color: #1a7f37; padding: 2px 7px; border-radius: 12px; font-size: 11px; margin-left: 4px; }}
  .badge-warn {{ background: #ffebe9; color: #cf222e; padding: 2px 7px; border-radius: 12px; font-size: 11px; margin-left: 4px; }}
  .badge-pending {{ background: #fff8c5; color: #9a6700; padding: 2px 7px; border-radius: 12px; font-size: 11px; margin-left: 4px; font-weight: 600; }}
  .badge-pilot {{ background: #fbefff; color: #8250df; padding: 2px 7px; border-radius: 12px; font-size: 11px; margin-left: 4px; font-weight: 600; }}
  .btn {{ background: #0969da; color: #fff; text-decoration: none; padding: 4px 10px; border-radius: 6px; font-size: 12px; }}
  .btn-sm {{ padding: 2px 7px; font-size: 11px; }}
  .muted {{ color: #8c959f; font-size: 12px; }}
</style>
</head>
<body>
  <h1>Spartan Weather — Verified Forecast Layers ({len(rows)} Built)</h1>
  <div class="sub">Read-only report driven by latest.json pointers, run manifest.json QC records, and config/palette_sources.yaml.</div>
  <div class="box">
    <h3>Projection Facts</h3>
    <ul>{proj_html}</ul>
    <table>
      <thead><tr><th>Model</th><th>Layer</th><th>Region</th><th>Cycle</th><th>Age</th><th>STALE</th><th>Frames</th><th>GIF Size</th><th>GIF QC</th><th>Value QC</th><th>Palette Source</th></tr></thead>
      <tbody>{table_rows_html}</tbody>
    </table>
  </div>
  <div class="grid">{cards_html}</div>{pilot_section}
</body>
</html>"""
    dest.write_text(doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read-only demo report for built weather layers.")
    parser.add_argument("--no-open", action="store_true", help="Do not open demo.html in the browser.")
    args = parser.parse_args()

    regions_cfg, palettes_cfg, models_cfg, pal_sources_cfg = load_configs()
    rows = scan_built_layers(palettes_cfg, models_cfg, pal_sources_cfg, root_dir=OUTPUT_ROOT, is_pilot=False)
    # Scan new per-storm review layout (data/review/hafsa/<storm>/..., hafsb/<storm>/...) + legacy hafs_pilot fallback
    storm_pilot_rows: List[Dict[str, Any]] = []
    for m_dir_name in ("hafsa", "hafsb"):
        mdir = REVIEW_DIR / m_dir_name
        if mdir.is_dir():
            for st_dir in sorted(d for d in mdir.iterdir() if d.is_dir()):
                for r_dir in sorted(st_dir.glob("*/*")):
                    if not (r_dir / "single").is_dir():
                        continue
                    # Reuse scan_built_layers on parent REVIEW_DIR with per_storm=True filtered to m_dir_name
    storm_pilot_rows = [
        r for r in scan_built_layers(palettes_cfg, models_cfg, pal_sources_cfg, root_dir=REVIEW_DIR, is_pilot=True, per_storm=True)
        if r.get("raw_model") in ("hafsa", "hafsb")
    ]
    legacy_pilot_rows = scan_built_layers(palettes_cfg, models_cfg, pal_sources_cfg, root_dir=HAFS_PILOT_ROOT, is_pilot=True)
    seen_pilot = {(r.get("raw_model"), r["layer"]) for r in storm_pilot_rows}
    pilot_rows = storm_pilot_rows + [r for r in legacy_pilot_rows if (r.get("raw_model"), r["layer"]) not in seen_pilot]
    proj_facts = get_projection_facts(regions_cfg, [r["region"] for r in rows + pilot_rows])

    print_tables(rows, pilot_rows, proj_facts)
    demo_html = REVIEW_DIR / "demo.html"
    write_demo_html(rows, pilot_rows, proj_facts, demo_html)
    print(f"Wrote {demo_html}")

    if not args.no_open and sys.platform == "darwin":
        subprocess.run(["open", str(demo_html)], check=False)


if __name__ == "__main__":
    main()
