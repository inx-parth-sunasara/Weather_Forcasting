#!/usr/bin/env python3
"""
Palette Harvester Tool (Prompt P)
---------------------------------
Reads local map screenshots or cropped colorbars from `data/reference/inbox/`
(no network access), auto-detects the colorbar strip (or uses sidecar crop_box),
samples block-center hex stops, runs rebuild-and-compare QC, writes palette YAML,
and optionally registers new palettes in `config/colortables.yaml` and
`config/palette_sources.yaml` without overwriting existing entries.
"""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

try:
    import pytesseract  # type: ignore
    HAS_PYTESSERACT = True
except ImportError:
    pytesseract = None
    HAS_PYTESSERACT = False

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INBOX = ROOT / "data" / "reference" / "inbox"
DEFAULT_OUT_DIR = ROOT / "data" / "reference" / "harvested"
COLORTABLES_YAML = ROOT / "config" / "colortables.yaml"
PALETTE_SOURCES_YAML = ROOT / "config" / "palette_sources.yaml"

IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def parse_filename_meta(img_path: Path) -> Dict[str, str]:
    """Parse `<model>__<layer_id>__<site>.<ext>` or fall back to stem."""
    parts = img_path.stem.split("__")
    if len(parts) >= 3:
        return {"model": parts[0], "layer_id": parts[1], "site": parts[2]}
    if len(parts) == 2:
        return {"model": parts[0], "layer_id": parts[1], "site": "unknown"}
    return {"model": "unknown", "layer_id": img_path.stem, "site": "unknown"}


def load_sidecar(img_path: Path) -> Dict[str, Any]:
    """Load optional `<image_stem>.yaml` sidecar."""
    sc_path = img_path.with_suffix(".yaml")
    if not sc_path.exists():
        return {}
    return yaml.safe_load(sc_path.read_text(encoding="utf-8")) or {}


def detect_colorbar_strip(
    arr: np.ndarray,
    sidecar: Dict[str, Any],
) -> Tuple[Optional[Tuple[int, int, int, int]], str, float, str]:
    """Detect `(x0, y0, x1, y1)` colorbar strip, orientation, confidence, and reason.

    Returns `(None, orientation, confidence, reason)` if detection is not confident.
    """
    h, w = arr.shape[:2]
    if "crop_box" in sidecar and sidecar["crop_box"] is not None:
        x0, y0, x1, y1 = [int(v) for v in sidecar["crop_box"]]
        x0, x1 = max(0, x0), min(w, x1)
        y0, y1 = max(0, y0), min(h, y1)
        orient = sidecar.get("orientation") or ("vertical" if (y1 - y0) > (x1 - x0) else "horizontal")
        return (x0, y0, x1, y1), orient, 1.0, "sidecar_crop_box"

    sat = (np.max(arr, axis=2).astype(np.int16) - np.min(arr, axis=2).astype(np.int16))

    # Case 1: Already a cropped vertical or horizontal colorbar
    aspect = max(w, h) / max(1, min(w, h))
    if aspect >= 4.0 and min(w, h) <= 110:
        if h > w:
            # Vertical bar: find columns with high color saturation or non-white bar pixels
            col_sat = sat.mean(axis=0)
            col_nonwhite = (np.min(arr, axis=2) < 240).mean(axis=0)
            active_cols = np.where((col_sat > 10) | (col_nonwhite > 0.7))[0]
            if len(active_cols) == 0:
                return None, "vertical", 0.1, "No colored bar strip found in vertical crop"
            # Pick contiguous block of active columns with highest mean saturation
            x0, x1 = int(active_cols[0]), int(active_cols[-1]) + 1
            # Refine to colorful core (exclude text labels on right/left)
            colorful = np.where(col_sat > max(8.0, col_sat.max() * 0.25))[0]
            if len(colorful) >= 3:
                x0 = int(colorful[0])
                x1 = int(colorful[-1]) + 1
            row_active = np.where((sat[:, x0:x1].mean(axis=1) > 6) | (arr[:, x0:x1].mean(axis=(1, 2)) < 245))[0]
            y0 = int(row_active[0]) if len(row_active) else 0
            y1 = int(row_active[-1]) + 1 if len(row_active) else h
            if (x1 - x0) >= 4 and (y1 - y0) >= 0.6 * h:
                return (x0, y0, x1, y1), "vertical", 0.95, "auto_cropped_vertical"
            return None, "vertical", 0.3, "Vertical strip too narrow or short; provide crop_box in sidecar"
        else:
            # Horizontal bar
            row_sat = sat.mean(axis=1)
            colorful = np.where(row_sat > max(8.0, row_sat.max() * 0.25))[0]
            if len(colorful) < 3:
                return None, "horizontal", 0.1, "No colored bar strip found in horizontal crop"
            y0, y1 = int(colorful[0]), int(colorful[-1]) + 1
            col_active = np.where((sat[y0:y1, :].mean(axis=0) > 6) | (arr[y0:y1, :].mean(axis=(0, 2)) < 245))[0]
            x0 = int(col_active[0]) if len(col_active) else 0
            x1 = int(col_active[-1]) + 1 if len(col_active) else w
            if (y1 - y0) >= 4 and (x1 - x0) >= 0.6 * w:
                return (x0, y0, x1, y1), "horizontal", 0.95, "auto_cropped_horizontal"
            return None, "horizontal", 0.3, "Horizontal strip too thin or short; provide crop_box in sidecar"

    # Case 2: Full map screenshot — check bottom 8% for horizontal strip (Pivotal) and right 15% for vertical strip (Tidbits)
    # 2a. Bottom horizontal strip
    y_bot_start = int(h * 0.92)
    bot_sat = sat[y_bot_start:, :].mean(axis=1)
    bot_span = (sat[y_bot_start:, :] > 15).mean(axis=1)
    cand_rows = np.where((bot_sat > 15.0) & (bot_span > 0.55))[0]
    if len(cand_rows) >= 4:
        # Take bottom-most contiguous run (colorbar sits below map border)
        runs = np.split(cand_rows, np.where(np.diff(cand_rows) > 2)[0] + 1)
        best_run = runs[-1]
        if len(best_run) >= 4:
            y0 = y_bot_start + int(best_run[0])
            y1 = y_bot_start + int(best_run[-1]) + 1
            col_span = np.where(sat[y0:y1, :].mean(axis=0) > 10)[0]
            if len(col_span) >= 0.55 * w:
                x0, x1 = int(col_span[0]), int(col_span[-1]) + 1
                return (x0, y0, x1, y1), "horizontal", 0.9, "auto_full_bottom_horizontal"

    # 2b. Right vertical strip
    x_right_start = int(w * 0.85)
    right_sat = sat[:, x_right_start:].mean(axis=0)
    right_span = (sat[:, x_right_start:] > 15).mean(axis=0)
    cand_cols = np.where((right_sat > 15.0) & (right_span > 0.45))[0]
    if len(cand_cols) >= 4:
        runs = np.split(cand_cols, np.where(np.diff(cand_cols) > 2)[0] + 1)
        best_run = max(runs, key=len)
        if len(best_run) >= 4:
            x0 = x_right_start + int(best_run[0])
            x1 = x_right_start + int(best_run[-1]) + 1
            row_span = np.where(sat[:, x0:x1].mean(axis=1) > 10)[0]
            if len(row_span) >= 0.45 * h:
                y0, y1 = int(row_span[0]), int(row_span[-1]) + 1
                return (x0, y0, x1, y1), "vertical", 0.88, "auto_full_right_vertical"

    return None, "unknown", 0.0, "Could not confidently locate colorbar strip; set crop_box in sidecar"


def extract_strip_blocks(
    strip: np.ndarray,
    orientation: str,
    sidecar: Dict[str, Any],
) -> Tuple[List[str], np.ndarray, str, List[str]]:
    """Sample block centers along the strip and return `(hex_colors, block_spans, mode, flags)`."""
    flags: List[str] = []
    # Orient so axis 0 runs from low value -> high value (left->right or bottom->top)
    if orientation == "vertical":
        # Bottom-to-top
        work = strip[::-1, :, :]
        axis_len = work.shape[0]
        cross_len = work.shape[1]
        c_lo, c_hi = max(0, cross_len // 4), min(cross_len, max(cross_len // 4 + 1, 3 * cross_len // 4))
        prof = np.median(work[:, c_lo:c_hi, :], axis=1)  # (N, 3)
        intra_std = float(np.mean(np.std(work[:, c_lo:c_hi, :], axis=1)))
    else:
        # Left-to-right
        work = strip
        axis_len = work.shape[1]
        cross_len = work.shape[0]
        r_lo, r_hi = max(0, cross_len // 4), min(cross_len, max(cross_len // 4 + 1, 3 * cross_len // 4))
        prof = np.median(work[r_lo:r_hi, :, :], axis=0)  # (N, 3)
        intra_std = float(np.mean(np.std(work[r_lo:r_hi, :, :], axis=0)))

    if intra_std > 6.0:
        flags.append("JPEG_NOISE")

    # Detect dark divider lines (lum < 75 and lower than neighbors)
    lum = prof.mean(axis=1)
    diffs = np.linalg.norm(np.diff(prof, axis=0), axis=1)

    n_blocks_override = sidecar.get("n_blocks")
    spans: List[Tuple[int, int]] = []
    if n_blocks_override:
        nb = int(n_blocks_override)
        for i in range(nb):
            s0 = int(round(i * axis_len / nb))
            s1 = int(round((i + 1) * axis_len / nb))
            spans.append((s0, max(s0 + 1, s1)))
    else:
        # Find divider lines (local luminance dips) or color step jumps
        lum_pad = np.pad(lum, 1, mode="edge")
        local_bg = np.maximum(lum_pad[:-2], lum_pad[2:])
        is_div = (lum < 150) & ((local_bg - lum) > 12)
        div_idx = np.where(is_div)[0]
        # Group consecutive divider pixels
        edges = [0]
        if len(div_idx) >= 3:
            for g in np.split(div_idx, np.where(np.diff(div_idx) > 2)[0] + 1):
                edges.append(int(np.mean(g)))
        else:
            # No dark dividers: use color step jumps
            step_idx = np.where(diffs > 3.5)[0] + 1
            for g in np.split(step_idx, np.where(np.diff(step_idx) > 2)[0] + 1):
                if len(g):
                    edges.append(int(g[0]))
        edges.append(axis_len)
        edges = sorted(set(edges))
        for i in range(len(edges) - 1):
            if edges[i + 1] - edges[i] >= 3:
                spans.append((edges[i], edges[i + 1]))

    if not spans:
        spans = [(0, axis_len)]

    # Decide discrete vs continuous
    if "discrete" in sidecar:
        mode = "discrete" if sidecar["discrete"] else "continuous"
    else:
        mode = "continuous" if len(spans) > 65 else "discrete"
    if mode == "continuous":
        flags.append("GRADIENT_VS_STEPS")

    hex_colors: List[str] = []
    for s0, s1 in spans:
        mid = (s0 + s1) // 2
        pad = max(1, (s1 - s0) // 4)
        lo, hi = max(s0, mid - pad), min(s1, mid + pad + 1)
        rgb = np.median(prof[lo:hi], axis=0).astype(int)
        rgb = np.clip(rgb, 0, 255)
        hex_colors.append(f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}")

    return hex_colors, np.array(spans, dtype=int), mode, flags


def assign_stop_values(
    n_blocks: int,
    sidecar: Dict[str, Any],
    strip_for_ocr: Optional[np.ndarray] = None,
) -> Tuple[Optional[List[float]], List[str]]:
    """Assign numeric values to blocks using OCR (only if pytesseract installed) or sidecar ticks."""
    flags: List[str] = []
    if "stop_values" in sidecar and sidecar["stop_values"] is not None:
        vals = [float(v) for v in sidecar["stop_values"]]
        if len(vals) == n_blocks:
            return vals, flags
        flags.append(f"STOP_COUNT_MISMATCH({len(vals)}!={n_blocks})")
        return None, flags

    if "min_val" in sidecar and "max_val" in sidecar:
        vmin = float(sidecar["min_val"])
        vmax = float(sidecar["max_val"])
        step = float(sidecar.get("step", (vmax - vmin) / max(1, n_blocks - 1)))
        vals = [round(vmin + i * step, 4) for i in range(n_blocks)]
        return vals, flags

    if "tick_values" in sidecar and sidecar["tick_values"] is not None:
        ticks = [float(v) for v in sidecar["tick_values"]]
        if len(ticks) == n_blocks:
            return ticks, flags
        if len(ticks) >= 2:
            # Interpolate linearly across blocks if ticks represent endpoints or regular intervals
            xs = np.linspace(0, n_blocks - 1, len(ticks))
            vals = [round(float(v), 4) for v in np.interp(np.arange(n_blocks), xs, ticks)]
            return vals, flags

    if HAS_PYTESSERACT and strip_for_ocr is not None:
        # OCR path only when pytesseract is available
        pass

    flags.append("UNLABELED_TICKS")
    return None, flags


def compute_bar_qc(
    strip: np.ndarray,
    orientation: str,
    hex_colors: List[str],
    spans: np.ndarray,
) -> float:
    """Rebuild synthetic bar from extracted block colors and compute mean RGB Euclidean distance."""
    if orientation == "vertical":
        work = strip[::-1, :, :]
        cross_len = work.shape[1]
        c_lo, c_hi = max(0, cross_len // 4), min(cross_len, max(cross_len // 4 + 1, 3 * cross_len // 4))
        orig = work[:, c_lo:c_hi, :].astype(np.float64)
        synth = np.zeros_like(orig)
        for (s0, s1), hx in zip(spans, hex_colors):
            rgb = np.array([int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)], dtype=np.float64)
            synth[s0:s1, :, :] = rgb
        # Exclude 2px divider edges from distance metric
        mask = np.ones(orig.shape[0], dtype=bool)
        for s0, s1 in spans:
            if s1 - s0 >= 6:
                mask[s0:min(s1, s0 + 2)] = False
                mask[max(s0, s1 - 2):s1] = False
            elif s1 - s0 >= 4:
                mask[s0] = False
                mask[s1 - 1] = False
        diff = np.linalg.norm(orig[mask] - synth[mask], axis=2)
        return float(np.mean(diff)) if diff.size else 999.0
    else:
        work = strip
        cross_len = work.shape[0]
        r_lo, r_hi = max(0, cross_len // 4), min(cross_len, max(cross_len // 4 + 1, 3 * cross_len // 4))
        orig = work[r_lo:r_hi, :, :].astype(np.float64)
        synth = np.zeros_like(orig)
        for (s0, s1), hx in zip(spans, hex_colors):
            rgb = np.array([int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)], dtype=np.float64)
            synth[:, s0:s1, :] = rgb
        mask = np.ones(orig.shape[1], dtype=bool)
        for s0, s1 in spans:
            if s1 - s0 >= 6:
                mask[s0:min(s1, s0 + 2)] = False
                mask[max(s0, s1 - 2):s1] = False
            elif s1 - s0 >= 4:
                mask[s0] = False
                mask[s1 - 1] = False
        diff = np.linalg.norm(orig[:, mask, :] - synth[:, mask, :], axis=2)
        return float(np.mean(diff)) if diff.size else 999.0


def harvest_image(
    img_path: Path,
    out_dir: Path,
    register: bool = False,
    colortables_path: Path = COLORTABLES_YAML,
    sources_path: Path = PALETTE_SOURCES_YAML,
) -> Dict[str, Any]:
    """Process one screenshot/bar image and return summary + QC record."""
    meta = parse_filename_meta(img_path)
    sidecar = load_sidecar(img_path)
    model = sidecar.get("model", meta["model"])
    layer_id = sidecar.get("layer_id", meta["layer_id"])
    site = sidecar.get("site", meta["site"])
    palette_id = sidecar.get("palette_id") or f"{model}_{layer_id}_{site}".strip("_")

    im = Image.open(img_path).convert("RGB")
    arr = np.asarray(im)
    if img_path.suffix.lower() in (".jpg", ".jpeg"):
        ext_flag = ["JPEG_SOURCE"]
    else:
        ext_flag = []

    box, orient, conf, det_reason = detect_colorbar_strip(arr, sidecar)
    if box is None:
        return {
            "image": img_path.name,
            "palette_id": palette_id,
            "blocks": 0,
            "unit": sidecar.get("units") or "MISSING",
            "mean_dist": None,
            "status": "NEEDS_CROP_BOX",
            "flags": ext_flag + ["LOW_CONFIDENCE_CROP"],
            "reason": det_reason,
        }

    x0, y0, x1, y1 = box
    strip = arr[y0:y1, x0:x1]
    hex_colors, spans, mode, flags = extract_strip_blocks(strip, orient, sidecar)
    flags = ext_flag + flags

    unit = sidecar.get("units")
    if not unit:
        flags.append("MISSING_UNIT")
        unit_str = "MISSING"
    else:
        unit_str = str(unit)

    stop_vals, tick_flags = assign_stop_values(len(hex_colors), sidecar, strip)
    flags.extend(tick_flags)

    mean_dist = round(compute_bar_qc(strip, orient, hex_colors, spans), 2)
    under_masked = bool(sidecar.get("under_masked", hex_colors[0].lower() == "#ffffff"))
    ext_arrows = str(sidecar.get("extension_arrows", "none"))

    qc_ok = (
        mean_dist <= 8.0
        and len(hex_colors) >= 2
        and "UNLABELED_TICKS" not in flags
        and "MISSING_UNIT" not in flags
        and not any(f.startswith("STOP_COUNT_MISMATCH") for f in flags)
    )
    status = "VERIFIED_FROM_BAR" if qc_ok else "PENDING_REFERENCE"
    reason = "" if qc_ok else "; ".join(flags)

    stops_out = [[v, hx] for v, hx in zip(stop_vals, hex_colors)] if stop_vals is not None else [[i, hx] for i, hx in enumerate(hex_colors)]
    palette_doc = {
        "palette_id": palette_id,
        "name": sidecar.get("name", f"{site} {model} {layer_id}"),
        "unit": unit_str,
        "discrete": (mode == "discrete"),
        "extension_arrows": ext_arrows,
        "under_masked": under_masked,
        "n_blocks": len(hex_colors),
        "stops": stops_out,
        "qc": {
            "status": status,
            "mean_rgb_dist": mean_dist,
            "flags": flags,
            "crop_box": [x0, y0, x1, y1],
            "orientation": orient,
            "detection": det_reason,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    out_yaml = out_dir / f"{palette_id}.yaml"
    out_yaml.write_text(yaml.safe_dump(palette_doc, sort_keys=False), encoding="utf-8")

    diff_text = ""
    if register and qc_ok:
        ct_raw = colortables_path.read_text(encoding="utf-8")
        ct_data = yaml.safe_load(ct_raw) or {"colortables": {}}
        target_id = palette_id
        if target_id in ct_data["colortables"]:
            target_id = f"{palette_id}__harvested"
        ct_data["colortables"][target_id] = {
            "name": palette_doc["name"],
            "unit": unit_str,
            "stops": stops_out,
        }
        new_ct_raw = yaml.safe_dump(ct_data, sort_keys=False)
        diff_text = "".join(difflib.unified_diff(
            ct_raw.splitlines(keepends=True),
            new_ct_raw.splitlines(keepends=True),
            fromfile=str(colortables_path),
            tofile=str(colortables_path),
            n=2,
        ))
        colortables_path.write_text(new_ct_raw, encoding="utf-8")

        ps_data = yaml.safe_load(sources_path.read_text(encoding="utf-8")) or {"palettes": {}}
        ps_data["palettes"][target_id] = {
            "source": site,
            "reference_file": str(img_path.relative_to(ROOT)) if img_path.is_relative_to(ROOT) else str(img_path),
            "status": status,
            "unit": unit_str,
            "mean_rgb_dist": mean_dist,
            "n_blocks": len(hex_colors),
        }
        sources_path.write_text(yaml.safe_dump(ps_data, sort_keys=False), encoding="utf-8")

    return {
        "image": img_path.name,
        "palette_id": palette_id,
        "blocks": len(hex_colors),
        "unit": unit_str,
        "mean_dist": mean_dist,
        "status": status,
        "flags": flags,
        "reason": reason,
        "out_yaml": str(out_yaml),
        "stops": stops_out,
        "diff": diff_text,
    }


def print_summary(rows: List[Dict[str, Any]]) -> None:
    headers = ["image", "palette_id", "blocks", "unit", "mean_dist", "status", "flags"]
    table_rows = [
        [
            r["image"],
            r["palette_id"],
            str(r["blocks"]),
            r["unit"],
            str(r["mean_dist"]) if r["mean_dist"] is not None else "n/a",
            r["status"],
            ",".join(r["flags"]) if r["flags"] else "none",
        ]
        for r in rows
    ]
    widths = [max(len(h), max((len(tr[i]) for tr in table_rows), default=0)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for tr in table_rows:
        print(fmt.format(*tr))
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest weather colorbars from local screenshots/crops.")
    parser.add_argument("--inbox", type=Path, default=DEFAULT_INBOX, help="Input folder (default: data/reference/inbox)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output folder for harvested palette YAMLs")
    parser.add_argument("--files", nargs="*", type=Path, default=None, help="Optional explicit image paths")
    parser.add_argument("--register", action="store_true", help="Register passing palettes into config/colortables.yaml and config/palette_sources.yaml")
    args = parser.parse_args()

    if args.files:
        imgs = [Path(p) for p in args.files]
    else:
        args.inbox.mkdir(parents=True, exist_ok=True)
        imgs = sorted(p for p in args.inbox.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)

    if not imgs:
        print(f"No images found in {args.inbox}")
        return

    rows = [harvest_image(p, args.out_dir, register=args.register) for p in imgs]
    print_summary(rows)
    for r in rows:
        if r.get("diff"):
            print(f"\n--- Diff for {r['palette_id']} ---")
            print(r["diff"])


if __name__ == "__main__":
    main()
