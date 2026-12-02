#!/usr/bin/env python3
"""Ingest color-bar images from data/reference/inbox/ into colortables.yaml + palette_sources.yaml.

Usage:
  python tools/bar_to_colortable.py --self-test
  python tools/bar_to_colortable.py --check-inbox
  python tools/bar_to_colortable.py --image data/reference/inbox/<model>__<family>__weathermodels.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
COLORTABLES_PATH = REPO_ROOT / "config" / "colortables.yaml"
PALETTE_SOURCES_PATH = REPO_ROOT / "config" / "palette_sources.yaml"
INBOX_DIR = REPO_ROOT / "data" / "reference" / "inbox"
APPROVAL_DIR = REPO_ROOT / "data" / "reference" / "client_approval"
PALETTE_SHEET_PATH = REPO_ROOT / "docs" / "palette_request_sheet.csv"


def _rgb_to_hex(rgb: np.ndarray) -> str:
    r, g, b = [int(np.clip(round(float(c)), 0, 255)) for c in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


def _hex_to_rgb(hx: str) -> np.ndarray:
    h = hx.lstrip("#")
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def detect_bar_mode_and_strip(
    img_rgb: np.ndarray, site: Optional[str] = None
) -> Tuple[str, str, Tuple[int, int, int, int]]:
    """Detect orientation ('vertical'|'horizontal'), mode ('boxes'|'gradient'), and strip bbox (y0,y1,x0,x1)."""
    h, w, _ = img_rgb.shape
    orientation = "vertical" if h >= w else "horizontal"
    if site == "weathermodels":
        y0, y1, x0, x1 = min(11, h - 1), min(16, h), min(18, w - 1), max(19, w - 18)
        strip = img_rgb[y0:y1, x0:x1, :].mean(axis=0)
    elif site == "pivotal":
        y0, y1, x0, x1 = min(22, h - 1), min(27, h), min(2, w - 1), max(3, w - 2)
        strip = img_rgb[y0:y1, x0:x1, :].mean(axis=0)
    elif site == "tidbits":
        hs1 = float(img_rgb[min(10, h - 1):max(11, h - 13), min(10, w - 1):min(15, w), :].astype(np.float64).std(axis=1).mean())
        hs2 = float(img_rgb[min(10, h - 1):max(11, h - 13), min(18, w - 1):min(23, w), :].astype(np.float64).std(axis=1).mean())
        if hs1 > 10.0 and hs2 < 5.0:
            y0, y1, x0, x1 = min(10, h - 1), max(11, h - 13), min(18, w - 1), min(23, w)
        else:
            y0, y1, x0, x1 = min(2, h - 1), max(3, h - 10), min(10, w - 1), min(15, w)
        strip = img_rgb[y0:y1, x0:x1, :].mean(axis=1)
    elif orientation == "vertical":
        # Find columns with highest color saturation/variance (exclude white/gray text margin)
        col_std = img_rgb.astype(np.float64).std(axis=(0, 2))
        active_cols = np.where(col_std > 12.0)[0]
        if len(active_cols) == 0:
            x0, x1 = max(0, w // 4 - 4), min(w, w // 4 + 4)
        else:
            x0 = int(active_cols[0])
            x1 = x0
            while x1 + 1 < w and col_std[x1 + 1] > 12.0 and (x1 - x0) < w // 2:
                x1 += 1
            x0 = min(x0 + 2, x1)
            x1 = max(x0 + 1, x1 - 1)
        strip = img_rgb[:, x0:x1, :].mean(axis=1)
        y0, y1 = 0, h
    else:
        row_std = img_rgb.astype(np.float64).std(axis=(1, 2))
        active_rows = np.where(row_std > 12.0)[0]
        if len(active_rows) == 0:
            y0, y1 = max(0, h // 4 - 4), min(h, h // 4 + 4)
        else:
            y0 = int(active_rows[0])
            y1 = y0
            while y1 + 1 < h and row_std[y1 + 1] > 12.0 and (y1 - y0) < h // 2:
                y1 += 1
            y0 = min(y0 + 2, y1)
            y1 = max(y0 + 1, y1 - 1)
        strip = img_rgb[y0:y1, :, :].mean(axis=0)
        x0, x1 = 0, w

    diffs = np.linalg.norm(np.diff(strip, axis=0), axis=1)
    flat_frac = float(np.mean(diffs < 2.5))
    mode = "boxes" if flat_frac >= 0.45 else "gradient"
    return orientation, mode, (y0, y1, x0, x1)


def sample_boxes_median_5x5(
    img_rgb: np.ndarray,
    orientation: str,
    bbox: Tuple[int, int, int, int],
    total_boxes: int,
    skip_under_white: bool = False,
) -> List[str]:
    """Sample median RGB of the central 5x5 pixels of each box (ordered low -> high)."""
    y0, y1, x0, x1 = bbox
    h, w, _ = img_rgb.shape
    hexes: List[str] = []
    if orientation == "vertical":
        xc = (x0 + x1) // 2
        box_h = (y1 - y0) / float(total_boxes)
        # Vertical bars on Tidbits/weathermodels run high (top) -> low (bottom)
        for i in range(total_boxes - 1, -1, -1):
            yc = int(round(y0 + (i + 0.5) * box_h))
            p_y0, p_y1 = max(0, yc - 2), min(h, yc + 3)
            p_x0, p_x1 = max(0, xc - 2), min(w, xc + 3)
            med = np.median(img_rgb[p_y0:p_y1, p_x0:p_x1].reshape(-1, 3), axis=0)
            hexes.append(_rgb_to_hex(med))
    else:
        yc = (y0 + y1) // 2
        box_w = (x1 - x0) / float(total_boxes)
        for i in range(total_boxes):
            xc = int(round(x0 + (i + 0.5) * box_w))
            p_y0, p_y1 = max(0, yc - 2), min(h, yc + 3)
            p_x0, p_x1 = max(0, xc - 2), min(w, xc + 3)
            med = np.median(img_rgb[p_y0:p_y1, p_x0:p_x1].reshape(-1, 3), axis=0)
            hexes.append(_rgb_to_hex(med))

    if skip_under_white and hexes:
        # Drop lowest box if it is the under-range white box
        if np.all(_hex_to_rgb(hexes[0]) >= 245):
            hexes = hexes[1:]
    return hexes


def build_stops_from_sidecar(
    hexes: List[str], sidecar: Dict[str, Any]
) -> Tuple[List[List[Any]], float]:
    """Validate tick spacing vs box count (never linearly interpolate mismatched counts) and build stops."""
    unread = sidecar.get("unread_ticks") or []
    if unread:
        raise ValueError(f"UNREAD ticks in sidecar: {unread}. Cannot ingest until labels are readable.")

    ticks = sidecar.get("tick_values")
    if not isinstance(ticks, list) or len(ticks) < 2:
        raise ValueError("Sidecar must define 'tick_values' with at least 2 numeric values.")
    for t in ticks:
        if isinstance(t, str) and t.strip().upper() == "UNREAD":
            raise ValueError("Tick value marked UNREAD; stopping this family.")

    num_boxes = int(sidecar["num_boxes"])
    bins_between = sidecar["bins_between_ticks"]
    if isinstance(bins_between, int):
        bins_list = [bins_between] * (len(ticks) - 1)
    elif isinstance(bins_between, list):
        if len(bins_between) != len(ticks) - 1:
            raise ValueError(
                f"Inconsistent sidecar: len(bins_between_ticks)={len(bins_between)} "
                f"!= len(tick_values)-1={len(ticks) - 1}"
            )
        bins_list = [int(b) for b in bins_between]
    else:
        raise ValueError("Sidecar 'bins_between_ticks' must be an int or list of ints.")

    expected_boxes = sum(bins_list)
    if expected_boxes != num_boxes:
        raise ValueError(
            f"Inconsistent box count vs tick spacing: sum(bins_between_ticks)={expected_boxes} != num_boxes={num_boxes}. "
            "Refusing to linearly interpolate."
        )
    if len(hexes) != num_boxes:
        raise ValueError(
            f"Sampled box count ({len(hexes)}) != sidecar num_boxes ({num_boxes}). "
            "Refusing to linearly interpolate."
        )

    stops: List[List[Any]] = []
    idx = 0
    for seg_i, n_bins in enumerate(bins_list):
        t0, t1 = float(ticks[seg_i]), float(ticks[seg_i + 1])
        step = (t1 - t0) / float(n_bins)
        for b in range(n_bins):
            val = t0 + b * step
            val_clean: Any = int(round(val)) if abs(val - round(val)) < 1e-6 else round(val, 4)
            stops.append([val_clean, hexes[idx]])
            idx += 1

    vmax = float(ticks[-1])
    vmax_clean: Any = int(round(vmax)) if abs(vmax - round(vmax)) < 1e-6 else round(vmax, 4)
    return stops, vmax_clean


def synthetic_ramp_test(stops: List[List[Any]], vmax: float) -> Tuple[float, float]:
    """Render a synthetic ramp across all stop midpoints via searchsorted LUT and measure RGB error."""
    edges = np.array([float(s[0]) for s in stops] + [float(vmax)], dtype=np.float64)
    lut = np.array([_hex_to_rgb(s[1]) for s in stops], dtype=np.float64)
    mids = 0.5 * (edges[:-1] + edges[1:])
    idx = np.clip(np.searchsorted(edges[1:], mids, side="right"), 0, len(lut) - 1)
    rendered = lut[idx]
    dists = np.linalg.norm(rendered - lut, axis=1)
    return float(np.mean(dists)), float(np.max(dists))


def ingest_bar(
    image_path: Path,
    sidecar_path: Optional[Path] = None,
    target_name: Optional[str] = None,
    write_configs: bool = True,
    allow_overwrite: bool = False,
) -> Dict[str, Any]:
    """Ingest a single color-bar PNG + sidecar YAML into colortables.yaml and palette_sources.yaml."""
    if sidecar_path is None:
        sidecar_path = image_path.with_suffix(".yaml")
    if not sidecar_path.exists():
        raise FileNotFoundError(f"Missing sidecar YAML: {sidecar_path}")

    parts = image_path.stem.split("__")
    family = parts[1] if len(parts) >= 2 else image_path.stem
    site = parts[2] if len(parts) >= 3 else None

    sidecar = yaml.safe_load(sidecar_path.read_text())
    img_rgb = np.array(Image.open(image_path).convert("RGB"))
    orientation, mode, bbox = detect_bar_mode_and_strip(img_rgb, site=site)

    skip_under_white = bool(sidecar.get("skip_under_white", False))
    total_boxes = int(sidecar["num_boxes"]) + (1 if skip_under_white else 0)
    hexes = sample_boxes_median_5x5(img_rgb, orientation, bbox, total_boxes, skip_under_white=skip_under_white)
    stops, vmax = build_stops_from_sidecar(hexes, sidecar)

    # Print table for review
    print(f"=== Bar Table: {image_path.name} (mode={mode}, orientation={orientation}, boxes={len(stops)}) ===")
    for i, (val, hx) in enumerate(stops):
        hi = stops[i + 1][0] if i + 1 < len(stops) else vmax
        print(f"  [{i:2d}] {hx}  {val} .. {hi} {sidecar.get('units', '')}")

    mean_d, max_d = synthetic_ramp_test(stops, vmax)
    print(f"Synthetic-ramp test: n={len(stops)} mean_rgb_dist={mean_d:.2f} max_rgb_dist={max_d:.2f}")

    # Determine family, site & entry name
    parts = image_path.stem.split("__")
    family = parts[1] if len(parts) >= 2 else image_path.stem
    site = parts[2] if len(parts) >= 3 else "weathermodels"
    ct_name = target_name or f"tmp_{family}"

    under_rule = sidecar.get("under", "first_colour")
    over_rule = sidecar.get("over", "last_colour")

    if write_configs:
        ct_doc = yaml.safe_load(COLORTABLES_PATH.read_text())
        cts = ct_doc.setdefault("colortables", {})
        if ct_name in cts and cts[ct_name] and not allow_overwrite:
            raise ValueError(f"Refusing to overwrite existing non-empty colortable '{ct_name}'.")
        cts[ct_name] = {
            "name": sidecar.get("name", f"Temporary {family}"),
            "unit": str(sidecar["units"]),
            "under": under_rule,
            "over": over_rule,
            "stops": stops,
            "vmax": vmax,
        }
        COLORTABLES_PATH.write_text(yaml.safe_dump(ct_doc, sort_keys=False))

        ps_doc = yaml.safe_load(PALETTE_SOURCES_PATH.read_text())
        pals = ps_doc.setdefault("palettes", {})
        has_approval = APPROVAL_DIR.exists() and any(
            p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"} for p in APPROVAL_DIR.iterdir()
        )
        pals[ct_name] = {
            "status": "TEMPORARY_COPY",
            "site": site,
            "source": site,
            "evidence": {
                "bar_image": image_path.name,
                "sidecar": sidecar_path.name,
                "captured_cycle": sidecar.get("captured_cycle", "unknown"),
                "captured_hour": sidecar.get("captured_hour", "unknown"),
            },
            "client_approval": "EVIDENCE_PRESENT" if has_approval else "PENDING_EVIDENCE",
        }
        PALETTE_SOURCES_PATH.write_text(yaml.safe_dump(ps_doc, sort_keys=False))

    return {
        "name": ct_name,
        "stops": stops,
        "vmax": vmax,
        "mean_dist": mean_d,
        "max_dist": max_d,
    }


def run_self_test() -> None:
    """Self-test on tidbits_hafs_wind_10m_bar.png against existing hafs_wind_kt."""
    bar_path = REPO_ROOT / "data" / "reference" / "tidbits_hafs_wind_10m_bar.png"
    scratch_sidecar = REPO_ROOT / "data" / "reference" / "_selftest_wind_bar.yaml"
    sidecar_data = {
        "name": "Self-test HAFS Wind (kt)",
        "units": "kt",
        "tick_values": [7, 16, 25, 34, 40, 46, 52, 58, 64, 80, 96, 110, 125, 140, 155],
        "num_boxes": 42,
        "bins_between_ticks": [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3],
        "skip_under_white": True,
        "captured_cycle": "20261127_12z",
        "captured_hour": "f012",
    }
    scratch_sidecar.write_text(yaml.safe_dump(sidecar_data, sort_keys=False))
    try:
        res = ingest_bar(bar_path, sidecar_path=scratch_sidecar, target_name="_scratch_hafs_wind", write_configs=False)
        ref = yaml.safe_load(COLORTABLES_PATH.read_text())["colortables"]["hafs_wind_kt"]
        ref_stops = ref["stops"]
        got_stops = res["stops"]
        stop_val_diffs = sum(1 for a, b in zip(got_stops, ref_stops) if float(a[0]) != float(b[0]))
        rgb_dists = [float(np.linalg.norm(_hex_to_rgb(a[1]) - _hex_to_rgb(b[1]))) for a, b in zip(got_stops, ref_stops)]
        print(
            f"\nSelf-test vs hafs_wind_kt: boxes={len(got_stops)}/{len(ref_stops)}, "
            f"stop_value_diffs={stop_val_diffs}, mean_rgb_dist={np.mean(rgb_dists):.2f}, max_rgb_dist={np.max(rgb_dists):.2f}"
        )
    finally:
        if scratch_sidecar.exists():
            scratch_sidecar.unlink()


def check_inbox() -> None:
    """List present and missing inbox files for all NEED_BAR families in palette_request_sheet.csv."""
    inbox_files = {p.name for p in INBOX_DIR.iterdir() if p.is_file() and not p.name.startswith(".")} if INBOX_DIR.exists() else set()
    print(f"Inbox files present ({len(inbox_files)}): {sorted(inbox_files)}")
    if not PALETTE_SHEET_PATH.exists():
        print("Missing palette_request_sheet.csv")
        return
    with PALETTE_SHEET_PATH.open() as f:
        for r in csv.DictReader(f):
            if r["status"] != "NEED_BAR":
                continue
            expected = [x.strip() for x in r["capture_file_expected"].split("/")]
            present = [e for e in expected if e in inbox_files]
            missing = [e for e in expected if e not in inbox_files]
            print(f"  {r['family']:18s} | present={present or 'NONE'} | missing={missing}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest weathermodels.com color bars into colortables.yaml.")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--check-inbox", action="store_true")
    ap.add_argument("--image", type=Path)
    ap.add_argument("--sidecar", type=Path)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.check_inbox:
        check_inbox()
    elif args.image:
        ingest_bar(args.image, sidecar_path=args.sidecar)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
