#!/usr/bin/env python3
"""Compare venv vs Docker output trees for the same model, cycle, and hours."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image


def _collect_tree(root: Path, model: str, cycle: str, hours: Optional[List[int]]) -> Dict[str, Dict[str, Any]]:
    mdir = root / model
    if not mdir.exists():
        return {}
    hour_names = {f"f{h:03d}.png" for h in hours} if hours is not None else None
    out: Dict[str, Dict[str, Any]] = {}
    for ldir in sorted(p for p in mdir.iterdir() if p.is_dir()):
        lid = ldir.name
        pngs: Dict[str, Path] = {}
        sidecars: Dict[str, Path] = {}
        gifs: List[Path] = []
        mp4s: List[Path] = []
        keys: List[str] = []
        for f in sorted(ldir.rglob("*")):
            if not f.is_file():
                continue
            rel = str(f.relative_to(ldir))
            if cycle not in rel and not f.name.endswith(".json"):
                continue
            keys.append(rel)
            if "/single/" in f"/{rel}" and f.suffix.lower() == ".png":
                if hour_names is None or f.name in hour_names:
                    pngs[f.name] = f
            elif "/single/" in f"/{rel}" and f.suffix.lower() == ".json":
                sidecars[f.stem] = f
            elif "/gif/" in f"/{rel}" and f.suffix.lower() == ".gif":
                gifs.append(f)
            elif "/video/" in f"/{rel}" and f.suffix.lower() == ".mp4":
                mp4s.append(f)
        out[lid] = {
            "keys": keys,
            "pngs": pngs,
            "sidecars": sidecars,
            "gifs": gifs,
            "mp4s": mp4s,
        }
    return out


def _pixel_diff(p1: Path, p2: Path) -> Tuple[float, float, float]:
    a1 = np.asarray(Image.open(p1).convert("RGB"), dtype=np.int16)
    a2 = np.asarray(Image.open(p2).convert("RGB"), dtype=np.int16)
    if a1.shape != a2.shape:
        return 100.0, 100.0, 255.0
    diff = np.abs(a1 - a2).max(axis=-1)
    total = diff.size
    pct_gt8 = float((diff > 8).sum()) * 100.0 / total
    pct_gt40 = float((diff > 40).sum()) * 100.0 / total
    mean_diff = float(diff.mean())
    return pct_gt8, pct_gt40, mean_diff


def compare_trees(
    venv_root: Path,
    docker_root: Path,
    model: str,
    cycle: str,
    hours: Optional[List[int]] = None,
    sample_count: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    t_venv = _collect_tree(venv_root, model, cycle, hours)
    t_dock = _collect_tree(docker_root, model, cycle, hours)
    layers = sorted(set(t_venv.keys()) | set(t_dock.keys()))
    layer_reports: List[Dict[str, Any]] = []
    common_pairs: List[Tuple[str, str, Path, Path]] = []

    for lid in layers:
        lv = t_venv.get(lid, {"keys": [], "pngs": {}, "sidecars": {}, "gifs": [], "mp4s": []})
        ld = t_dock.get(lid, {"keys": [], "pngs": {}, "sidecars": {}, "gifs": [], "mp4s": []})
        png_names = sorted(set(lv["pngs"].keys()) & set(ld["pngs"].keys()))
        for fn in png_names:
            common_pairs.append((lid, fn, lv["pngs"][fn], ld["pngs"][fn]))

        sidecar_diffs: List[Dict[str, Any]] = []
        for stem in sorted(set(lv["sidecars"].keys()) & set(ld["sidecars"].keys())):
            try:
                j1 = json.loads(lv["sidecars"][stem].read_text(encoding="utf-8"))
                j2 = json.loads(ld["sidecars"][stem].read_text(encoding="utf-8"))
                if "min" in j1 or "max" in j1:
                    sidecar_diffs.append({
                        "frame": stem,
                        "venv_min": j1.get("min"),
                        "docker_min": j2.get("min"),
                        "venv_max": j1.get("max"),
                        "docker_max": j2.get("max"),
                    })
            except Exception:
                pass

        layer_reports.append({
            "layer": lid,
            "venv_keys": len(lv["keys"]),
            "docker_keys": len(ld["keys"]),
            "venv_frames": len(lv["pngs"]),
            "docker_frames": len(ld["pngs"]),
            "venv_gif": len(lv["gifs"]),
            "docker_gif": len(ld["gifs"]),
            "venv_mp4": len(lv["mp4s"]),
            "docker_mp4": len(ld["mp4s"]),
            "sidecar_checks": sidecar_diffs,
        })

    rng = random.Random(seed)
    sampled = rng.sample(common_pairs, min(sample_count, len(common_pairs)))
    parity_rows: List[Dict[str, Any]] = []
    for lid, fn, p1, p2 in sampled:
        gt8, gt40, md = _pixel_diff(p1, p2)
        parity_rows.append({
            "layer": lid,
            "frame": fn,
            "pct_gt8": round(gt8, 4),
            "pct_gt40": round(gt40, 4),
            "mean_diff": round(md, 4),
        })

    max_gt8 = max((r["pct_gt8"] for r in parity_rows), default=0.0)
    max_gt40 = max((r["pct_gt40"] for r in parity_rows), default=0.0)
    passed = (
        bool(layer_reports)
        and all(r["venv_frames"] == r["docker_frames"] and r["venv_frames"] > 0 for r in layer_reports)
        and all(r["docker_gif"] > 0 and r["docker_mp4"] > 0 for r in layer_reports)
        and max_gt8 <= 0.5
        and max_gt40 <= 0.2
    )
    return {
        "model": model,
        "cycle": cycle,
        "hours": hours,
        "layers_compared": len(layer_reports),
        "frames_sampled": len(parity_rows),
        "max_pct_gt8": round(max_gt8, 4),
        "max_pct_gt40": round(max_gt40, 4),
        "passed": passed,
        "layers": layer_reports,
        "parity": parity_rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare venv vs Docker output trees.")
    ap.add_argument("--venv-root", required=True, type=Path)
    ap.add_argument("--docker-root", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--cycle", required=True)
    ap.add_argument("--hours", default="", help="Comma-separated forecast hours, e.g. 0,6,12")
    ap.add_argument("--samples", type=int, default=20)
    args = ap.parse_args()

    hrs = [int(x.strip()) for x in args.hours.split(",") if x.strip()] if args.hours else None
    rep = compare_trees(args.venv_root, args.docker_root, args.model, args.cycle, hrs, sample_count=args.samples)
    print(json.dumps(rep, indent=2))
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
