#!/usr/bin/env python3
"""Run latest available cycles for configured models & layers (supports --models and --dry-run)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("XDG_DATA_HOME", str(PROJECT_ROOT / ".local-share"))
os.environ.setdefault("CARTOPY_DATA_DIR", str(PROJECT_ROOT / ".local-share" / "cartopy"))

from weather_pipeline.pipeline.latest_runner import run_latest


def print_summary(report: dict) -> None:
    mode = "DRY-RUN" if report["dry_run"] else "REAL RUN"
    ret = report["retention_preview"]
    print(f"\n=== RUN_LATEST ({mode}) ===")
    print(f"Free disk space: {report['free_gb']:.2f} GB | Estimated download+output needed: {report['est_mb_needed']:.1f} MB")
    print(f"Retention dry-run: would delete {len(ret['deleted_dirs'])} dir(s) ({ret['mb_freed']} MB)")
    if ret["deleted_dirs"]:
        for d in ret["deleted_dirs"]:
            print(f"  - would delete: {d}")

    rows = report["results"]
    headers = ["model", "layer", "old cycle", "new cycle", "status", "failure reason", "dl/ren/gif (s)"]
    widths = [
        max(len(h), max((len(str(r[k])) for r in rows), default=0))
        for h, k in zip(headers[:-1], ["model", "layer", "old_cycle", "new_cycle", "status", "reason"])
    ] + [18]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        tstr = f"{r['dl_s']:.1f}/{r['ren_s']:.1f}/{r['gif_s']:.1f}"
        print(fmt.format(r["model"], r["layer"], r["old_cycle"], r["new_cycle"], r["status"], r["reason"], tstr))
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run latest weather model cycles cleanly.")
    parser.add_argument("--models", type=str, default="gfs,hrrr", help="Comma-separated model IDs")
    parser.add_argument("--dry-run", action="store_true", help="Plan only; no downloads, writes, or deletes")
    parser.add_argument("--workers", type=int, default=None, help="Shared pool worker count (defaults to config/settings.yaml)")
    parser.add_argument("--output-root", type=str, default=None, help="Optional output root directory (defaults to data/output)")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    out_root = Path(args.output_root) if args.output_root else None
    report = run_latest(PROJECT_ROOT, models=models, dry_run=args.dry_run, workers=args.workers, output_root=out_root)
    print_summary(report)
    if "wall_clock_s" in report:
        print(f"Wall clock: {report['wall_clock_s']}s | CPU time: {report['cpu_time_s']}s | Peak RSS: {report['peak_rss_mib']} MiB | Workers: {report['workers']}")


if __name__ == "__main__":
    main()
