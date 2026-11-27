#!/usr/bin/env python3
"""Retention cleanup CLI for per-model/per-type archives, raw GRIB cache, and runs.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import yaml
from weather_pipeline.storage.retention import RetentionManager


def parse_args():
    parser = argparse.ArgumentParser(description="Clean up expired model runs and raw GRIB cache")
    parser.add_argument("--keep-runs", type=int, default=None, help="Override keep_runs globally (default per-model/type from models.yaml)")
    parser.add_argument("--raw-hours", type=float, default=None, help="Override raw_grib_keep_hours (default: 6h)")
    parser.add_argument("--dry-run", action="store_true", help="Print what would be deleted without deleting")
    return parser.parse_args()


def main():
    args = parse_args()
    models_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "models.yaml").read_text())
    ret_cfg = models_cfg.get("retention", {})
    raw_hours = args.raw_hours if args.raw_hours is not None else float(ret_cfg.get("raw_grib_keep_hours", 6))

    output_root = PROJECT_ROOT / "data" / "output"
    raw_root = PROJECT_ROOT / "data" / "raw"

    print(f"=== Retention Cleanup ({'DRY RUN' if args.dry_run else 'LIVE'}) ===")
    print(f"Policy: GFS single=16, loop=16, gif=4 | incomplete>24h | raw_grib<={raw_hours}h (or post-render)\n")

    out_res = RetentionManager.cleanup_outputs(
        output_root=output_root,
        retention_cfg=ret_cfg,
        keep_runs=args.keep_runs,
        dry_run=args.dry_run,
    )
    raw_res = RetentionManager.cleanup_raw_cache(
        raw_root=raw_root,
        output_root=output_root,
        keep_hours=raw_hours,
        dry_run=args.dry_run,
    )

    print(f"Protected latest.json runs: {out_res['protected_latest']}")
    print(f"Kept runs: {out_res['kept_runs']}")
    print(f"Output directories {'to delete' if args.dry_run else 'deleted'}: {len(out_res['deleted_dirs'])} ({out_res['mb_freed']} MB)")
    for d in out_res["deleted_dirs"]:
        print(f"  - {d}")

    if out_res["updated_runs_indexes"]:
        print(f"Updated runs.json indexes: {len(out_res['updated_runs_indexes'])}")

    print(f"\nRaw GRIB files {'to delete' if args.dry_run else 'deleted'}: {raw_res['deleted_count']} ({raw_res['mb_freed']} MB)")
    for f in raw_res["deleted_files"][:10]:
        print(f"  - {f}")
    if raw_res["deleted_count"] > 10:
        print(f"  ... and {raw_res['deleted_count'] - 10} more")


if __name__ == "__main__":
    main()
