#!/usr/bin/env python3
"""Archive old cycles (with verification) and clean raw GRIB caches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.storage.archive import ArchiveManager  # noqa: E402
from weather_pipeline.storage.s3_storage import build_s3_backend_from_settings  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Archive old forecast cycles and prune raw caches.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--dry-run", action="store_true", help="Print plan without moving or deleting.")
    grp.add_argument("--apply", action="store_true", help="Execute archive, verification, and cleanup.")
    args = ap.parse_args()

    settings_cfg = yaml.safe_load((PROJECT_ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")) or {}
    models_doc = yaml.safe_load((PROJECT_ROOT / "config" / "models.yaml").read_text(encoding="utf-8")) or {}
    models_cfg = models_doc.get("models", {})
    retention_cfg = models_doc.get("retention", {})

    out_root = Path(settings_cfg.get("storage", {}).get("local_base_path", "./data/output"))
    if not out_root.is_absolute():
        out_root = PROJECT_ROOT / out_root
    raw_root = PROJECT_ROOT / "data" / "raw"
    arch_root = Path(settings_cfg.get("archive", {}).get("local_base_path", "./data/archive"))
    if not arch_root.is_absolute():
        arch_root = PROJECT_ROOT / arch_root

    s3_backend = None if args.dry_run else build_s3_backend_from_settings(settings_cfg)
    rep = ArchiveManager.cleanup_and_archive(
        output_root=out_root,
        raw_root=raw_root,
        archive_root=arch_root,
        models_cfg=models_cfg,
        settings_cfg=settings_cfg,
        retention_cfg=retention_cfg,
        dry_run=args.dry_run,
        s3_backend=s3_backend,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
