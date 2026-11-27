"""Configurable per-model/per-type retention cleanup and runs.json synchronization."""

from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Set

from .local_storage import LocalStorageBackend
from ..core.logging import get_logger

logger = get_logger(__name__)

RUN_DIR_RE = re.compile(r"^\d{8}_\d{2}z$")


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


class RetentionManager:
    """Manages disk retention per model & output type while protecting latest.json targets."""

    @staticmethod
    def _get_keep_count(
        retention_cfg: Dict[str, Any],
        model: str,
        output_type: str,
        default_keep: int = 16,
    ) -> int:
        model_cfg = retention_cfg.get("models", {}).get(model, {})
        if output_type in model_cfg:
            return int(model_cfg[output_type])
        default_cfg = retention_cfg.get("default", {})
        if output_type in default_cfg:
            return int(default_cfg[output_type])
        return default_keep

    @staticmethod
    def _read_latest_run_id(type_dir: Path) -> Optional[str]:
        latest_ptr = type_dir / "latest.json"
        if not latest_ptr.exists():
            return None
        try:
            return json.loads(latest_ptr.read_text(encoding="utf-8")).get("run_id")
        except Exception:
            return None

    @staticmethod
    def _is_run_incomplete(run_dir: Path, output_type: str) -> bool:
        manifest_p = run_dir / "manifest.json"
        if manifest_p.exists():
            try:
                mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
                summ = mdata.get("summary", mdata)
                if summ.get("frames_failed", 0) > 0:
                    return True
                expected = summ.get("frames_expected") or summ.get("total_frames")
                succeeded = summ.get("frames_succeeded") or summ.get("successful_frames")
                if expected and succeeded is not None and succeeded < expected:
                    return True
                return False
            except Exception:
                return False
        # For single without manifest, check if empty
        if output_type == "single":
            return not any(run_dir.glob("*.png"))
        return False

    @classmethod
    def cleanup_outputs(
        cls,
        output_root: Path,
        retention_cfg: Optional[Dict[str, Any]] = None,
        keep_runs: Optional[int] = None,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """Enforce per-model, per-output-type retention, protect latest.json, purge stale incomplete runs,
        and refresh runs.json per type directory."""
        output_root = Path(output_root)
        cfg = retention_cfg or {}
        incomplete_hours = float(cfg.get("incomplete_run_keep_hours", 24))
        incomplete_cutoff = time.time() - (incomplete_hours * 3600.0)

        deleted_dirs: List[str] = []
        protected_latest: List[str] = []
        updated_runs_indexes: List[str] = []
        kept_runs_summary: Dict[str, Dict[str, List[str]]] = {}
        bytes_freed = 0

        if not output_root.exists():
            return {
                "dry_run": dry_run,
                "deleted_dirs": [],
                "protected_latest": [],
                "updated_runs_indexes": [],
                "kept_runs": {},
                "bytes_freed": 0,
                "mb_freed": 0.0,
            }

        for model_dir in sorted(output_root.iterdir()):
            if not model_dir.is_dir():
                continue
            model_name = model_dir.name
            kept_runs_summary[model_name] = {}

            for layer_dir in sorted(model_dir.iterdir()):
                if not layer_dir.is_dir():
                    continue
                for region_dir in sorted(layer_dir.iterdir()):
                    if not region_dir.is_dir():
                        continue
                    for type_dir in sorted(region_dir.iterdir()):
                        if not type_dir.is_dir():
                            continue
                        output_type = type_dir.name
                        n_keep = keep_runs if keep_runs is not None else cls._get_keep_count(cfg, model_name, output_type)
                        latest_run_id = cls._read_latest_run_id(type_dir)

                        run_dirs = sorted(
                            [p for p in type_dir.iterdir() if p.is_dir() and RUN_DIR_RE.match(p.name)],
                            key=lambda p: p.name,
                            reverse=True,
                        )
                        keep_names: Set[str] = {p.name for p in run_dirs[:n_keep]}
                        if latest_run_id:
                            keep_names.add(latest_run_id)
                            protected_latest.append(f"{model_name}/{layer_dir.name}/{region_dir.name}/{output_type}:{latest_run_id}")

                        kept_for_type: List[str] = []
                        for sub in run_dirs:
                            is_latest = sub.name == latest_run_id
                            is_incomplete_expired = (
                                not is_latest
                                and cls._is_run_incomplete(sub, output_type)
                                and sub.stat().st_mtime < incomplete_cutoff
                            )
                            should_delete = (sub.name not in keep_names) or is_incomplete_expired

                            if should_delete and not is_latest:
                                sz = _dir_size_bytes(sub)
                                bytes_freed += sz
                                deleted_dirs.append(str(sub))
                                if not dry_run:
                                    shutil.rmtree(sub)
                                    logger.info("Deleted run dir: %s (%.2f MB)", sub, sz / (1024 * 1024))
                            else:
                                kept_for_type.append(sub.name)

                        kept_runs_summary[model_name][output_type] = kept_for_type

                        if not dry_run:
                            rpath = LocalStorageBackend.write_runs_index(
                                type_dir=type_dir,
                                model=model_name,
                                layer=layer_dir.name,
                                region=region_dir.name,
                                output_type=output_type,
                            )
                            updated_runs_indexes.append(str(rpath))

        return {
            "dry_run": dry_run,
            "kept_runs": kept_runs_summary,
            "protected_latest": protected_latest,
            "deleted_dirs": deleted_dirs,
            "updated_runs_indexes": updated_runs_indexes,
            "bytes_freed": bytes_freed,
            "mb_freed": round(bytes_freed / (1024 * 1024), 2),
        }

    @classmethod
    def cleanup_raw_cache(
        cls,
        raw_root: Path,
        output_root: Optional[Path] = None,
        keep_hours: float = 6.0,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """Delete raw GRIB2 cache files after render succeeds or once older than `keep_hours` (default 6h)."""
        raw_root = Path(raw_root)
        deleted_files: List[str] = []
        bytes_freed = 0
        cutoff = time.time() - (keep_hours * 3600.0)

        # Build set of completed run_ids from output_root manifests
        completed_runs: Set[str] = set()
        if output_root and Path(output_root).exists():
            for mpath in Path(output_root).rglob("manifest.json"):
                try:
                    mdata = json.loads(mpath.read_text(encoding="utf-8"))
                    summ = mdata.get("summary", mdata)
                    run_id = summ.get("run_id") or mpath.parent.name
                    failed = summ.get("frames_failed", 0)
                    expected = summ.get("frames_expected") or summ.get("total_frames")
                    succeeded = summ.get("frames_succeeded") or summ.get("successful_frames")
                    if failed == 0 and (not expected or succeeded == expected):
                        completed_runs.add(f"{mpath.parents[4].name}/{run_id}")
                except Exception:
                    pass

        if not raw_root.exists():
            return {"deleted_files": [], "deleted_count": 0, "bytes_freed": 0, "mb_freed": 0.0, "dry_run": dry_run}

        for grib_file in sorted(raw_root.rglob("*.grib2")):
            if not grib_file.is_file():
                continue
            # Path: raw_root/<model>/<YYYYMMDD>/<HHz>/<file>.grib2
            try:
                rel_parts = grib_file.relative_to(raw_root).parts
                if rel_parts and rel_parts[0] == "hafs_samples":
                    continue
                model_run_key = f"{rel_parts[0]}/{rel_parts[1]}_{rel_parts[2]}" if len(rel_parts) >= 3 else ""
            except Exception:
                model_run_key = ""

            is_expired = grib_file.stat().st_mtime < cutoff
            is_rendered = model_run_key in completed_runs

            if is_expired or is_rendered:
                sz = grib_file.stat().st_size
                bytes_freed += sz
                deleted_files.append(str(grib_file))
                if not dry_run:
                    grib_file.unlink()

        if not dry_run:
            for d in sorted(raw_root.rglob("*"), reverse=True):
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()

        return {
            "dry_run": dry_run,
            "keep_hours": keep_hours,
            "deleted_files": deleted_files,
            "deleted_count": len(deleted_files),
            "bytes_freed": bytes_freed,
            "mb_freed": round(bytes_freed / (1024 * 1024), 2),
        }
