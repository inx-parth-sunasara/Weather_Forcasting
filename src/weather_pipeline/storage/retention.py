"""Configurable per-model/per-type retention cleanup and runs.json synchronization."""

from __future__ import annotations

import json
import re
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Any, List, Optional, Set, Tuple

from .local_storage import LocalStorageBackend
from ..core.logging import get_logger

logger = get_logger(__name__)

RUN_DIR_RE = re.compile(r"^\d{8}_\d{2}z$")


def _dir_stats(path: Path) -> Tuple[int, int]:
    if path.is_file():
        return 1, path.stat().st_size
    count = 0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            count += 1
            total += p.stat().st_size
    return count, total


def _parse_cycle_dt(run_id: str) -> Optional[datetime]:
    if not RUN_DIR_RE.match(run_id):
        return None
    try:
        return datetime.strptime(run_id, "%Y%m%d_%Hz").replace(tzinfo=timezone.utc)
    except ValueError:
        return None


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

    @staticmethod
    def _get_keep_days(
        retention_cfg: Dict[str, Any],
        model: str,
        default_days: float = 3.0,
    ) -> float:
        model_cfg = retention_cfg.get("models", {}).get(model, {})
        if "days" in model_cfg:
            return float(model_cfg["days"])
        if "default_days" in retention_cfg:
            return float(retention_cfg["default_days"])
        return float(default_days)

    @staticmethod
    def _has_legacy_counts(retention_cfg: Dict[str, Any], model: str, output_type: str) -> bool:
        model_cfg = retention_cfg.get("models", {}).get(model, {})
        default_cfg = retention_cfg.get("default", {})
        return output_type in model_cfg or output_type in default_cfg

    @classmethod
    def _archive_and_verify(
        cls,
        src: Path,
        archive_dest: Path,
        copy_fn: Optional[Callable[[Path, Path], None]] = None,
    ) -> Tuple[bool, int, int]:
        """Copy src to archive_dest and verify exact file count and byte total before deletion."""
        src_count, src_bytes = _dir_stats(src)
        try:
            if copy_fn is not None:
                copy_fn(src, archive_dest)
            else:
                archive_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copytree(src, archive_dest, dirs_exist_ok=True)
        except Exception as exc:
            logger.warning("Archive copy failed for %s: %s", src, exc)
            return False, src_count, src_bytes

        if not archive_dest.exists():
            return False, src_count, src_bytes
        dst_count, dst_bytes = _dir_stats(archive_dest)
        if dst_count != src_count or dst_bytes != src_bytes:
            logger.warning(
                "Archive verification mismatch for %s: src=(%d, %dB) vs dst=(%d, %dB)",
                src, src_count, src_bytes, dst_count, dst_bytes,
            )
            return False, src_count, src_bytes
        return True, src_count, src_bytes

    @classmethod
    def cleanup_outputs(
        cls,
        output_root: Path,
        retention_cfg: Optional[Dict[str, Any]] = None,
        keep_runs: Optional[int] = None,
        dry_run: bool = True,
        archive_root: Optional[Path] = None,
        now_dt: Optional[datetime] = None,
        copy_fn: Optional[Callable[[Path, Path], None]] = None,
    ) -> Dict[str, Any]:
        """Enforce day-based retention (default 3 days), archive & verify before rmtree,
        protect latest.json, and refresh runs.json per type directory."""
        output_root = Path(output_root)
        eff_archive_root = Path(archive_root) if archive_root is not None else (output_root.parent / "archive")
        cfg = retention_cfg or {}
        incomplete_hours = float(cfg.get("incomplete_run_keep_hours", 24))
        incomplete_cutoff = time.time() - (incomplete_hours * 3600.0)

        deleted_dirs: List[str] = []
        archived_dirs: List[str] = []
        archive_failed: List[str] = []
        protected_latest: List[str] = []
        updated_runs_indexes: List[str] = []
        kept_runs_summary: Dict[str, Dict[str, List[str]]] = {}
        bytes_freed = 0

        if not output_root.exists():
            return {
                "dry_run": dry_run,
                "deleted_dirs": [],
                "archived_dirs": [],
                "archive_failed": [],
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
                        latest_run_id = cls._read_latest_run_id(type_dir)

                        run_dirs = sorted(
                            [p for p in type_dir.iterdir() if p.is_dir() and RUN_DIR_RE.match(p.name)],
                            key=lambda p: p.name,
                            reverse=True,
                        )
                        use_legacy_count = (keep_runs is not None) or (
                            "default_days" not in cfg
                            and "days" not in cfg.get("models", {}).get(model_name, {})
                            and cls._has_legacy_counts(cfg, model_name, output_type)
                        )
                        if use_legacy_count:
                            n_keep = keep_runs if keep_runs is not None else cls._get_keep_count(cfg, model_name, output_type)
                            keep_names: Set[str] = {p.name for p in run_dirs[:n_keep]}
                        else:
                            keep_days = cls._get_keep_days(cfg, model_name, default_days=3.0)
                            ref_dt = now_dt or (_parse_cycle_dt(run_dirs[0].name) if run_dirs else None) or datetime.now(timezone.utc)
                            cutoff_dt = ref_dt - timedelta(days=keep_days)
                            keep_names = set()
                            for p in run_dirs:
                                cdt = _parse_cycle_dt(p.name)
                                if cdt is None or cdt >= cutoff_dt:
                                    keep_names.add(p.name)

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
                                _, sz = _dir_stats(sub)
                                if dry_run:
                                    bytes_freed += sz
                                    deleted_dirs.append(str(sub))
                                else:
                                    arch_dest = eff_archive_root / model_name / layer_dir.name / region_dir.name / output_type / sub.name
                                    ok, _, _ = cls._archive_and_verify(sub, arch_dest, copy_fn=copy_fn)
                                    if ok:
                                        archived_dirs.append(str(arch_dest))
                                        shutil.rmtree(sub)
                                        bytes_freed += sz
                                        deleted_dirs.append(str(sub))
                                        logger.info("Archived+deleted run dir: %s (%.2f MB)", sub, sz / (1024 * 1024))
                                    else:
                                        archive_failed.append(str(sub))
                                        kept_for_type.append(sub.name)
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
            "archived_dirs": archived_dirs,
            "archive_failed": archive_failed,
            "updated_runs_indexes": updated_runs_indexes,
            "bytes_freed": bytes_freed,
            "mb_freed": round(bytes_freed / (1024 * 1024), 2),
        }

    @classmethod
    def cleanup_raw_cache(
        cls,
        raw_root: Path,
        output_root: Optional[Path] = None,
        keep_hours: float = 48.0,
        dry_run: bool = True,
        active_cycles: Optional[Set[tuple[str, str]]] = None,
        state_file: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Delete raw GRIB2 cache files after render succeeds or once older than `keep_hours` (default 48h).

        Raw files belonging to running or queued cycles (`active_cycles` or incomplete entries
        in `scheduler_state.json`) are never deleted by age.
        """
        from .archive import _load_active_cycles_from_state, _raw_path_model_cycle

        raw_root = Path(raw_root)
        deleted_files: List[str] = []
        bytes_freed = 0
        cutoff = time.time() - (keep_hours * 3600.0)
        protected_active = set(active_cycles or ())
        protected_active.update(_load_active_cycles_from_state(state_file or (raw_root.parent / "state" / "scheduler_state.json")))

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
            mc = _raw_path_model_cycle(raw_root, grib_file)
            is_active_cycle = mc is not None and mc in protected_active

            if (is_expired and not is_active_cycle) or is_rendered:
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
