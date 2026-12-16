"""Archive, verified retention cleanup, and per-model runs_index.json management."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..scheduler.state import JsonLineLogger, utc_now_iso

_INCLUDE_EXTS = {
    "png": {".png"},
    "gif": {".gif"},
    "video": {".mp4", ".webm"},
    "manifest": {".json"},
}


def _parse_cycle_dt(cycle_id: str) -> Optional[datetime]:
    try:
        date_s, cyc_z = cycle_id.split("_")
        hh = int(cyc_z.rstrip("z"))
        return datetime.strptime(date_s, "%Y%m%d").replace(hour=hh, tzinfo=timezone.utc)
    except Exception:
        return None


def _dir_stats(paths: Sequence[Path]) -> Tuple[int, int]:
    cnt, total = 0, 0
    for p in paths:
        if p.is_file():
            cnt += 1
            total += p.stat().st_size
    return cnt, total


DEFAULT_KEEP_RUNS = 12


def resolve_keep_runs(model_cfg: Optional[Dict[str, Any]]) -> int:
    """Per-model S3 run retention from models.yaml ``keep_runs`` (default 12).

    The old global ``S3_KEEP_RUNS`` env override is intentionally not read: each model keeps its own count.
    """
    try:
        return max(1, int((model_cfg or {}).get("keep_runs") or DEFAULT_KEEP_RUNS))
    except (TypeError, ValueError):
        return DEFAULT_KEEP_RUNS


def write_model_runs_index(
    output_root: Path,
    model: str,
    model_cfg: Dict[str, Any],
    archived_cycles: Optional[Set[str]] = None,
    in_progress_cycles: Optional[Dict[str, Dict[str, Any]]] = None,
    s3_backend: Optional[Any] = None,
    now_dt: Optional[datetime] = None,
) -> Path:
    """Write <output_root>/<model>/runs_index.json newest-first and upload to S3 if configured."""
    archived_set = archived_cycles or set()
    in_prog = in_progress_cycles or {}
    model_dir = output_root / model
    model_dir.mkdir(parents=True, exist_ok=True)

    active_layers = list(model_cfg.get("active_layers") or [])
    layer_count = len(active_layers)

    # Scan single/<cycle> across layers
    cycle_info: Dict[str, Dict[str, Any]] = {}
    latest_complete: Optional[str] = None
    for ldir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
        for rdir in sorted(p for p in ldir.iterdir() if p.is_dir()):
            sdir = rdir / "single"
            if not sdir.exists():
                continue
            lptr = sdir / "latest.json"
            if lptr.exists():
                try:
                    rid = json.loads(lptr.read_text(encoding="utf-8")).get("run_id")
                    if rid and (latest_complete is None or rid > latest_complete):
                        latest_complete = rid
                except Exception:
                    pass
            for cdir in sorted(p for p in sdir.iterdir() if p.is_dir()):
                cid = cdir.name
                rec = cycle_info.setdefault(
                    cid,
                    {"cycle": cid, "frames_done": 0, "frames_total": 0, "layers_seen": set(), "statuses": set()},
                )
                rec["layers_seen"].add(ldir.name)
                pngs = list(cdir.glob("f*.png"))
                rec["frames_done"] += len(pngs)
                mpath = cdir / "manifest.json"
                if mpath.exists():
                    try:
                        mdata = json.loads(mpath.read_text(encoding="utf-8"))
                        exp = int(mdata.get("expected_frames") or len(mdata.get("frames") or pngs))
                        rec["frames_total"] += exp
                        rec["statuses"].add(str(mdata.get("status", "complete")).lower())
                    except Exception:
                        rec["frames_total"] += len(pngs)
                else:
                    rec["frames_total"] += len(pngs)

    for cid, meta in in_prog.items():
        rec = cycle_info.setdefault(
            cid,
            {"cycle": cid, "frames_done": meta.get("frames_done", 0), "frames_total": meta.get("frames_total", 0), "layers_seen": set(), "statuses": set()},
        )
        rec["statuses"].add(meta.get("status", "in_progress"))

    for cid in archived_set:
        cycle_info.setdefault(
            cid,
            {"cycle": cid, "frames_done": 0, "frames_total": 0, "layers_seen": set(), "statuses": {"archived"}},
        )

    runs_list: List[Dict[str, Any]] = []
    for cid in sorted(cycle_info.keys(), reverse=True):
        rec = cycle_info[cid]
        sts = rec["statuses"]
        if cid in archived_set and "complete" not in sts and rec["frames_done"] == 0:
            st_str = "archived"
        elif "failed" in sts and rec["frames_done"] == 0:
            st_str = "failed"
        elif "in_progress" in sts or (rec["frames_total"] > 0 and rec["frames_done"] < rec["frames_total"]):
            st_str = "in_progress"
        elif "partial" in sts:
            st_str = "partial"
        else:
            st_str = "complete"
        runs_list.append(
            {
                "cycle": cid,
                "status": st_str,
                "frames_done": rec["frames_done"],
                "frames_total": rec["frames_total"],
                "layer_count": max(layer_count, len(rec["layers_seen"])),
                "updated_at": utc_now_iso(now_dt),
            }
        )

    payload = {
        "model": model,
        "latest_complete": latest_complete,
        "updated_at": utc_now_iso(now_dt),
        "runs": runs_list,
    }
    out_path = model_dir / "runs_index.json"
    tmp = model_dir / ".runs_index.json.tmp"
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, out_path)

    if s3_backend is not None:
        keep_n = resolve_keep_runs(model_cfg)
        manage_s3_runs_index(
            s3_backend=s3_backend,
            model_path=model,
            keep_runs=keep_n,
            new_runs=runs_list,
            latest_run_id=latest_complete,
            now_dt=now_dt,
        )
    return out_path


def manage_s3_runs_index(
    s3_backend: Any,
    model_path: str,
    keep_runs: int = 12,
    new_runs: Optional[List[Dict[str, Any]]] = None,
    latest_run_id: Optional[str] = None,
    now_dt: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Maintain <model_path>/runs_index.json on S3 with newest `keep_runs` complete runs.

    - Always preserves `latest_run_id` (the run referenced by latest.json).
    - Counts runs (not days), sorted newest first.
    - When s3_backend.expire_mode == 'tag', tags all objects of older dropped runs
      with expired=true (never deletes published runs from S3).
    - When s3_backend.expire_mode == 'none', only drops older runs from runs_index.json.
    """
    keep_n = max(1, int(keep_runs))
    existing = s3_backend.get_json(f"{model_path}/runs_index.json") or {}
    by_cycle: Dict[str, Dict[str, Any]] = {}
    for entry in existing.get("runs", []) or []:
        cid = str(entry.get("cycle") or "").strip()
        if cid:
            by_cycle[cid] = dict(entry)
    for entry in new_runs or []:
        cid = str(entry.get("cycle") or "").strip()
        if cid and entry.get("status") == "complete":
            by_cycle[cid] = dict(entry)
        elif cid and cid not in by_cycle and entry.get("status") != "archived":
            by_cycle[cid] = dict(entry)

    protected_latest = latest_run_id or existing.get("latest_complete")
    complete_cycles = sorted(
        [cid for cid, rec in by_cycle.items() if rec.get("status") == "complete"],
        reverse=True,
    )
    kept_cycles = complete_cycles[:keep_n]
    if protected_latest and protected_latest in by_cycle and protected_latest not in kept_cycles:
        if len(kept_cycles) >= keep_n:
            kept_cycles = kept_cycles[: keep_n - 1] + [protected_latest]
        else:
            kept_cycles.append(protected_latest)
        kept_cycles = sorted(set(kept_cycles), reverse=True)

    kept_set = set(kept_cycles)
    dropped_cycles = [
        cid for cid in sorted(by_cycle.keys(), reverse=True)
        if cid not in kept_set and cid != protected_latest
    ]

    if dropped_cycles and getattr(s3_backend, "expire_mode", "none") == "tag":
        all_keys = s3_backend.list_keys(model_path)
        dropped_set = set(dropped_cycles)
        keys_to_tag: List[str] = []
        for k in all_keys:
            parts = k.split("/")
            if any(p in dropped_set for p in parts):
                keys_to_tag.append(k)
        if keys_to_tag:
            s3_backend.tag_objects_expired(keys_to_tag, tag_key="expired", tag_value="true")

    if not protected_latest and kept_cycles:
        protected_latest = kept_cycles[0]

    payload: Dict[str, Any] = {
        "model": model_path,
        "latest_complete": protected_latest,
        "keep_runs": keep_n,
        "updated_at": utc_now_iso(now_dt),
        "runs": [by_cycle[cid] for cid in kept_cycles],
    }
    s3_backend.put_json(
        f"{model_path}/runs_index.json",
        payload,
        cache_control=s3_backend.cache_control_pointer,
    )
    return {
        "model": model_path,
        "kept": kept_cycles,
        "dropped": dropped_cycles,
        "protected_latest": protected_latest,
        "expire_mode": getattr(s3_backend, "expire_mode", "none"),
    }


def _load_active_cycles_from_state(state_file: Optional[Path]) -> Set[Tuple[str, str]]:
    """Return {(model, cycle_id)} still running or queued, across every scheduler state file.

    With per-model schedulers each lane has its own ``scheduler_state.<lane>.json``; all files in
    the same directory are read so one lane's cleanup never ignores another lane's active cycles.
    """
    active: Set[Tuple[str, str]] = set()
    if state_file is None:
        return active
    from ..scheduler.state import all_state_files

    files = {Path(state_file)} if Path(state_file).is_file() else set()
    files.update(all_state_files(Path(state_file).parent))
    for sf in sorted(files):
        active.update(_load_active_cycles_from_one_state(sf))
    return active


def _load_active_cycles_from_one_state(state_file: Path) -> Set[Tuple[str, str]]:
    active: Set[Tuple[str, str]] = set()
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        complete_map = data.get("complete_cycles") or {}
        for model, mrec in (data.get("models") or {}).items():
            if not isinstance(mrec, dict):
                continue
            comp_raw = complete_map.get(model)
            completed_set = set(comp_raw.keys() if isinstance(comp_raw, dict) else (comp_raw or []))
            cycles_dict = mrec.get("cycles") if isinstance(mrec.get("cycles"), dict) else mrec
            for cid, crec in cycles_dict.items():
                # SchedulerStateStore writes complete_cycles as {"<model>:<cycle>": {...}}
                if cid in completed_set or f"{model}:{cid}" in complete_map:
                    continue
                if isinstance(crec, dict) and crec.get("completed_at"):
                    continue
                active.add((str(model), str(cid)))
    except Exception:
        pass
    return active


def _raw_path_model_cycle(raw_root: Path, raw_file: Path) -> Optional[Tuple[str, str]]:
    """Extract (model, YYYYMMDD_HHz) from raw_root/<model>/<YYYYMMDD>/<HH_or_HHz>/..."""
    try:
        parts = raw_file.relative_to(raw_root).parts
    except Exception:
        return None
    if len(parts) < 3:
        return None
    model = str(parts[0])
    # Handle both raw_root/<model>/<YYYYMMDD>/<HH>/... and raw_root/hafsa/<storm>/<YYYYMMDD>/<HH>/...
    for idx in range(1, len(parts) - 1):
        d_part = parts[idx]
        h_part = parts[idx + 1]
        if len(d_part) == 8 and d_part.isdigit():
            hh_clean = h_part.rstrip("zZ")
            if hh_clean.isdigit():
                return model, f"{d_part}_{int(hh_clean):02d}z"
    return None


class ArchiveManager:
    """Archives old cycles with byte/count verification, prunes current set, and cleans raw GRIB cache."""

    @staticmethod
    def cleanup_and_archive(
        output_root: Path,
        raw_root: Path,
        archive_root: Path,
        models_cfg: Dict[str, Any],
        settings_cfg: Dict[str, Any],
        retention_cfg: Optional[Dict[str, Any]] = None,
        dry_run: bool = False,
        s3_backend: Optional[Any] = None,
        now_dt: Optional[datetime] = None,
        archive_fn: Optional[Any] = None,
        active_cycles: Optional[Set[Tuple[str, str]]] = None,
        state_file: Optional[Path] = None,
    ) -> Dict[str, Any]:
        now = now_dt or datetime.now(timezone.utc)
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        lc_cfg = settings_cfg.get("lifecycle", {})
        arch_cfg = settings_cfg.get("archive", {})
        arch_enabled = bool(arch_cfg.get("enabled", True))
        include_types = list(arch_cfg.get("include", ["png", "gif", "video", "manifest"]))
        allowed_exts: Set[str] = set()
        for t in include_types:
            allowed_exts.update(_INCLUDE_EXTS.get(t, set()))

        report: Dict[str, Any] = {"ts": utc_now_iso(now), "dry_run": dry_run, "models": {}, "raw_deleted": []}

        for model, mcfg in models_cfg.items():
            model_dir = output_root / model
            if not model_dir.exists():
                continue

            keep_runs_cfg = mcfg.get("keep_runs") or (retention_cfg or {}).get("models", {}).get(model, {}).get("keep_runs")
            if keep_runs_cfg is not None:
                keep_n = int(keep_runs_cfg)
                cutoff_dt = None
            else:
                current_days = int(mcfg.get("lifecycle", {}).get("current_days", lc_cfg.get("current_days", 3)))
                cycles_per_day = max(1, len((mcfg.get("cycles") or {"00": {}, "06": {}, "12": {}, "18": {}})))
                keep_n = current_days * cycles_per_day
                cutoff_dt = now - timedelta(days=current_days)

            # Collect all cycle IDs and protected latest.json targets (supports both standard & HAFS storm dirs)
            all_cycles: Set[str] = set()
            protected: Set[str] = set()
            type_dirs = [
                p for p in model_dir.rglob("*")
                if p.is_dir() and p.name in ("single", "gif", "video")
            ]
            for tdir in type_dirs:
                lptr = tdir / "latest.json"
                if lptr.exists():
                    try:
                        rid = json.loads(lptr.read_text(encoding="utf-8")).get("run_id")
                        if rid:
                            protected.add(rid)
                    except Exception:
                        pass
                for cdir in tdir.iterdir():
                    if cdir.is_dir():
                        all_cycles.add(cdir.name)

            sorted_cycles = sorted(all_cycles, reverse=True)
            to_archive: List[str] = []
            for idx, cid in enumerate(sorted_cycles):
                if cid in protected:
                    continue
                cdt = _parse_cycle_dt(cid)
                too_old = (cutoff_dt is not None and cdt is not None and cdt < cutoff_dt)
                beyond_count = idx >= keep_n
                if too_old or beyond_count:
                    to_archive.append(cid)

            archived_ok: Set[str] = set()
            failed_arch: List[str] = []
            plan_items: List[Dict[str, Any]] = []

            for cid in to_archive:
                cdt = _parse_cycle_dt(cid)
                yyyy = f"{cdt.year:04d}" if cdt else "unknown"
                mm = f"{cdt.month:02d}" if cdt else "00"
                dd = f"{cdt.day:02d}" if cdt else "00"

                # Gather all files belonging to cid across model_dir
                src_files: List[Tuple[Path, Path]] = []
                cycle_dirs: List[Path] = []
                for tdir in type_dirs:
                    cdir = tdir / cid
                    if cdir.is_dir():
                        cycle_dirs.append(cdir)
                        for f in cdir.rglob("*"):
                            if f.is_file() and (not allowed_exts or f.suffix.lower() in allowed_exts):
                                rel = f.relative_to(model_dir)
                                src_files.append((f, rel))

                cnt, total_bytes = _dir_stats([f for f, _ in src_files])
                plan_items.append({"cycle": cid, "files": cnt, "bytes": total_bytes})

                if dry_run:
                    JsonLineLogger.emit(
                        event="cleanup_would_archive_and_prune",
                        model=model,
                        cycle=cid,
                        now_dt=now,
                        extra={"files": cnt, "bytes": total_bytes},
                    )
                    continue

                try:
                    if arch_enabled:
                        if archive_fn is not None:
                            archive_fn(model, cid, src_files, yyyy, mm, dd)
                        elif s3_backend is not None:
                            # Verified S3 publication counts as archive copy; only upload if not already published.
                            for src_f, rel in src_files:
                                published_rel = f"{model}/{rel.as_posix()}"
                                if not s3_backend.exists(published_rel):
                                    s3_backend.save_artifact(
                                        src_f,
                                        f"{model}/{yyyy}/{mm}/{dd}/{rel.as_posix()}",
                                        cache_control=s3_backend.cache_control_immutable,
                                        prefix_override="archive",
                                    )
                        else:
                            dest_base = archive_root / model / yyyy / mm / dd / cid
                            copied: List[Path] = []
                            for src_f, rel in src_files:
                                # rel is <layer>/<region>/<type>/<cid>/<file>
                                dest_f = dest_base / rel
                                dest_f.parent.mkdir(parents=True, exist_ok=True)
                                shutil.copy2(src_f, dest_f)
                                copied.append(dest_f)
                            c_cnt, c_bytes = _dir_stats(copied)
                            if c_cnt != cnt or c_bytes != total_bytes:
                                raise RuntimeError(f"Archive verify mismatch: src=({cnt},{total_bytes}) dst=({c_cnt},{c_bytes})")

                    # Verified -> remove from current set
                    for cdir in cycle_dirs:
                        shutil.rmtree(cdir, ignore_errors=True)
                    archived_ok.add(cid)
                    JsonLineLogger.emit(
                        event="cycle_archived_and_pruned",
                        model=model,
                        cycle=cid,
                        now_dt=now,
                        extra={"files": cnt, "bytes": total_bytes},
                    )
                except Exception as exc:
                    failed_arch.append(cid)
                    JsonLineLogger.emit(
                        event="archive_failed",
                        level="ERROR",
                        model=model,
                        cycle=cid,
                        error=str(exc),
                        now_dt=now,
                    )

            if not dry_run:
                write_model_runs_index(
                    output_root=output_root,
                    model=model,
                    model_cfg=mcfg,
                    archived_cycles=archived_ok,
                    s3_backend=s3_backend,
                    now_dt=now,
                )

            report["models"][model] = {
                "keep_n": keep_n,
                "protected": sorted(protected),
                "plan": plan_items,
                "archived": sorted(archived_ok),
                "archive_failed": failed_arch,
            }

        # Raw GRIB cleanup older than configured RAW_MAX_AGE_HOURS / raw_grib_keep_hours
        from ..core.config import get_runtime_env_config

        env_cfg = get_runtime_env_config(settings_cfg)
        if os.environ.get("RAW_MAX_AGE_HOURS") is not None:
            keep_raw_h = env_cfg.raw_max_age_hours
        elif retention_cfg and "raw_grib_keep_hours" in retention_cfg:
            keep_raw_h = max(0.0, float(retention_cfg["raw_grib_keep_hours"]))
        else:
            keep_raw_h = env_cfg.raw_max_age_hours
        raw_cutoff = now.timestamp() - keep_raw_h * 3600.0
        protected_active = set(active_cycles or ())
        default_state = state_file or (raw_root.parent / "state" / "scheduler_state.json")
        protected_active.update(_load_active_cycles_from_state(default_state))

        if raw_root.exists():
            for p in raw_root.rglob("*"):
                if "hafs_samples" in p.parts:
                    continue
                if p.is_file() and p.suffix in (".grib2", ".grb2", ".idx") and p.stat().st_mtime < raw_cutoff:
                    mc = _raw_path_model_cycle(raw_root, p)
                    if mc is not None and mc in protected_active:
                        continue
                    report["raw_deleted"].append(str(p))
                    if not dry_run:
                        p.unlink(missing_ok=True)
                    JsonLineLogger.emit(
                        event="raw_would_delete" if dry_run else "raw_deleted",
                        now_dt=now,
                        extra={"path": str(p)},
                    )

        return report

    @staticmethod
    def cleanup_verified_s3_cycle_local(
        output_root: Path,
        raw_root: Path,
        model_path: str,
        run_id: str,
        raw_files: Optional[Sequence[Path]] = None,
    ) -> Dict[str, int]:
        """Delete local outputs and raw GRIB/.idx files for a cycle AFTER S3 verification succeeds.

        Safety guard: only deletes strictly inside output_root/<model_path> and raw_root;
        never touches data/reference or data/review.
        """
        out_deleted = 0
        raw_deleted = 0
        resolved_out = output_root.resolve()
        resolved_raw = raw_root.resolve()
        for protected_name in ("reference", "review"):
            if resolved_out.name == protected_name or resolved_raw.name == protected_name:
                raise ValueError(f"Refusing to delete inside protected directory: {protected_name}")

        model_out = (output_root / model_path).resolve()
        if model_out.is_dir() and resolved_out in model_out.parents:
            for cdir in list(model_out.rglob(run_id)):
                if not cdir.is_dir():
                    continue
                if cdir.parent.name not in ("single", "gif", "video"):
                    continue
                resolved_cdir = cdir.resolve()
                if resolved_out not in resolved_cdir.parents:
                    continue
                file_cnt = sum(1 for f in resolved_cdir.rglob("*") if f.is_file())
                shutil.rmtree(resolved_cdir, ignore_errors=True)
                out_deleted += file_cnt
                # Remove local pointer files (runs.json / latest.json) already uploaded to S3
                # when no remaining local cycle directories exist under this output_type dir.
                type_dir = resolved_cdir.parent
                if type_dir.is_dir() and not any(p.is_dir() for p in type_dir.iterdir()):
                    for ptr_name in ("runs.json", "latest.json"):
                        ptr_p = type_dir / ptr_name
                        if ptr_p.is_file():
                            ptr_p.unlink(missing_ok=True)
                            out_deleted += 1

        if raw_files:
            for rf in raw_files:
                rp = Path(rf).resolve()
                if "hafs_samples" in rp.parts or resolved_raw not in rp.parents:
                    continue
                if rp.is_file():
                    rp.unlink(missing_ok=True)
                    raw_deleted += 1
                idx_p = Path(f"{rp}.idx")
                if idx_p.is_file() and resolved_raw in idx_p.resolve().parents:
                    idx_p.unlink(missing_ok=True)
                    raw_deleted += 1
        return {"output_files_deleted": out_deleted, "raw_files_deleted": raw_deleted}
