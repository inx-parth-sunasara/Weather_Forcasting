"""Config-driven forecast cycle scheduler delegating rendering/publishing to latest_runner."""

from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import yaml

from ..core.logging import get_logger
from ..ingestion.cycle_resolver import expand_hour_spec
from ..pipeline.latest_runner import run_latest
from ..sources.aws_s3 import AWSS3Source
from ..sources.hafs_adapter import HAFSAdapter
from ..sources.noaa_nomads import NOAANOMADSSource
from ..queue.job_queue import loop_queue_for_model, model_queue_priority, render_queue_for_model
from .events import append_event, resolve_events_path
from .state import (
    JsonLineLogger,
    SchedulerStateStore,
    heartbeat_file_for_lane,
    scheduler_lane_for_model,
    state_file_for_lane,
    write_heartbeat,
)


logger = get_logger(__name__)


def _parse_iso(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def enumerate_candidate_cycles(
    model_cfg: Dict[str, Any],
    now_dt: datetime,
    lookback_cycles: int = 2,
) -> List[Tuple[str, datetime]]:
    """Enumerate recent candidate cycles using ONLY cycle hours defined in models.yaml (supports hourly)."""
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=timezone.utc)
    cycles_cfg = model_cfg.get("cycles")
    if isinstance(cycles_cfg, dict):
        cycle_hours = sorted(str(c).zfill(2) for c in cycles_cfg.keys())
    elif isinstance(cycles_cfg, list):
        cycle_hours = sorted(str(c).zfill(2) for c in cycles_cfg)
    else:
        cycle_hours = []
    if not cycle_hours:
        return []
    offset_min = int(model_cfg.get("availability_offset_min", 0))
    candidates: List[Tuple[str, datetime]] = []
    for day_offset in (0, 1, 2):
        d = (now_dt - timedelta(days=day_offset)).date()
        for ch in reversed(cycle_hours):
            cyc_dt = datetime(d.year, d.month, d.day, int(ch), 0, 0, tzinfo=timezone.utc)
            if cyc_dt <= now_dt:
                avail_dt = cyc_dt + timedelta(minutes=offset_min)
                if now_dt >= avail_dt:
                    candidates.append((f"{d.strftime('%Y%m%d')}_{ch}z", cyc_dt))
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[: max(1, int(lookback_cycles))]


def get_profile_hours_and_layers(
    model: str,
    model_cfg: Dict[str, Any],
    profile: str,
    settings_cfg: Dict[str, Any],
    cycle_id: Optional[str] = None,
) -> Tuple[List[int], List[str]]:
    """Resolve forecast hours and layer IDs for a model+profile from config."""
    prof_cfg = (settings_cfg.get("profiles") or {}).get(profile, {})
    active = list(model_cfg.get("active_layers") or [])
    if prof_cfg.get("layers_cap") and active:
        active = active[: int(prof_cfg["layers_cap"])]

    fsched = dict(model_cfg.get("forecast_hours") or {})
    by_cyc = model_cfg.get("hours_by_cycle") or {}
    if cycle_id and by_cyc:
        ch = str(cycle_id).split("_")[-1].lower().rstrip("z").zfill(2)
        if ch in by_cyc and isinstance(by_cyc[ch], dict):
            fsched = dict(by_cyc[ch])
    if fsched.get("ranges") or fsched.get("values"):
        hours = expand_hour_spec(fsched)
    else:
        start = int(fsched.get("start", 0))
        end = int(fsched.get("end", 24))
        step = int(fsched.get("step", 3))
        hours = list(range(start, end + 1, step))

    if profile == "smoke":
        active = active[:6]
        if model == "hrrr":
            hours = [h for h in [0, 6, 12] if h in hours] or hours[:3]
        elif model == "gfs":
            hours = [h for h in [0, 6, 24] if h in hours] or hours[:3]
        else:
            hours = hours[:3]
    elif profile == "demo":
        hours = [h for h in hours if h <= 24]
    elif prof_cfg.get("max_hour") is not None:
        mh = int(prof_cfg["max_hour"])
        hours = [h for h in hours if h <= mh]
    return hours, active



def _queue_supports_is_done(queue: Any) -> bool:
    """True when the queue implements a non-blocking per-handle is_done (real JobQueue backends)."""
    from ..queue.job_queue import JobQueue

    fn = getattr(type(queue), "is_done", None)
    return callable(fn) and fn is not JobQueue.is_done


class SchedulerRunner:
    """Polls available cycles/hours, calls latest_runner incrementally, and prunes old cycles."""

    def __init__(
        self,
        project_root: Path,
        now_fn: Optional[Callable[[], datetime]] = None,
        run_latest_fn: Optional[Callable[..., Dict[str, Any]]] = None,
        idx_checker: Optional[Callable[[str, str, int], bool]] = None,
        hafs_discoverer: Optional[Callable[[str, datetime], List[Dict[str, Any]]]] = None,
        lane: Optional[str] = None,
    ) -> None:
        """`lane` (hrrr/gfs/rrfs/hafs) gives this scheduler its own state + heartbeat file."""
        self.project_root = Path(project_root)
        self.lane = str(lane).strip().lower() if lane else None
        self.now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.run_latest_fn = run_latest_fn or run_latest
        self.idx_checker = idx_checker
        self.hafs_discoverer = hafs_discoverer

        self.settings_cfg = yaml.safe_load((self.project_root / "config" / "settings.yaml").read_text(encoding="utf-8")) or {}
        self.models_cfg = (yaml.safe_load((self.project_root / "config" / "models.yaml").read_text(encoding="utf-8")) or {}).get("models", {})
        self.sched_cfg = self.settings_cfg.get("scheduler", {})

        from ..core.config import get_runtime_env_config
        env_cfg = get_runtime_env_config(self.settings_cfg, project_root=self.project_root)
        if os.environ.get("SCRATCH_DIR"):
            state_dir = env_cfg.scratch_dir / "state"
            hb_file = state_dir / "heartbeat.json"
        else:
            state_dir = Path(self.sched_cfg.get("state_dir", "./data/state"))
            if not state_dir.is_absolute():
                state_dir = self.project_root / state_dir
            hb_file = Path(self.sched_cfg.get("heartbeat_file", "./data/state/heartbeat.json"))
            if not hb_file.is_absolute():
                hb_file = self.project_root / hb_file
        state_dir.mkdir(parents=True, exist_ok=True)
        self.state_store = SchedulerStateStore(state_file_for_lane(state_dir, self.lane))
        self.heartbeat_file = heartbeat_file_for_lane(hb_file, self.lane)

    def _default_idx_available(self, model: str, cycle_id: str, hour: int) -> bool:
        mcfg = self.models_cfg[model]
        date_s, cyc_z = cycle_id.split("_")
        cyc_s = cyc_z.rstrip("z").zfill(2)
        idx_pat = (mcfg.get("file_patterns") or {}).get("index", "")
        if not idx_pat:
            return False
        rel_idx = idx_pat.format(date=date_s, cycle=cyc_s, hour=int(hour))
        prim = (mcfg.get("sources") or {}).get("primary") or {}
        if prim.get("type") == "aws_s3":
            src = AWSS3Source(bucket_name=prim.get("bucket", ""), base_url=prim.get("base_url"), timeout=15)
            return src.check_availability(rel_idx)
        if prim.get("type") == "noaa_nomads":
            src = NOAANOMADSSource(base_url=prim.get("base_url", ""), timeout=15)
            return src.check_availability(rel_idx)
        return False

    def _discover_hafs(self, model: str, now_dt: datetime) -> List[Dict[str, Any]]:
        if self.hafs_discoverer is not None:
            return self.hafs_discoverer(model, now_dt)
        try:
            adapter = HAFSAdapter(model=model)
            return adapter.discover_recent_cycles(hours_back=48) or []
        except Exception:
            return []

    def prune_local_cycles(
        self,
        model: str,
        output_root: Path,
        dry_run: bool = False,
        now_dt: Optional[datetime] = None,
    ) -> List[Path]:
        """Prune old local cycle directories using models.yaml retention (days) + verified archive,
        never deleting latest.json target."""
        from ..storage.retention import RetentionManager, _parse_cycle_dt

        models_doc = yaml.safe_load((self.project_root / "config" / "models.yaml").read_text(encoding="utf-8")) or {}
        ret_cfg = models_doc.get("retention") or {}
        m_doc_cfg = (models_doc.get("models") or {}).get(model, {})
        keep_runs_cfg = m_doc_cfg.get("keep_runs") or (ret_cfg.get("models") or {}).get(model, {}).get("keep_runs")
        has_days_cfg = ("default_days" in ret_cfg) or ("days" in (ret_cfg.get("models") or {}).get(model, {}))
        ret_map = self.sched_cfg.get("retention_cycles", {})
        model_dir = output_root / model
        if not model_dir.exists():
            return []
        pruned: List[Path] = []
        arch_root = self.project_root / "data" / "archive"
        for ldir in sorted(p for p in model_dir.iterdir() if p.is_dir()):
            for rdir in sorted(p for p in ldir.iterdir() if p.is_dir()):
                for tdir in sorted(p for p in rdir.iterdir() if p.is_dir()):
                    latest_ptr = tdir / "latest.json"
                    protected: Optional[str] = None
                    if latest_ptr.exists():
                        try:
                            protected = json.loads(latest_ptr.read_text(encoding="utf-8")).get("run_id")
                        except Exception:
                            protected = None
                    cycles = sorted([d for d in tdir.iterdir() if d.is_dir()], key=lambda d: d.name, reverse=True)
                    if keep_runs_cfg is not None:
                        candidates = cycles[int(keep_runs_cfg):]
                    elif not has_days_cfg and ret_map:
                        keep_n = int(ret_map.get(model, ret_map.get("default", 4)))
                        candidates = cycles[keep_n:]
                    else:
                        keep_days = RetentionManager._get_keep_days(ret_cfg, model, default_days=3.0)
                        ref_dt = now_dt or (_parse_cycle_dt(cycles[0].name) if cycles else None) or datetime.now(timezone.utc)
                        cutoff_dt = ref_dt - timedelta(days=keep_days)
                        candidates = [d for d in cycles if (_parse_cycle_dt(d.name) is not None and _parse_cycle_dt(d.name) < cutoff_dt)]
                    for old_dir in candidates:
                        if protected and old_dir.name == protected:
                            continue
                        if not dry_run:
                            arch_dest = arch_root / model / ldir.name / rdir.name / tdir.name / old_dir.name
                            ok, _, _ = RetentionManager._archive_and_verify(old_dir, arch_dest)
                            if not ok:
                                continue
                            shutil.rmtree(old_dir, ignore_errors=True)
                        pruned.append(old_dir)
                        JsonLineLogger.emit(
                            event="retention_would_prune" if dry_run else "retention_pruned",
                            model=model,
                            cycle=old_dir.name,
                            layer=ldir.name,
                            now_dt=now_dt,
                            extra={"path": str(old_dir)},
                        )
        return pruned

    def run_once(
        self,
        models: Optional[Sequence[str]] = None,
        profile: str = "smoke",
        mode: str = "full",
        dry_run: bool = False,
        no_video: bool = True,
        cycles_override: Optional[Dict[str, List[str]]] = None,
        job_queue: Optional[Any] = None,
    ) -> Dict[str, Any]:
        now_dt = self.now_fn()
        if not dry_run:
            write_heartbeat(self.heartbeat_file, now_dt=now_dt)

        q_backend = str(os.environ.get("QUEUE_BACKEND") or (self.settings_cfg.get("queue") or {}).get("backend") or "local").strip().lower()
        if job_queue is not None or q_backend in ("redis", "celery"):
            return self._run_once_via_queue(
                models=models, profile=profile, mode=mode, dry_run=dry_run,
                no_video=no_video, cycles_override=cycles_override, job_queue=job_queue, now_dt=now_dt,
            )

        from ..core.config import get_runtime_env_config
        env_cfg = get_runtime_env_config(self.settings_cfg, project_root=self.project_root)

        _MODEL_PRIORITY = {"hrrr": 0, "hafsa": 1, "hafsb": 2, "rrfs": 3, "gfs": 4}
        if models:
            target_models = list(models)
        elif os.environ.get("PIPELINE_MODELS"):
            target_models = list(env_cfg.pipeline_models)
        else:
            target_models = list(self.sched_cfg.get("models") or env_cfg.pipeline_models)
        if models is None:
            target_models.sort(key=lambda m: _MODEL_PRIORITY.get(m, 99))
        lc_cfg = self.settings_cfg.get("lifecycle", {})
        backfill_n = int(os.environ.get("BACKFILL_CYCLES", lc_cfg.get("backfill_cycles", self.sched_cfg.get("cycles_lookback", 2))))
        lookback = max(1, backfill_n)
        max_attempts = int(self.sched_cfg.get("retry_max_attempts", 5))
        backoff_mins = list(self.sched_cfg.get("retry_backoff_min", [1, 2, 5, 10, 20]))
        from ..core.config import get_runtime_env_config
        env_cfg = get_runtime_env_config(self.settings_cfg, project_root=self.project_root)
        if os.environ.get("SCRATCH_DIR"):
            out_root = env_cfg.scratch_dir / "output"
            arch_root = env_cfg.scratch_dir / "archive"
            raw_root = env_cfg.scratch_dir / "raw"
        else:
            out_root = Path(self.settings_cfg.get("storage", {}).get("local_base_path", "./data/output"))
            if not out_root.is_absolute():
                out_root = self.project_root / out_root
            arch_root = Path(self.settings_cfg.get("archive", {}).get("local_base_path", "./data/archive"))
            if not arch_root.is_absolute():
                arch_root = self.project_root / arch_root
            raw_root = self.project_root / "data" / "raw"

        from ..storage.archive import ArchiveManager, write_model_runs_index
        from ..storage.s3_storage import build_s3_backend_from_settings

        s3_backend = None if dry_run else build_s3_backend_from_settings(self.settings_cfg)
        models_doc = yaml.safe_load((self.project_root / "config" / "models.yaml").read_text(encoding="utf-8")) or {}
        retention_cfg = models_doc.get("retention", {})
        if not dry_run and mode == "full":
            for _d in (out_root, raw_root, arch_root):
                _d.mkdir(parents=True, exist_ok=True)
            ArchiveManager.cleanup_and_archive(
                output_root=out_root, raw_root=raw_root, archive_root=arch_root,
                models_cfg=self.models_cfg, settings_cfg=self.settings_cfg,
                retention_cfg=retention_cfg, dry_run=False, s3_backend=s3_backend, now_dt=now_dt,
                state_file=self.state_store.state_path,
            )

        summary: Dict[str, Any] = {"ts": now_dt.isoformat(), "models": {}, "pruned": []}

        if not dry_run and mode == "full":
            disk_path = env_cfg.scratch_dir if env_cfg.scratch_dir.exists() else self.project_root
            free_gb = shutil.disk_usage(disk_path).free / (1024 ** 3)
            if free_gb < env_cfg.min_free_disk_gb:
                JsonLineLogger.emit(
                    event="low_disk_pause",
                    level="ERROR",
                    now_dt=now_dt,
                    extra={"free_gb": round(free_gb, 2), "min_free_disk_gb": env_cfg.min_free_disk_gb, "path": str(disk_path)},
                )
                summary["paused_low_disk"] = True
                return summary

        for model in target_models:
            mcfg = self.models_cfg.get(model)
            if not mcfg:
                continue

            if model in ("hafsa", "hafsb"):
                storms = self._discover_hafs(model, now_dt)
                if not storms:
                    self.state_store.set_model_status(model, "idle", now_dt=now_dt)
                    JsonLineLogger.emit(event="no_active_storm", model=model, now_dt=now_dt)
                    summary["models"][model] = {"status": "idle", "reason": "no_active_storm"}
                    continue

            if cycles_override and model in cycles_override:
                cand_cycles = [(c, now_dt) for c in cycles_override[model]]
            else:
                cand_cycles = enumerate_candidate_cycles(mcfg, now_dt, lookback_cycles=lookback)

            if not cand_cycles:
                JsonLineLogger.emit(event="no_eligible_cycle", model=model, now_dt=now_dt)
                summary["models"][model] = {"status": "waiting_offset", "cycles": []}
                continue

            hours, layer_ids = get_profile_hours_and_layers(model, mcfg, profile, self.settings_cfg)
            summary["models"][model] = {"cycles": {}}

            for cyc_id, _cyc_dt in cand_cycles:
                if self.state_store.is_cycle_complete(model, cyc_id):
                    JsonLineLogger.emit(event="cycle_already_complete_skip", model=model, cycle=cyc_id, now_dt=now_dt)
                    summary["models"][model]["cycles"][cyc_id] = "skipped_complete"
                    continue

                done_hours: List[int] = []
                perm_failed_hours: List[int] = []
                for h in hours:
                    # Check which layers still need work for this hour
                    todo_layers: List[str] = []
                    for lid in layer_ids:
                        ent = self.state_store.get_entry(model, cyc_id, h, lid)
                        if ent["status"] == "published":
                            continue
                        if ent["status"] == "failed" or int(ent["attempts"]) >= max_attempts:
                            continue
                        nra = _parse_iso(ent.get("next_retry_at"))
                        if nra is not None and now_dt < nra:
                            continue
                        todo_layers.append(lid)

                    if not todo_layers:
                        all_pub = all(
                            self.state_store.get_entry(model, cyc_id, h, lid)["status"] == "published"
                            for lid in layer_ids
                        )
                        if all_pub:
                            done_hours.append(h)
                        else:
                            perm_failed_hours.append(h)
                        continue

                    idx_ok = self.idx_checker(model, cyc_id, h) if self.idx_checker else self._default_idx_available(model, cyc_id, h)
                    if not idx_ok:
                        JsonLineLogger.emit(event="hour_not_available", model=model, cycle=cyc_id, hour=h, now_dt=now_dt)
                        continue

                    if dry_run:
                        JsonLineLogger.emit(
                            event="dry_run_would_process_hour",
                            model=model,
                            cycle=cyc_id,
                            hour=h,
                            now_dt=now_dt,
                            extra={"layers": todo_layers},
                        )
                        continue

                    t0 = time.perf_counter()
                    try:
                        rep = self.run_latest_fn(
                            project_root=self.project_root,
                            models=[model],
                            layers=todo_layers,
                            mode=mode,
                            profile=profile,
                            hours_override=[h],
                            cycle_override=cyc_id,
                            no_gif=True,
                            no_video=True,
                            progressive=True,
                            dry_run=False,
                        )
                        res_list = (rep or {}).get("results") if isinstance(rep, dict) else None
                        if isinstance(res_list, list) and (not res_list or all(r.get("status") == "FAILED" for r in res_list)):
                            reasons = "; ".join(str(r.get("reason") or "FAILED") for r in res_list) or "no results"
                            raise RuntimeError(f"All layers failed for {model} {cyc_id} f{h:03d}: {reasons}")
                        dur = time.perf_counter() - t0
                        status_by_lid = {r.get("layer"): r for r in (res_list or []) if isinstance(r, dict)}
                        for lid in todo_layers:
                            ent = self.state_store.get_entry(model, cyc_id, h, lid)
                            rinfo = status_by_lid.get(lid) or {}
                            rst = str(rinfo.get("status") or "")
                            if rst.startswith("SKIPPED"):
                                self.state_store.set_entry(
                                    model, cyc_id, h, lid, status="skipped", attempts=int(ent["attempts"]), now_dt=now_dt,
                                    last_error=str(rinfo.get("reason") or "skipped"),
                                )
                            elif rst == "FAILED":
                                self.state_store.set_entry(
                                    model, cyc_id, h, lid, status="failed", attempts=int(ent["attempts"]) + 1, now_dt=now_dt,
                                    last_error=str(rinfo.get("reason") or "FAILED"),
                                )
                            else:
                                self.state_store.set_entry(
                                    model, cyc_id, h, lid, status="published", attempts=int(ent["attempts"]) + 1, now_dt=now_dt
                                )
                        done_hours.append(h)
                        if mode == "full":
                            write_model_runs_index(out_root, model, mcfg, s3_backend=s3_backend, now_dt=now_dt)
                        JsonLineLogger.emit(
                            event="hour_rendered_published",
                            model=model,
                            cycle=cyc_id,
                            hour=h,
                            duration_s=dur,
                            now_dt=now_dt,
                        )
                    except Exception as exc:
                        dur = time.perf_counter() - t0
                        err_s = str(exc)
                        for lid in todo_layers:
                            ent = self.state_store.get_entry(model, cyc_id, h, lid)
                            att = int(ent["attempts"]) + 1
                            if att >= max_attempts:
                                self.state_store.set_entry(
                                    model, cyc_id, h, lid, status="failed", attempts=att, now_dt=now_dt, last_error=err_s
                                )
                            else:
                                wait_m = backoff_mins[min(att - 1, len(backoff_mins) - 1)]
                                nra_dt = now_dt + timedelta(minutes=int(wait_m))
                                self.state_store.set_entry(
                                    model,
                                    cyc_id,
                                    h,
                                    lid,
                                    status="pending",
                                    attempts=att,
                                    now_dt=now_dt,
                                    last_error=err_s,
                                    next_retry_at=nra_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                                )
                        JsonLineLogger.emit(
                            event="hour_failed",
                            level="ERROR",
                            model=model,
                            cycle=cyc_id,
                            hour=h,
                            duration_s=dur,
                            error=err_s,
                            now_dt=now_dt,
                        )

                # Check if cycle is COMPLETE (all hours done or permanently failed, and >=1 done)
                if not dry_run and done_hours and (len(done_hours) + len(perm_failed_hours) == len(hours)):
                    t_gif = time.perf_counter()
                    self.run_latest_fn(
                        project_root=self.project_root,
                        models=[model],
                        layers=layer_ids,
                        mode=mode,
                        profile=profile,
                        hours_override=done_hours,
                        cycle_override=cyc_id,
                        no_gif=False,
                        no_video=no_video,
                        dry_run=False,
                    )
                    self.state_store.mark_cycle_complete(model, cyc_id, now_dt=now_dt)
                    if mode == "full":
                        write_model_runs_index(out_root, model, mcfg, s3_backend=s3_backend, now_dt=now_dt)
                        ArchiveManager.cleanup_and_archive(
                            output_root=out_root, raw_root=raw_root, archive_root=arch_root,
                            models_cfg=self.models_cfg, settings_cfg=self.settings_cfg,
                            retention_cfg=retention_cfg, dry_run=False, s3_backend=s3_backend, now_dt=now_dt,
                        )
                        if self.settings_cfg.get("viewer", {}).get("interactive", False):
                            from ..outputs.demo_viewer import write_demo_viewer
                            write_demo_viewer(out_root, self.project_root, s3_backend=s3_backend)
                        if s3_backend is not None:
                            ArchiveManager.cleanup_verified_s3_cycle_local(
                                output_root=out_root,
                                raw_root=raw_root,
                                model_path=model,
                                run_id=cyc_id,
                            )
                    JsonLineLogger.emit(
                        event="cycle_complete_published",
                        model=model,
                        cycle=cyc_id,
                        duration_s=time.perf_counter() - t_gif,
                        now_dt=now_dt,
                    )
                    summary["models"][model]["cycles"][cyc_id] = "complete"
                else:
                    summary["models"][model]["cycles"][cyc_id] = f"in_progress ({len(done_hours)}/{len(hours)})"

            pruned = self.prune_local_cycles(model, out_root, dry_run=dry_run, now_dt=now_dt)
            summary["pruned"].extend(str(p) for p in pruned)

        if not dry_run:
            self.state_store.save()
        return summary

    def _run_once_via_queue(
        self,
        models: Optional[Sequence[str]] = None,
        profile: str = "full",
        mode: str = "full",
        dry_run: bool = False,
        no_video: bool = False,
        cycles_override: Optional[Dict[str, List[str]]] = None,
        job_queue: Optional[Any] = None,
        now_dt: Optional[datetime] = None,
    ) -> Dict[str, Any]:
        """Frame-level round-robin planner + incremental per-layer loop dispatch via JobQueue."""
        from ..queue.job_queue import JobSpec, build_job_queue, round_robin_interleave
        from ..queue.tasks import execute_frame_job, execute_loop_job
        from ..storage.archive import ArchiveManager, write_model_runs_index
        from ..storage.s3_storage import build_s3_backend_from_settings

        now_dt = now_dt or self.now_fn()
        queue = job_queue or build_job_queue(self.settings_cfg)
        from ..core.config import get_runtime_env_config
        env_cfg = get_runtime_env_config(self.settings_cfg, project_root=self.project_root)

        _MODEL_PRIORITY = {"hrrr": 0, "hafsa": 1, "hafsb": 2, "rrfs": 3, "gfs": 4}
        if models:
            target_models = list(models)
        elif os.environ.get("PIPELINE_MODELS"):
            target_models = list(env_cfg.pipeline_models)
        else:
            target_models = list(self.sched_cfg.get("models") or env_cfg.pipeline_models)
        if models is None:
            target_models.sort(key=lambda m: _MODEL_PRIORITY.get(m, 99))
        lc_cfg = self.settings_cfg.get("lifecycle", {})
        lookback = max(1, int(os.environ.get("BACKFILL_CYCLES", lc_cfg.get("backfill_cycles", 1))))
        max_attempts = int(self.sched_cfg.get("retry_max_attempts", 5))

        from ..core.config import get_runtime_env_config
        env_cfg = get_runtime_env_config(self.settings_cfg, project_root=self.project_root)
        if os.environ.get("SCRATCH_DIR"):
            out_root = env_cfg.scratch_dir / "output"
            arch_root = env_cfg.scratch_dir / "archive"
            raw_root = env_cfg.scratch_dir / "raw"
        else:
            out_root = Path(self.settings_cfg.get("storage", {}).get("local_base_path", "./data/output"))
            if not out_root.is_absolute():
                out_root = self.project_root / out_root
            arch_root = Path(self.settings_cfg.get("archive", {}).get("local_base_path", "./data/archive"))
            if not arch_root.is_absolute():
                arch_root = self.project_root / arch_root
            raw_root = self.project_root / "data" / "raw"
        s3_backend = None if dry_run else build_s3_backend_from_settings(self.settings_cfg)
        models_doc = yaml.safe_load((self.project_root / "config" / "models.yaml").read_text(encoding="utf-8")) or {}
        retention_cfg = models_doc.get("retention", {})
        if not dry_run and mode == "full":
            for _d in (out_root, raw_root, arch_root):
                _d.mkdir(parents=True, exist_ok=True)
            ArchiveManager.cleanup_and_archive(
                output_root=out_root, raw_root=raw_root, archive_root=arch_root,
                models_cfg=self.models_cfg, settings_cfg=self.settings_cfg,
                retention_cfg=retention_cfg, dry_run=False, s3_backend=s3_backend, now_dt=now_dt,
                state_file=self.state_store.state_path,
            )

        jobs_by_model: Dict[str, List[JobSpec]] = {}
        active_cycles: Dict[Tuple[str, str], Tuple[List[int], List[str]]] = {}
        layer_pending: Dict[Tuple[str, str, str], int] = {}
        layer_all_avail: Dict[Tuple[str, str, str], bool] = {}
        layer_hours: Dict[Tuple[str, str, str], List[int]] = {}
        summary: Dict[str, Any] = {"ts": now_dt.isoformat(), "backend": queue.backend_name(), "models": {}, "pruned": []}

        def _filter_layer_hours(mcfg_in: Dict[str, Any], lid_in: str, base_hrs: List[int]) -> List[int]:
            ov = (mcfg_in.get("layer_hour_overrides") or {}).get(lid_in) or {}
            l_start = int(ov.get("start", base_hrs[0] if base_hrs else 0))
            l_end = int(ov.get("end", base_hrs[-1] if base_hrs else 0))
            l_step = int(ov.get("step", 0))
            out = [h for h in base_hrs if l_start <= h <= l_end]
            if l_step > 1:
                out = [h for h in out if (h - l_start) % l_step == 0]
            return out

        for model in target_models:
            mcfg = self.models_cfg.get(model)
            if not mcfg:
                continue
            if model in ("hafsa", "hafsb"):
                storms = self._discover_hafs(model, now_dt)
                if not storms:
                    self.state_store.set_model_status(model, "idle", now_dt=now_dt)
                    summary["models"][model] = {"status": "idle", "reason": "no_active_storm"}
                    continue
                summary["models"][model] = {"storms": {}, "cycles": {}}
                for st_info in storms:
                    storm_id = str(st_info.get("storm_id") or "").lower()
                    cyc_id = str(st_info.get("cycle") or "")
                    if not storm_id or not cyc_id:
                        continue
                    state_model_key = f"{model}/{storm_id}"
                    if self.state_store.is_cycle_complete(state_model_key, cyc_id):
                        summary["models"][model]["cycles"][f"{storm_id}:{cyc_id}"] = "skipped_complete"
                        continue
                    self.state_store.set_model_status(model, "running", now_dt=now_dt)
                    hours, layer_ids = get_profile_hours_and_layers(model, mcfg, profile, self.settings_cfg, cycle_id=cyc_id)
                    active_cycles[(state_model_key, cyc_id)] = (hours, layer_ids)
                    avail_fn = self.idx_checker or self._default_idx_available
                    avail_hours = [h for h in hours if avail_fn(model, cyc_id, h)]
                    for lid in layer_ids:
                        l_hrs = _filter_layer_hours(mcfg, lid, hours)
                        l_avail = [h for h in l_hrs if h in avail_hours]
                        layer_all_avail[(state_model_key, cyc_id, lid)] = (len(l_avail) == len(l_hrs) and len(l_hrs) >= 2)
                        layer_hours[(state_model_key, cyc_id, lid)] = l_hrs
                        layer_pending[(state_model_key, cyc_id, lid)] = 0
                        for h in l_avail:
                            ent = self.state_store.get_entry(state_model_key, cyc_id, h, lid)
                            if ent["status"] in ("published", "skipped", "failed") or int(ent["attempts"]) >= max_attempts:
                                continue
                            self.state_store.set_entry(state_model_key, cyc_id, h, lid, status="pending", attempts=int(ent["attempts"]), now_dt=now_dt)
                            layer_pending[(state_model_key, cyc_id, lid)] += 1
                            jobs_by_model.setdefault(state_model_key, []).append(
                                JobSpec(
                                    job_id=f"frame:{model}:{storm_id}:{cyc_id}:{h:03d}:{lid}",
                                    job_type="frame",
                                    model=state_model_key,
                                    cycle=cyc_id,
                                    hour=h,
                                    layer=lid,
                                    profile=profile,
                                    mode=mode,
                                    queue_name=render_queue_for_model(model),
                                )
                            )
                continue
            cand_cycles = [(c, now_dt) for c in cycles_override[model]] if (cycles_override and model in cycles_override) else enumerate_candidate_cycles(mcfg, now_dt, lookback_cycles=lookback)
            summary["models"][model] = {"cycles": {}}
            for cyc_id, _ in cand_cycles:
                if self.state_store.is_cycle_complete(model, cyc_id):
                    summary["models"][model]["cycles"][cyc_id] = "skipped_complete"
                    continue
                self.state_store.set_model_status(model, "running", now_dt=now_dt)
                hours, layer_ids = get_profile_hours_and_layers(model, mcfg, profile, self.settings_cfg, cycle_id=cyc_id)
                active_cycles[(model, cyc_id)] = (hours, layer_ids)
                avail_fn = self.idx_checker or self._default_idx_available
                avail_hours = [h for h in hours if avail_fn(model, cyc_id, h)]
                if avail_hours and not dry_run:
                    append_event(
                        resolve_events_path(self.project_root, self.settings_cfg),
                        "data_available",
                        model=model,
                        cycle=cyc_id,
                        now_dt=now_dt,
                        available_hours_count=len(avail_hours),
                        max_hour=max(avail_hours),
                    )
                for lid in layer_ids:
                    l_hrs = _filter_layer_hours(mcfg, lid, hours)
                    l_avail = [h for h in l_hrs if h in avail_hours]
                    layer_all_avail[(model, cyc_id, lid)] = (len(l_avail) == len(l_hrs) and len(l_hrs) >= 2)
                    layer_hours[(model, cyc_id, lid)] = l_hrs
                    layer_pending[(model, cyc_id, lid)] = 0
                for h in avail_hours:
                    for lid in layer_ids:
                        if h not in layer_hours[(model, cyc_id, lid)]:
                            continue
                        ent = self.state_store.get_entry(model, cyc_id, h, lid)
                        if ent["status"] in ("published", "skipped", "failed") or int(ent["attempts"]) >= max_attempts:
                            continue
                        self.state_store.set_entry(model, cyc_id, h, lid, status="pending", attempts=int(ent["attempts"]), now_dt=now_dt)
                        layer_pending[(model, cyc_id, lid)] += 1
                        jobs_by_model.setdefault(model, []).append(
                            JobSpec(
                                job_id=f"frame:{model}:{cyc_id}:{h:03d}:{lid}",
                                job_type="frame",
                                model=model,
                                cycle=cyc_id,
                                hour=h,
                                layer=lid,
                                profile=profile,
                                mode=mode,
                                queue_name=render_queue_for_model(model),
                            )
                        )

        # Stale backlog replacement: if a newer cycle of a model has available hours, supersede older incomplete cycles
        # unless the older cycle is actively progressing (e.g. HRRR f048 mid-run).
        supersede_stale_min = float((self.settings_cfg.get("scheduler") or {}).get("supersede_stale_minutes", 60.0))
        superseded_pairs: List[Tuple[str, str]] = []
        for model in target_models:
            if model in ("hafsa", "hafsb"):
                continue
            model_cycles = sorted(
                [cid for (m, cid) in active_cycles if m == model],
                reverse=True,
            )
            if len(model_cycles) > 1:
                newest_cid = model_cycles[0]
                newest_has_pending = any(
                    layer_pending.get((model, newest_cid, lid), 0) > 0
                    for lid in active_cycles[(model, newest_cid)][1]
                )
                if newest_has_pending:
                    for stale_cid in model_cycles[1:]:
                        stale_hrs, stale_lids = active_cycles[(model, stale_cid)]
                        max_hr = max(stale_hrs) if stale_hrs else 0
                        eff_stale_min = max(supersede_stale_min, 120.0) if max_hr > 18 else supersede_stale_min
                        if self.state_store.is_cycle_actively_progressing(
                            model, stale_cid, now_dt=now_dt, stale_minutes=eff_stale_min
                        ):
                            summary["models"][model]["cycles"][stale_cid] = "active_progress_kept"
                            continue
                        active_cycles.pop((model, stale_cid))
                        for lid in stale_lids:
                            layer_pending.pop((model, stale_cid, lid), None)
                            layer_hours.pop((model, stale_cid, lid), None)
                            layer_all_avail.pop((model, stale_cid, lid), None)
                            for h in stale_hrs:
                                ent = self.state_store.get_entry(model, stale_cid, h, lid)
                                if ent["status"] not in ("published", "skipped"):
                                    self.state_store.set_entry(
                                        model, stale_cid, h, lid, status="skipped",
                                        attempts=int(ent["attempts"]), now_dt=now_dt,
                                        last_error=f"superseded_by_{newest_cid}",
                                    )
                        self.state_store.mark_cycle_superseded(model, stale_cid, newest_cid, now_dt=now_dt)
                        self.state_store.mark_cycle_complete(model, stale_cid, now_dt=now_dt)
                        superseded_pairs.append((model, stale_cid))
                        if model in jobs_by_model:
                            jobs_by_model[model] = [j for j in jobs_by_model[model] if j.cycle != stale_cid]
                        summary["models"][model]["cycles"][stale_cid] = f"superseded_by_{newest_cid}"

        interleaved = round_robin_interleave(jobs_by_model)
        summary["enqueued_frames"] = len(interleaved)
        if dry_run:
            return summary

        from ..queue.tasks import execute_finalize_cycle_job, set_local_finalize_counter, set_local_loop_counter

        backend_name = queue.backend_name()
        redis_url = str(
            os.environ.get("CELERY_BROKER_URL")
            or os.environ.get("REDIS_URL")
            or (self.settings_cfg.get("queue") or {}).get("redis_url")
            or ""
        )
        redis_conn = getattr(queue, "conn", None)
        if redis_conn is None and backend_name in ("redis", "celery") and redis_url:
            import redis as _redis_mod

            redis_conn = _redis_mod.Redis.from_url(redis_url)

        if redis_conn is not None and superseded_pairs:
            for sup_model, sup_cid in superseded_pairs:
                redis_conn.set(f"superseded:{sup_model}:{sup_cid}", "1", ex=86400)

        loop_meta_by_layer: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        for (model, cyc_id, lid), pend_cnt in layer_pending.items():
            if pend_cnt > 0 and layer_all_avail.get((model, cyc_id, lid)):
                ckey = f"loop_rem:{model}:{cyc_id}:{lid}"
                if redis_conn is not None:
                    redis_conn.set(ckey, pend_cnt, ex=86400)
                    redis_conn.delete(f"loop_dispatched:{model}:{cyc_id}:{lid}")
                else:
                    set_local_loop_counter(ckey, pend_cnt)
                loop_meta_by_layer[(model, cyc_id, lid)] = {
                    "counter_key": ckey,
                    "hours": layer_hours[(model, cyc_id, lid)],
                    "backend": backend_name,
                    "redis_url": redis_url,
                }

        finalize_meta_by_cycle: Dict[Tuple[str, str], Dict[str, Any]] = {}
        for (model, cyc_id), (hours, layer_ids) in active_cycles.items():
            base_model = model.split("/")[0]
            mcfg = self.models_cfg.get(base_model, {})
            region = str(mcfg.get("default_region", "CONUS_mercator"))
            model_path = model
            expected_layers = {lid: list(layer_hours.get((model, cyc_id, lid), hours)) for lid in layer_ids}
            frame_cnt = sum(int(layer_pending.get((model, cyc_id, lid), 0)) for lid in layer_ids)
            loop_cnt = sum(
                1 for lid in layer_ids
                if len(expected_layers[lid]) >= 2
                and layer_all_avail.get((model, cyc_id, lid), False)
                and (
                    int(layer_pending.get((model, cyc_id, lid), 0)) > 0
                    or all(
                        self.state_store.get_entry(model, cyc_id, h, lid)["status"] == "published"
                        for h in expected_layers[lid]
                    )
                )
            )
            all_hours_ready = all(layer_all_avail.get((model, cyc_id, lid), False) for lid in layer_ids)
            total_ops = frame_cnt + loop_cnt
            fkey = f"finalize_rem:{model_path}:{cyc_id}"
            expected_spec = {
                "model_path": model_path,
                "region": region,
                "layers": expected_layers,
                "no_video": bool(no_video),
            }
            if redis_conn is not None:
                redis_conn.set(fkey, max(1, total_ops), ex=86400)
                redis_conn.delete(f"finalize_dispatched:{fkey}")
                redis_conn.delete(f"finalize_notify:{model_path}:{cyc_id}")
            else:
                set_local_finalize_counter(fkey, max(1, total_ops))
            finalize_meta_by_cycle[(model, cyc_id)] = {
                "counter_key": fkey,
                "expected_spec": expected_spec,
                "backend": backend_name,
                "redis_url": redis_url,
                "total_ops": total_ops,
                "all_hours_ready": all_hours_ready,
            }

        # Persist active cycle + pending entries immediately so run_status.py reflects the current run
        self.state_store.save()

        from ..queue.tasks import execute_download_hour_job, execute_hour_batch_job

        dispatched_loops: set[Tuple[str, str, str]] = set()
        if backend_name in ("redis", "celery"):
            # Separate download (queue=download) and batch-render (queue=render: decode once, render all layers per hour)
            # Ordered by model priority (hrrr first, gfs last)
            hour_groups: Dict[Tuple[str, str, int], List[str]] = {}
            for j in interleaved:
                hour_groups.setdefault((j.model, j.cycle, int(j.hour)), []).append(j.layer)

            sorted_groups = sorted(
                hour_groups.items(),
                key=lambda kv: (_MODEL_PRIORITY.get(kv[0][0].split("/")[0], 99), kv[0][1], kv[0][2]),
            )
            dl_handles = [
                queue.enqueue(
                    JobSpec(
                        job_id=f"dl:{mk}:{cyc}:{hr:03d}",
                        job_type="download",
                        model=mk,
                        cycle=cyc,
                        layer=",".join(lids),
                        hour=hr,
                        profile=profile,
                        mode=mode,
                        queue_name="download",
                        priority=model_queue_priority(mk),
                    ),
                    execute_download_hour_job,
                    str(self.project_root),
                    mk,
                    cyc,
                    hr,
                    lids,
                    profile,
                    mode,
                )
                for (mk, cyc, hr), lids in sorted_groups
            ]
            # Chain download hour N -> render hour N: each hour's batch render is enqueued the moment
            # its download finishes, instead of waiting for every download of the pass.
            def _enqueue_batch(group_key: Tuple[str, str, int], lids: List[str]) -> Any:
                mk, cyc, hr = group_key
                return queue.enqueue(
                    JobSpec(
                        job_id=f"batch:{mk}:{cyc}:{hr:03d}",
                        job_type="frame",
                        model=mk,
                        cycle=cyc,
                        layer=",".join(lids),
                        hour=hr,
                        profile=profile,
                        mode=mode,
                        queue_name=render_queue_for_model(mk),
                        priority=model_queue_priority(mk),
                    ),
                    execute_hour_batch_job,
                    str(self.project_root),
                    mk,
                    cyc,
                    hr,
                    lids,
                    profile,
                    mode,
                    {lid: loop_meta_by_layer[(mk, cyc, lid)] for lid in lids if (mk, cyc, lid) in loop_meta_by_layer},
                    finalize_meta_by_cycle.get((mk, cyc)),
                )

            batch_handles: List[Any] = []
            if dl_handles and _queue_supports_is_done(queue):
                pending_dl = list(zip(sorted_groups, dl_handles))
                while pending_dl:
                    still_waiting = []
                    for (gkey, glids), dl_h in pending_dl:
                        if queue.is_done(dl_h):
                            batch_handles.append(_enqueue_batch(gkey, glids))
                        else:
                            still_waiting.append(((gkey, glids), dl_h))
                    if still_waiting and len(still_waiting) == len(pending_dl):
                        time.sleep(0.5)
                    pending_dl = still_waiting
            else:
                if dl_handles:
                    queue.wait_all(dl_handles)
                batch_handles = [_enqueue_batch(gkey, glids) for gkey, glids in sorted_groups]
            for job, rep, exc in queue.wait_all(batch_handles):
                lids_in_batch = hour_groups[(job.model, job.cycle, int(job.hour))]
                if exc is not None:
                    for lid in lids_in_batch:
                        ent = self.state_store.get_entry(job.model, job.cycle, int(job.hour), lid)
                        self.state_store.set_entry(
                            job.model, job.cycle, int(job.hour), lid,
                            status="failed", attempts=int(ent["attempts"]) + 1, now_dt=now_dt, last_error=str(exc),
                        )
                else:
                    res_list = (rep or {}).get("results") if isinstance(rep, dict) else []
                    by_lid = {str(r.get("layer")): r for r in res_list if isinstance(r, dict)}
                    for lid in lids_in_batch:
                        ent = self.state_store.get_entry(job.model, job.cycle, int(job.hour), lid)
                        rinfo = by_lid.get(lid, {})
                        rst = str(rinfo.get("status") or "")
                        if rst.startswith("SKIPPED"):
                            self.state_store.set_entry(
                                job.model, job.cycle, int(job.hour), lid,
                                status="skipped", attempts=int(ent["attempts"]), now_dt=now_dt,
                                last_error=str(rinfo.get("reason") or "skipped"),
                            )
                        elif rst in ("FAILED", "QC_FAILED", "PAUSED_LOW_DISK"):
                            self.state_store.set_entry(
                                job.model, job.cycle, int(job.hour), lid,
                                status="failed", attempts=int(ent["attempts"]) + 1, now_dt=now_dt,
                                last_error=str(rinfo.get("reason") or rst),
                            )
                        else:
                            self.state_store.set_entry(
                                job.model, job.cycle, int(job.hour), lid,
                                status="published", attempts=int(ent["attempts"]) + 1, now_dt=now_dt,
                            )
                        if (job.model, job.cycle, lid) in loop_meta_by_layer and redis_conn is not None:
                            if redis_conn.get(f"loop_dispatched:{job.model}:{job.cycle}:{lid}"):
                                dispatched_loops.add((job.model, job.cycle, lid))
        else:
            handles = [
                queue.enqueue(
                    j,
                    execute_frame_job,
                    str(self.project_root),
                    j.model,
                    j.cycle,
                    j.hour,
                    j.layer,
                    j.profile,
                    j.mode,
                    loop_meta_by_layer.get((j.model, j.cycle, j.layer)),
                    finalize_meta_by_cycle.get((j.model, j.cycle)),
                )
                for j in interleaved
            ]
            for job, rep, exc in queue.wait_all(handles):
                ent = self.state_store.get_entry(job.model, job.cycle, int(job.hour), job.layer)
                if exc is not None:
                    self.state_store.set_entry(job.model, job.cycle, int(job.hour), job.layer, status="failed", attempts=int(ent["attempts"]) + 1, now_dt=now_dt, last_error=str(exc))
                else:
                    if isinstance(rep, dict) and rep.get("loop_dispatched"):
                        dispatched_loops.add((job.model, job.cycle, job.layer))
                    res_list = (rep or {}).get("results") if isinstance(rep, dict) else []
                    rst = str((res_list[0] if res_list else {}).get("status") or "")
                    if rst.startswith("SKIPPED"):
                        self.state_store.set_entry(job.model, job.cycle, int(job.hour), job.layer, status="skipped", attempts=int(ent["attempts"]), now_dt=now_dt, last_error=str((res_list[0] if res_list else {}).get("reason") or "skipped"))
                    elif rst == "FAILED":
                        self.state_store.set_entry(job.model, job.cycle, int(job.hour), job.layer, status="failed", attempts=int(ent["attempts"]) + 1, now_dt=now_dt, last_error=str((res_list[0] if res_list else {}).get("reason") or "FAILED"))
                    else:
                        self.state_store.set_entry(job.model, job.cycle, int(job.hour), job.layer, status="published", attempts=int(ent["attempts"]) + 1, now_dt=now_dt)
        self.state_store.save()

        # Incremental loop jobs: fallback for layers whose frames were already done before this run
        loop_handles = []
        for (model, cyc_id), (hours, layer_ids) in active_cycles.items():
            for lid in layer_ids:
                if (model, cyc_id, lid) in dispatched_loops:
                    continue
                pub_hrs = [
                    h for h in hours
                    if self.state_store.get_entry(model, cyc_id, h, lid)["status"] == "published"
                ]
                done_or_skip = all(
                    self.state_store.get_entry(model, cyc_id, h, lid)["status"] in ("published", "skipped", "failed")
                    for h in hours
                )
                if done_or_skip and len(pub_hrs) >= 2:
                    lj = JobSpec(
                        job_id=f"loop:{model}:{cyc_id}:{lid}",
                        job_type="loop",
                        model=model,
                        cycle=cyc_id,
                        layer=lid,
                        hours=pub_hrs,
                        profile=profile,
                        mode=mode,
                        queue_name=loop_queue_for_model(model),
                    )
                    loop_handles.append(
                        queue.enqueue(
                            lj,
                            execute_loop_job,
                            str(self.project_root),
                            model,
                            cyc_id,
                            lid,
                            pub_hrs,
                            profile,
                            mode,
                            finalize_meta_by_cycle.get((model, cyc_id)),
                        )
                    )
        if loop_handles:
            queue.wait_all(loop_handles)
        summary["enqueued_loops"] = len(dispatched_loops) + len(loop_handles)

        # Wait for atomic finalize job per cycle (only when jobs were enqueued or all frames already published)
        summary["finalized"] = {}
        for (model, cyc_id), fmeta in finalize_meta_by_cycle.items():
            model_path = fmeta["expected_spec"]["model_path"]
            layers_map = fmeta["expected_spec"]["layers"]
            all_published = all(
                self.state_store.get_entry(model, cyc_id, h, lid)["status"] == "published"
                for lid, hrs in layers_map.items()
                for h in hrs
            )
            if not fmeta.get("all_hours_ready", True):
                summary["finalized"][f"{model}:{cyc_id}"] = {"status": "WAITING_MISSING_HOURS"}
                continue
            if fmeta["total_ops"] == 0:
                if not all_published:
                    continue
                fin_res = execute_finalize_cycle_job(
                    str(self.project_root), model, cyc_id, fmeta["expected_spec"], profile=profile, mode=mode
                )
            elif redis_conn is not None and backend_name in ("redis", "celery"):
                nkey = f"finalize_notify:{model_path}:{cyc_id}"
                popped = None
                deadline = time.monotonic() + 1800
                while time.monotonic() < deadline:
                    try:
                        popped = redis_conn.blpop(nkey, timeout=15)
                        if popped:
                            break
                    except Exception as r_exc:
                        if "Timeout" in type(r_exc).__name__ or "timed out" in str(r_exc).lower():
                            continue
                        raise
                fin_res = json.loads(popped[1].decode("utf-8")) if popped else {"status": "TIMEOUT"}
            else:
                fin_res = {"status": "LOCAL_DONE"}
            summary["finalized"][f"{model}:{cyc_id}"] = fin_res
            if fin_res.get("status") == "FINALIZED":
                self.state_store.mark_cycle_complete(model, cyc_id, now_dt=now_dt)
                summary["models"][model]["cycles"][cyc_id] = "complete"
            elif fin_res.get("status") == "FAILED_INCOMPLETE":
                summary["models"][model]["cycles"][cyc_id] = f"incomplete ({len(fin_res.get('missing', []))} missing)"
        self.state_store.save()
        return summary

    def check_models_in_lane(self, models: Optional[Sequence[str]]) -> None:
        """Refuse to run models that belong to another lane (their state would be split)."""
        if not self.lane:
            return
        if not models:
            raise ValueError(f"Scheduler lane {self.lane!r} requires --model")
        foreign = [m for m in models if scheduler_lane_for_model(m) != self.lane]
        if foreign:
            raise ValueError(f"Models {foreign} do not belong to scheduler lane {self.lane!r}")

    def _start_heartbeat_thread(self, interval_s: float = 60.0) -> None:
        """Keep the heartbeat fresh while a long pass waits on workers (process liveness)."""
        import threading

        def _beat() -> None:
            while True:
                try:
                    write_heartbeat(self.heartbeat_file)
                except Exception as exc:  # never kill the scheduler over a heartbeat write
                    logger.warning("Heartbeat write failed: %s", exc)
                time.sleep(interval_s)

        threading.Thread(target=_beat, name=f"heartbeat-{self.lane or 'all'}", daemon=True).start()

    def run_loop(self, **kwargs: Any) -> None:
        poll_min = float(os.environ.get("SCHEDULER_POLL_MIN") or self.sched_cfg.get("poll_interval_min", 10))
        poll_s = max(10.0, poll_min * 60.0)
        self.check_models_in_lane(kwargs.get("models"))
        self._start_heartbeat_thread()
        while True:
            try:
                self.run_once(**kwargs)
            except Exception as exc:
                # One failed pass must not kill this model's scheduler; the next poll retries.
                logger.exception("Scheduler pass failed (lane=%s): %s", self.lane or "all", exc)
            time.sleep(poll_s)
