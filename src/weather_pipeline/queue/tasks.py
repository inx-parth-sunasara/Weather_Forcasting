"""Picklable worker tasks executed by LocalJobQueue, Redis/RQ, or Celery workers."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..scheduler.events import append_event, resolve_events_path
from .job_queue import loop_queue_for_model, model_queue_priority

logger = logging.getLogger(__name__)

_LOCAL_LOCK = threading.Lock()
_LOCAL_COUNTERS: Dict[str, int] = {}
_LOCAL_FINALIZE_DISPATCHED: set[str] = set()
_LOCAL_FINALIZE_FAILED: Dict[str, List[str]] = {}
_LOCAL_FINALIZE_SEEN: Dict[str, set[str]] = {}


def set_local_loop_counter(counter_key: str, count: int) -> None:
    """Initialize an in-memory atomic counter for local/test queues."""
    with _LOCAL_LOCK:
        _LOCAL_COUNTERS[counter_key] = int(count)


def set_local_finalize_counter(counter_key: str, count: int) -> None:
    """Initialize an in-memory atomic cycle-finalize counter for local/test queues."""
    with _LOCAL_LOCK:
        _LOCAL_COUNTERS[counter_key] = int(count)
        _LOCAL_FINALIZE_DISPATCHED.discard(counter_key)
        _LOCAL_FINALIZE_FAILED.pop(counter_key, None)
        _LOCAL_FINALIZE_SEEN.pop(counter_key, None)


def _resolve_model_path(model: str, expected_spec: Optional[Dict[str, Any]] = None) -> str:
    if expected_spec and expected_spec.get("model_path"):
        return str(expected_spec["model_path"])
    return model


def _is_cycle_superseded(
    project_root_str: str,
    model: str,
    cycle: str,
    redis_url: Optional[str] = None,
) -> bool:
    """Return True if (model, cycle) has been marked superseded in Redis or scheduler_state.json."""
    url = str(redis_url or os.environ.get("CELERY_BROKER_URL") or os.environ.get("REDIS_URL") or "").strip()
    if url:
        try:
            import redis

            conn = redis.Redis.from_url(url)
            if conn.get(f"superseded:{model}:{cycle}"):
                return True
        except Exception:
            pass
    try:
        from ..core.config import get_runtime_env_config, load_yaml
        from ..scheduler.state import SchedulerStateStore, state_file_for_model

        project_root = Path(project_root_str)
        settings_cfg = load_yaml(project_root / "config" / "settings.yaml")
        env_cfg = get_runtime_env_config(settings_cfg, project_root=project_root)
        st = SchedulerStateStore(state_file_for_model(env_cfg.state_dir, model))
        if st.is_cycle_superseded(model, cycle):
            return True
    except Exception:
        pass
    return False


def _safe_emit_event(project_root: Path, event: str, **kwargs: Any) -> None:
    try:
        append_event(resolve_events_path(project_root), event, **kwargs)
    except Exception:
        pass


def _record_cycle_failure(finalize_meta: Optional[Dict[str, Any]], label: str) -> None:
    if not finalize_meta:
        return
    counter_key = str(finalize_meta.get("counter_key") or "")
    if not counter_key:
        return
    backend = str(finalize_meta.get("backend") or "local").lower()
    redis_url = str(finalize_meta.get("redis_url") or os.environ.get("REDIS_URL") or "").strip()
    if backend in ("redis", "celery") and redis_url:
        try:
            import redis

            conn = redis.Redis.from_url(redis_url)
            fkey = f"{counter_key}:failed"
            conn.rpush(fkey, label)
            conn.expire(fkey, 86400)
            return
        except Exception:
            pass
    with _LOCAL_LOCK:
        _LOCAL_FINALIZE_FAILED.setdefault(counter_key, []).append(label)


def _tick_cycle_finalize(
    project_root_str: str,
    model: str,
    cycle: str,
    finalize_meta: Optional[Dict[str, Any]],
    profile: str,
    mode: str,
    decrement: int = 1,
    task_token: Optional[str] = None,
) -> Optional[str]:
    """Atomically decrement cycle finalize counter (idempotent per task_token); dispatch finalize once when rem <= 0."""
    if not finalize_meta or decrement <= 0:
        return None
    if _is_cycle_superseded(project_root_str, model, cycle, redis_url=finalize_meta.get("redis_url")):
        return None
    counter_key = str(finalize_meta.get("counter_key") or "")
    expected_spec = dict(finalize_meta.get("expected_spec") or {})
    if not counter_key:
        return None
    backend = str(finalize_meta.get("backend") or "local").lower()
    redis_url = str(finalize_meta.get("redis_url") or os.environ.get("REDIS_URL") or "").strip()

    if backend in ("redis", "celery") and redis_url:
        import redis

        conn = redis.Redis.from_url(redis_url)
        if task_token:
            seen_key = f"{counter_key}:seen"
            added = int(conn.sadd(seen_key, task_token))
            conn.expire(seen_key, 86400)
            if added == 0:
                return None
        rem = int(conn.decrby(counter_key, decrement))
        if rem > 0:
            return None
        done_key = f"finalize_dispatched:{counter_key}"
        if not conn.set(done_key, "1", nx=True, ex=86400):
            return None
        if backend == "celery":
            from .celery_app import task_execute_finalize_cycle_job

            res = task_execute_finalize_cycle_job.apply_async(
                args=(project_root_str, model, cycle, expected_spec, profile, mode),
                queue=loop_queue_for_model(model),
                priority=model_queue_priority(model),
            )
            return str(res.id)
        import rq
        from .job_queue import sanitize_job_id

        q = rq.Queue("loop", connection=conn, default_timeout=int(finalize_meta.get("job_timeout", 900)))
        job = q.enqueue(
            execute_finalize_cycle_job,
            project_root_str,
            model,
            cycle,
            expected_spec,
            profile,
            mode,
            job_id=sanitize_job_id(f"finalize:{counter_key}"),
        )
        return str(job.id)

    with _LOCAL_LOCK:
        if counter_key not in _LOCAL_COUNTERS:
            return None
        if task_token:
            seen = _LOCAL_FINALIZE_SEEN.setdefault(counter_key, set())
            if task_token in seen:
                return None
            seen.add(task_token)
        _LOCAL_COUNTERS[counter_key] -= decrement
        rem = _LOCAL_COUNTERS[counter_key]
        if rem > 0 or counter_key in _LOCAL_FINALIZE_DISPATCHED:
            return None
        _LOCAL_FINALIZE_DISPATCHED.add(counter_key)

    execute_finalize_cycle_job(
        project_root_str=project_root_str,
        model=model,
        cycle=cycle,
        expected_spec=expected_spec,
        profile=profile,
        mode=mode,
    )
    return f"local-finalize-{model}-{cycle}"


def _dispatch_immediate_loop(
    project_root_str: str,
    model: str,
    cycle: str,
    layer: str,
    loop_meta: Dict[str, Any],
    profile: str,
    mode: str,
    finalize_meta: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Atomically decrement layer counter and enqueue execute_loop_job when rem == 0."""
    counter_key = str(loop_meta.get("counter_key") or "")
    hours = [int(h) for h in (loop_meta.get("hours") or [])]
    if not counter_key or len(hours) < 2:
        return None
    backend = str(loop_meta.get("backend") or "local").lower()
    redis_url = str(loop_meta.get("redis_url") or os.environ.get("REDIS_URL") or "").strip()

    if backend in ("redis", "celery") and redis_url:
        import redis

        conn = redis.Redis.from_url(redis_url)
        rem = int(conn.decr(counter_key))
        if rem != 0:
            return None
        done_key = f"loop_dispatched:{model}:{cycle}:{layer}"
        if not conn.set(done_key, "1", nx=True, ex=86400):
            return None
        if backend == "celery":
            from .celery_app import task_execute_loop_job

            res = task_execute_loop_job.apply_async(
                args=(project_root_str, model, cycle, layer, hours, profile, mode, finalize_meta),
                queue=loop_queue_for_model(model),
                priority=model_queue_priority(model),
            )
            return str(res.id)
        import rq
        from .job_queue import sanitize_job_id

        q = rq.Queue("loop", connection=conn, default_timeout=int(loop_meta.get("job_timeout", 900)))
        job = q.enqueue(
            execute_loop_job,
            project_root_str,
            model,
            cycle,
            layer,
            hours,
            profile,
            mode,
            finalize_meta,
            job_id=sanitize_job_id(f"loop:{model}:{cycle}:{layer}"),
        )
        return str(job.id)

    with _LOCAL_LOCK:
        if counter_key not in _LOCAL_COUNTERS:
            return None
        _LOCAL_COUNTERS[counter_key] -= 1
        rem = _LOCAL_COUNTERS[counter_key]
    if rem == 0:
        execute_loop_job(
            project_root_str,
            model,
            cycle,
            layer,
            hours,
            profile=profile,
            mode=mode,
            finalize_meta=finalize_meta,
        )
        return f"local-loop-{model}-{cycle}-{layer}"
    return None


def _get_s3_and_paths(project_root: Path, mode: str) -> tuple[Any, Path, Path, Dict[str, Any]]:
    from ..core.config import get_runtime_env_config, load_yaml
    from ..storage.s3_storage import build_s3_backend_from_settings

    settings_cfg = load_yaml(project_root / "config" / "settings.yaml")
    env_cfg = get_runtime_env_config(settings_cfg, project_root=project_root)
    out_root = project_root / "data" / "review" if mode == "verify" else (env_cfg.scratch_dir / "output")
    raw_root = env_cfg.scratch_dir / "raw"
    s3_backend = build_s3_backend_from_settings(settings_cfg) if mode == "full" else None
    return s3_backend, out_root, raw_root, settings_cfg


def execute_download_hour_job(
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layers: List[str],
    profile: str = "full",
    mode: str = "full",
) -> Dict[str, Any]:
    """Download byte-range GRIB slices for one (model, cycle, hour) on the download worker."""
    from ..core.config import get_runtime_env_config, load_config, load_yaml
    from ..ingestion.download_manager import DownloadManager
    from ..pipeline.latest_runner import (
        _required_hours_for_frame,
        load_pipeline_layers,
        required_queries_for_layer_hour,
    )
    from ..sources.aws_s3 import AWSS3Source
    from ..sources.fallback import SourceManager
    from ..sources.noaa_nomads import NOAANOMADSSource

    project_root = Path(project_root_str)
    if _is_cycle_superseded(project_root_str, model, cycle):
        return {"status": "SUPERSEDED", "model": model, "cycle": cycle, "hour": int(hour)}

    _t0 = time.monotonic()
    _safe_emit_event(project_root, "job_start", job_type="download", model=model, cycle=cycle, hour=int(hour))
    settings_cfg = load_yaml(project_root / "config" / "settings.yaml")
    env_cfg = get_runtime_env_config(settings_cfg, project_root=project_root)
    settings = load_config(project_root / "config")
    pipeline_layers = load_pipeline_layers(project_root / "config")
    base_model = model.split("/")[0]
    mcfg = settings.models[base_model]
    raw_dir = env_cfg.scratch_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check MIN_FREE_DISK_GB before downloading
    import shutil
    free_gb = shutil.disk_usage(env_cfg.scratch_dir).free / (1024 ** 3)
    if free_gb < env_cfg.min_free_disk_gb:
        _safe_emit_event(
            project_root, "failure", job_type="download", model=model, cycle=cycle, hour=int(hour),
            error=f"PAUSED_LOW_DISK free={free_gb:.2f}GB min={env_cfg.min_free_disk_gb}GB",
        )
        return {"status": "PAUSED_LOW_DISK", "free_gb": round(free_gb, 2), "min_gb": env_cfg.min_free_disk_gb}

    src_prim_cfg = mcfg["sources"]["primary"]
    src_fb_cfg = mcfg["sources"].get("fallback")
    src_prim = (
        NOAANOMADSSource(base_url=src_prim_cfg["base_url"])
        if src_prim_cfg.get("type") == "noaa_nomads"
        else AWSS3Source(bucket_name=src_prim_cfg["bucket"])
    )
    src_fb = (
        NOAANOMADSSource(base_url=src_fb_cfg["base_url"])
        if isinstance(src_fb_cfg, dict) and src_fb_cfg.get("base_url")
        else None
    )
    dm = DownloadManager(source_manager=SourceManager(primary=src_prim, fallback=src_fb), raw_cache_dir=raw_dir)
    date_str, cyc_z = cycle.split("_", 1)
    cyc_str = cyc_z.rstrip("zZ").zfill(2)

    q_by_h: Dict[int, Dict[tuple[str, Optional[str], Optional[str]], Dict[str, Any]]] = {}
    for lid in layers:
        lcfg = pipeline_layers.get(lid) or {}
        deps = _required_hours_for_frame(base_model, lcfg, int(hour))
        for q in required_queries_for_layer_hour(base_model, lid, lcfg, int(hour)):
            target_h = int(q.pop("__extra_hour", hour))
            if base_model == "hrrr" and lcfg.get("hrrr_stream"):
                q["stream"] = str(lcfg["hrrr_stream"])
            elif base_model == "rrfs" and lcfg.get("rrfs_stream"):
                q["stream"] = str(lcfg["rrfs_stream"])
            key = (q["var"], q["level"], q.get("ftime"))
            q_by_h.setdefault(target_h, {})[key] = q
        for dh in deps:
            if dh != int(hour) and dh not in q_by_h:
                for q in required_queries_for_layer_hour(base_model, lid, lcfg, int(dh)):
                    target_h = int(q.pop("__extra_hour", dh))
                    key = (q["var"], q["level"], q.get("ftime"))
                    q_by_h.setdefault(target_h, {})[key] = q

    downloaded_files: List[str] = []
    fpats = mcfg.get("file_patterns") or {}
    grib_pat = str(fpats.get("grib") or "")
    idx_pat = str(fpats.get("index") or "")
    try:
        for hr, qd in sorted(q_by_h.items()):
            by_stream: Dict[str, List[Dict[str, Any]]] = {}
            for q in qd.values():
                st = str(q.get("stream") or "default")
                by_stream.setdefault(st, []).append(q)
            for st_name, st_queries in by_stream.items():
                if base_model == "hrrr" and st_name != "default":
                    rel_grib = grib_pat.replace("wrfsfc", st_name).format(date=date_str, cycle=cyc_str, hour=int(hr))
                    rel_idx = idx_pat.replace("wrfsfc", st_name).format(date=date_str, cycle=cyc_str, hour=int(hr))
                elif base_model == "rrfs" and st_name != "default":
                    rel_grib = grib_pat.replace("prslev", st_name).format(date=date_str, cycle=cyc_str, hour=int(hr))
                    rel_idx = idx_pat.replace("prslev", st_name).format(date=date_str, cycle=cyc_str, hour=int(hr))
                else:
                    rel_grib = grib_pat.format(date=date_str, cycle=cyc_str, hour=int(hr))
                    rel_idx = idx_pat.format(date=date_str, cycle=cyc_str, hour=int(hr))
                res_map = dm.download_hour_fields(
                    model=base_model,
                    date=date_str,
                    cycle=cyc_str,
                    forecast_hour=int(hr),
                    relative_grib_path=rel_grib,
                    relative_idx_path=rel_idx,
                    queries=st_queries,
                )
                downloaded_files.extend(str(p) for p in res_map.values())
    except Exception as exc:
        _safe_emit_event(
            project_root, "failure", job_type="download", model=model, cycle=cycle, hour=int(hour),
            error=str(exc),
        )
        raise
    dl_s = time.monotonic() - _t0
    raw_bytes = sum(Path(fp).stat().st_size for fp in downloaded_files if Path(fp).is_file())
    _safe_emit_event(
        project_root, "job_end", job_type="download", model=model, cycle=cycle, hour=int(hour),
        status="DOWNLOADED", duration_s=round(dl_s, 3), download_s=round(dl_s, 3),
        raw_mb=round(raw_bytes / (1024 * 1024), 4),
    )
    return {"status": "DOWNLOADED", "model": model, "cycle": cycle, "hour": int(hour), "files": downloaded_files}


def execute_hour_batch_job(
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layers: List[str],
    profile: str = "full",
    mode: str = "full",
    loop_metas_by_layer: Optional[Dict[str, Dict[str, Any]]] = None,
    finalize_meta: Optional[Dict[str, Any]] = None,
    is_final_attempt: bool = True,
) -> Dict[str, Any]:
    """Decode once and render ALL layers for one (model, cycle, hour) in a single batch job."""
    from ..core.config import load_yaml
    from ..pipeline.latest_runner import run_latest

    project_root = Path(project_root_str)
    if _is_cycle_superseded(project_root_str, model, cycle, redis_url=(finalize_meta or {}).get("redis_url")):
        return {"status": "SUPERSEDED", "model": model, "cycle": cycle, "hour": int(hour), "results": []}

    _t0 = time.monotonic()
    _safe_emit_event(project_root, "job_start", job_type="batch", model=model, cycle=cycle, hour=int(hour))
    base_model = model.split("/")[0]
    storm_id = model.split("/", 1)[1] if "/" in model else None
    try:
        rep = run_latest(
            project_root=project_root,
            models=[base_model],
            layers=list(layers),
            mode=mode,
            profile=profile,
            hours_override=[int(hour)],
            cycle_override=cycle,
            storm_overrides={base_model: storm_id} if storm_id else None,
            no_gif=True,
            no_video=True,
            update_pointers=False,
            progressive=True,
            in_process=True,
            skip_lock=True,
            dry_run=False,
        )
        res_list = (rep or {}).get("results") if isinstance(rep, dict) else []
        by_layer = {str(r.get("layer")): r for r in res_list if isinstance(r, dict)}
        s3_backend, out_root, _, _ = _get_s3_and_paths(project_root, mode)
        models_cfg = load_yaml(project_root / "config" / "models.yaml").get("models", {})
        region = models_cfg.get(base_model, {}).get("default_region", "CONUS_mercator")
        model_path = _resolve_model_path(model, (finalize_meta or {}).get("expected_spec"))

        png_count = 0
        png_bytes = 0
        dl_s = sum(float(r.get("dl_s") or 0.0) for r in res_list if isinstance(r, dict))
        decode_s = sum(float(r.get("extract_s") or r.get("decode_s") or 0.0) for r in res_list if isinstance(r, dict))
        draw_s = sum(float(r.get("render_s") or r.get("ren_s") or 0.0) for r in res_list if isinstance(r, dict))

        for lid in layers:
            rinfo = by_layer.get(lid, {})
            rst = str(rinfo.get("status") or "")
            if rst in ("FAILED", "QC_FAILED", "PAUSED_LOW_DISK"):
                _record_cycle_failure(finalize_meta, f"{lid}:f{int(hour):03d}:{rst}")
                _safe_emit_event(
                    project_root, "failure", job_type="batch", model=model, cycle=cycle,
                    hour=int(hour), layer=lid, error=str(rinfo.get("reason") or rst),
                )
            else:
                rel_png = f"{model_path}/{lid}/{region}/single/{cycle}/f{int(hour):03d}.png"
                local_png = out_root / rel_png
                if local_png.exists():
                    png_count += 1
                    png_bytes += local_png.stat().st_size
                    if mode == "full" and s3_backend is not None:
                        s3_backend.save_artifact(local_png, rel_png, cache_control=s3_backend.cache_control_immutable)

            lmeta = (loop_metas_by_layer or {}).get(lid)
            if lmeta:
                try:
                    _dispatch_immediate_loop(
                        project_root_str, model, cycle, lid, lmeta, profile, mode, finalize_meta=finalize_meta
                    )
                except Exception as exc:
                    logger.warning("Immediate loop dispatch failed for %s %s %s: %s", model, cycle, lid, exc)

            _tick_cycle_finalize(
                project_root_str, model, cycle, finalize_meta, profile, mode,
                decrement=1, task_token=f"frame:{lid}:{int(hour):03d}",
            )
        wall_s = time.monotonic() - _t0
        if decode_s == 0.0 and draw_s == 0.0:
            draw_s = wall_s
        _safe_emit_event(
            project_root, "job_end", job_type="batch", model=model, cycle=cycle, hour=int(hour),
            status="OK", duration_s=round(wall_s, 3), download_s=round(dl_s, 3),
            decode_s=round(decode_s, 3), draw_s=round(draw_s, 3),
            png_count=png_count, png_mb=round(png_bytes / (1024 * 1024), 4),
        )
        return rep
    except Exception as exc:
        _safe_emit_event(
            project_root, "failure", job_type="batch", model=model, cycle=cycle, hour=int(hour),
            error=str(exc),
        )
        if is_final_attempt:
            for lid in layers:
                _record_cycle_failure(finalize_meta, f"{lid}:f{int(hour):03d}:EXCEPTION")
                lmeta = (loop_metas_by_layer or {}).get(lid)
                if lmeta:
                    try:
                        _dispatch_immediate_loop(
                            project_root_str, model, cycle, lid, lmeta, profile, mode, finalize_meta=finalize_meta
                        )
                    except Exception:
                        pass
                _tick_cycle_finalize(
                    project_root_str, model, cycle, finalize_meta, profile, mode,
                    decrement=1, task_token=f"frame:{lid}:{int(hour):03d}",
                )
        raise


def execute_frame_job(
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layer: str,
    profile: str = "full",
    mode: str = "full",
    loop_meta: Optional[Dict[str, Any]] = None,
    finalize_meta: Optional[Dict[str, Any]] = None,
    is_final_attempt: bool = True,
) -> Dict[str, Any]:
    """Render and upload a single PNG frame only. Never writes pointers or deletes local/raw files."""
    from ..core.config import load_yaml
    from ..pipeline.latest_runner import run_latest

    project_root = Path(project_root_str)
    if _is_cycle_superseded(project_root_str, model, cycle, redis_url=(finalize_meta or {}).get("redis_url")):
        return {"status": "SUPERSEDED", "model": model, "cycle": cycle, "hour": int(hour), "layer": layer, "results": []}

    _t0 = time.monotonic()
    _safe_emit_event(project_root, "job_start", job_type="frame", model=model, cycle=cycle, hour=int(hour), layer=layer)
    base_model = model.split("/")[0]
    storm_id = model.split("/", 1)[1] if "/" in model else None
    try:
        rep = run_latest(
            project_root=project_root,
            models=[base_model],
            layers=[layer],
            mode=mode,
            profile=profile,
            hours_override=[int(hour)],
            cycle_override=cycle,
            storm_overrides={base_model: storm_id} if storm_id else None,
            no_gif=True,
            no_video=True,
            update_pointers=False,
            progressive=True,
            in_process=True,
            skip_lock=True,
            dry_run=False,
        )
        res_list = (rep or {}).get("results") if isinstance(rep, dict) else []
        r0 = res_list[0] if res_list else {}
        rst = str(r0.get("status") or "")
        s3_backend, out_root, _, _ = _get_s3_and_paths(project_root, mode)
        models_cfg = load_yaml(project_root / "config" / "models.yaml").get("models", {})
        region = models_cfg.get(base_model, {}).get("default_region", "CONUS_mercator")
        model_path = _resolve_model_path(model, (finalize_meta or {}).get("expected_spec"))
        rel_png = f"{model_path}/{layer}/{region}/single/{cycle}/f{int(hour):03d}.png"
        local_png = out_root / rel_png
        png_count = 0
        png_bytes = 0
        if rst in ("FAILED", "QC_FAILED", "PAUSED_LOW_DISK"):
            _record_cycle_failure(finalize_meta, f"{layer}:f{int(hour):03d}:{rst}")
            _safe_emit_event(
                project_root, "failure", job_type="frame", model=model, cycle=cycle,
                hour=int(hour), layer=layer, error=str(r0.get("reason") or rst),
            )
        else:
            if local_png.exists():
                png_count = 1
                png_bytes = local_png.stat().st_size
                if mode == "full" and s3_backend is not None:
                    s3_backend.save_artifact(local_png, rel_png, cache_control=s3_backend.cache_control_immutable)

        if loop_meta:
            try:
                loop_id = _dispatch_immediate_loop(
                    project_root_str, model, cycle, layer, loop_meta, profile, mode, finalize_meta=finalize_meta
                )
                if loop_id and isinstance(rep, dict):
                    rep["loop_dispatched"] = loop_id
            except Exception as exc:
                logger.warning("Immediate loop dispatch failed for %s %s %s: %s", model, cycle, layer, exc)

        _tick_cycle_finalize(
            project_root_str, model, cycle, finalize_meta, profile, mode,
            decrement=1, task_token=f"frame:{layer}:{int(hour):03d}",
        )
        wall_s = time.monotonic() - _t0
        dl_s = float(r0.get("dl_s") or 0.0)
        decode_s = float(r0.get("extract_s") or r0.get("decode_s") or 0.0)
        draw_s = float(r0.get("render_s") or r0.get("ren_s") or 0.0)
        if decode_s == 0.0 and draw_s == 0.0:
            draw_s = wall_s
        _safe_emit_event(
            project_root, "job_end", job_type="frame", model=model, cycle=cycle, hour=int(hour), layer=layer,
            status=rst or "OK", duration_s=round(wall_s, 3), download_s=round(dl_s, 3),
            decode_s=round(decode_s, 3), draw_s=round(draw_s, 3),
            png_count=png_count, png_mb=round(png_bytes / (1024 * 1024), 4),
        )
        return rep
    except Exception as exc:
        _safe_emit_event(
            project_root, "failure", job_type="frame", model=model, cycle=cycle,
            hour=int(hour), layer=layer, error=str(exc),
        )
        if is_final_attempt:
            _record_cycle_failure(finalize_meta, f"{layer}:f{int(hour):03d}:EXCEPTION")
            if loop_meta:
                try:
                    _dispatch_immediate_loop(
                        project_root_str, model, cycle, layer, loop_meta, profile, mode, finalize_meta=finalize_meta
                    )
                except Exception:
                    pass
            _tick_cycle_finalize(
                project_root_str, model, cycle, finalize_meta, profile, mode,
                decrement=1, task_token=f"frame:{layer}:{int(hour):03d}",
            )
        raise


def execute_loop_job(
    project_root_str: str,
    model: str,
    cycle: str,
    layer: str,
    hours: List[int],
    profile: str = "full",
    mode: str = "full",
    finalize_meta: Optional[Dict[str, Any]] = None,
    is_final_attempt: bool = True,
) -> Dict[str, Any]:
    """Build and upload one layer's GIF/MP4 + manifest.json. Never writes pointers or deletes local/raw."""
    from ..core.config import load_yaml
    from ..pipeline.latest_runner import run_latest

    project_root = Path(project_root_str)
    if _is_cycle_superseded(project_root_str, model, cycle, redis_url=(finalize_meta or {}).get("redis_url")):
        return {"status": "SUPERSEDED", "model": model, "cycle": cycle, "layer": layer}

    _t0 = time.monotonic()
    logger.info("Loop job start: %s %s %s (%d hours)", model, cycle, layer, len(hours))
    _safe_emit_event(project_root, "job_start", job_type="loop", model=model, cycle=cycle, layer=layer)
    base_model = model.split("/")[0]
    storm_id = model.split("/", 1)[1] if "/" in model else None
    try:
        rep = run_latest(
            project_root=project_root,
            models=[base_model],
            layers=[layer],
            mode=mode,
            profile=profile,
            hours_override=[int(h) for h in hours],
            cycle_override=cycle,
            storm_overrides={base_model: storm_id} if storm_id else None,
            no_gif=False,
            no_video=False,
            update_pointers=False,
            progressive=True,
            in_process=True,
            skip_lock=True,
            dry_run=False,
        )
        s3_backend, out_root, _, _ = _get_s3_and_paths(project_root, mode)
        models_cfg = load_yaml(project_root / "config" / "models.yaml").get("models", {})
        region = models_cfg.get(base_model, {}).get("default_region", "CONUS_mercator")
        model_path = _resolve_model_path(model, (finalize_meta or {}).get("expected_spec"))
        base_rel = f"{model_path}/{layer}/{region}"
        gdir = out_root / base_rel / "gif" / cycle
        vdir = out_root / base_rel / "video" / cycle
        gif_files = sorted(gdir.glob("*.gif")) if gdir.is_dir() else []
        mp4_files = sorted(vdir.glob("*.mp4")) if vdir.is_dir() else []
        if mode == "full" and s3_backend is not None:
            asset_rels = [f"{base_rel}/gif/{cycle}/{p.name}" for p in gif_files] + [
                f"{base_rel}/video/{cycle}/{p.name}" for p in mp4_files
            ]
            manifest_rel = f"{base_rel}/single/{cycle}/manifest.json"
            s3_backend.publish_run(
                local_output_root=out_root,
                asset_rel_paths=asset_rels,
                manifest_rel_path=manifest_rel,
                pointer_rel_paths=(),
            )
        _tick_cycle_finalize(
            project_root_str, model, cycle, finalize_meta, profile, mode,
            decrement=1, task_token=f"loop:{layer}",
        )
        wall_s = time.monotonic() - _t0
        res_list = (rep or {}).get("results") if isinstance(rep, dict) else []
        enc_s = sum(float(r.get("gif_s") or 0.0) for r in res_list if isinstance(r, dict)) or wall_s
        gif_bytes = sum(p.stat().st_size for p in gif_files if p.is_file())
        mp4_bytes = sum(p.stat().st_size for p in mp4_files if p.is_file())
        _safe_emit_event(
            project_root, "job_end", job_type="loop", model=model, cycle=cycle, layer=layer,
            status="OK", duration_s=round(wall_s, 3), encode_s=round(enc_s, 3),
            gif_count=len(gif_files), gif_mb=round(gif_bytes / (1024 * 1024), 4),
            mp4_count=len(mp4_files), mp4_mb=round(mp4_bytes / (1024 * 1024), 4),
        )
        return rep
    except Exception as exc:
        _safe_emit_event(
            project_root, "failure", job_type="loop", model=model, cycle=cycle, layer=layer, error=str(exc)
        )
        if is_final_attempt:
            _record_cycle_failure(finalize_meta, f"{layer}:loop:EXCEPTION")
            _tick_cycle_finalize(
                project_root_str, model, cycle, finalize_meta, profile, mode,
                decrement=1, task_token=f"loop:{layer}",
            )
        raise


def _notify_finalize_done(model_path: str, cycle: str, result: Dict[str, Any]) -> None:
    redis_url = (os.environ.get("CELERY_BROKER_URL") or os.environ.get("REDIS_URL") or "").strip()
    if not redis_url:
        return
    try:
        import redis

        conn = redis.Redis.from_url(redis_url)
        nkey = f"finalize_notify:{model_path}:{cycle}"
        conn.rpush(nkey, json.dumps(result))
        conn.expire(nkey, 3600)
    except Exception:
        pass


def execute_finalize_cycle_job(
    project_root_str: str,
    model: str,
    cycle: str,
    expected_spec: Dict[str, Any],
    profile: str = "full",
    mode: str = "full",
) -> Dict[str, Any]:
    """Finalize one (model, storm, cycle) after ALL frame and loop jobs finish.

    Order:
      1. Verify all expected PNG/GIF/MP4/manifest exist and passed QC (no missing/failed frames).
      2. Verify every expected object on S3 (count + size).
      3. Write runs.json + runs_index.json (keep_runs=12, tag old runs if S3_EXPIRE_MODE=tag).
      4. Write latest.json LAST.
      5. Mark cycle complete in scheduler_state.json and delete local raw & cycle outputs.
    """
    from ..core.config import get_runtime_env_config, load_yaml
    from ..pipeline.latest_runner import read_old_latest_cycle, update_pointers_if_valid
    from ..scheduler.state import SchedulerStateStore, state_file_for_model
    from ..storage.archive import ArchiveManager, manage_s3_runs_index, resolve_keep_runs, write_model_runs_index
    from ..storage.local_storage import LocalStorageBackend

    project_root = Path(project_root_str)
    if _is_cycle_superseded(project_root_str, model, cycle):
        return {"status": "SUPERSEDED", "model": model, "cycle": cycle, "finalized": False}
    _t0_fin = time.monotonic()
    _safe_emit_event(project_root, "job_start", job_type="finalize", model=model, cycle=cycle)
    s3_backend, out_root, raw_root, settings_cfg = _get_s3_and_paths(project_root, mode)
    env_cfg = get_runtime_env_config(settings_cfg, project_root=project_root)
    models_cfg = load_yaml(project_root / "config" / "models.yaml").get("models", {})

    model_path = str(expected_spec.get("model_path") or model)
    region = str(expected_spec.get("region") or models_cfg.get(model, {}).get("default_region", "CONUS_mercator"))
    layers_map: Dict[str, List[int]] = {
        str(lid): [int(h) for h in hrs]
        for lid, hrs in (expected_spec.get("layers") or {}).items()
    }
    no_video = bool(expected_spec.get("no_video", False))

    missing: List[str] = []
    all_asset_rels: List[str] = []
    manifest_rels: List[str] = []
    layer_payloads: List[tuple[str, List[str], List[str], List[str], Dict[str, Any]]] = []

    for lid, hrs in layers_map.items():
        base_rel = f"{model_path}/{lid}/{region}"
        sdir = out_root / base_rel / "single" / cycle
        gdir = out_root / base_rel / "gif" / cycle
        vdir = out_root / base_rel / "video" / cycle
        layer_missing: List[str] = []

        frame_names: List[str] = []
        for h in hrs:
            fn = f"f{h:03d}.png"
            rel_png = f"{base_rel}/single/{cycle}/{fn}"
            if (sdir / fn).is_file():
                frame_names.append(fn)
                all_asset_rels.append(rel_png)
            else:
                layer_missing.append(rel_png)

        mpath = sdir / "manifest.json"
        if not mpath.is_file():
            layer_missing.append(f"{base_rel}/single/{cycle}/manifest.json")
            missing.extend(layer_missing)
            continue
        try:
            mdata = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception:
            layer_missing.append(f"{base_rel}/single/{cycle}/manifest.json (invalid json)")
            missing.extend(layer_missing)
            continue
        summ = mdata.get("summary", mdata)
        if summ.get("qc_passed") is not True or int(summ.get("frames_failed", 0)) > 0:
            layer_missing.append(f"{lid}:qc_failed_or_frames_failed")
            missing.extend(layer_missing)
            continue

        gif_names: List[str] = []
        video_names: List[str] = []
        if len(hrs) >= 2:
            if gdir.is_dir():
                gif_names = [p.name for p in sorted(gdir.glob("*.gif"))]
            if not gif_names:
                layer_missing.append(f"{base_rel}/gif/{cycle}/*.gif")
            else:
                all_asset_rels.extend(f"{base_rel}/gif/{cycle}/{gn}" for gn in gif_names)
            if not no_video:
                if vdir.is_dir():
                    video_names = [p.name for p in sorted(vdir.glob("*.mp4"))]
                if not video_names:
                    layer_missing.append(f"{base_rel}/video/{cycle}/*.mp4")
                else:
                    all_asset_rels.extend(f"{base_rel}/video/{cycle}/{vn}" for vn in video_names)

        if layer_missing:
            missing.extend(layer_missing)
            continue

        manifest_rels.append(f"{base_rel}/single/{cycle}/manifest.json")
        layer_payloads.append((lid, frame_names, gif_names, video_names, mdata))

    if missing and not layer_payloads:
        logger.error("Finalize %s %s aborted (no complete layers): %s", model_path, cycle, missing)
        res = {
            "status": "FAILED_INCOMPLETE",
            "model": model,
            "model_path": model_path,
            "cycle": cycle,
            "missing": missing,
            "published_layers": [],
        }
        _notify_finalize_done(model_path, cycle, res)
        return res
    if missing:
        logger.warning(
            "Finalize %s %s partial: publishing %d complete layer(s); missing/failed: %s",
            model_path, cycle, len(layer_payloads), missing,
        )

    # Verify all expected objects on S3 before touching runs_index.json or latest.json
    if mode == "full" and s3_backend is not None:
        s3_backend.verify_uploaded_objects(out_root, all_asset_rels + manifest_rels)

    # Write runs.json + latest.json locally and upload pointers (runs_index.json before latest.json)
    any_advanced = False
    latest_ptrs_to_upload: List[str] = []
    runs_ptrs_to_upload: List[str] = []

    for lid, frame_names, gif_names, video_names, mdata in layer_payloads:
        base_rel = f"{model_path}/{lid}/{region}"
        old_cyc = read_old_latest_cycle(out_root, model_path, lid, region, s3_backend=s3_backend)
        should_advance = old_cyc == "none" or cycle >= old_cyc
        if s3_backend is None:
            if update_pointers_if_valid(
                out_root, model_path, lid, region, cycle,
                frame_names, gif_names, mdata, True, s3_backend=None, video_names=video_names,
            ):
                any_advanced = True
            continue

        # S3 mode: write runs.json first
        LocalStorageBackend.write_runs_index(
            type_dir=out_root / base_rel / "single",
            model=model_path, layer=lid, region=region, output_type="single", expected_frames=len(frame_names),
        )
        runs_ptrs_to_upload.append(f"{base_rel}/single/runs.json")
        if gif_names:
            LocalStorageBackend.write_runs_index(
                type_dir=out_root / base_rel / "gif",
                model=model_path, layer=lid, region=region, output_type="gif", expected_frames=len(gif_names),
            )
            runs_ptrs_to_upload.append(f"{base_rel}/gif/runs.json")
        if video_names:
            LocalStorageBackend.write_runs_index(
                type_dir=out_root / base_rel / "video",
                model=model_path, layer=lid, region=region, output_type="video", expected_frames=len(video_names),
            )
            runs_ptrs_to_upload.append(f"{base_rel}/video/runs.json")

        if should_advance:
            any_advanced = True
            LocalStorageBackend.write_latest_pointer(
                pointer_path=out_root / base_rel / "single" / "latest.json",
                model=model_path, layer=lid, region=region, output_type="single",
                run_id=cycle, available_frames=frame_names, status="complete",
            )
            latest_ptrs_to_upload.append(f"{base_rel}/single/latest.json")
            if gif_names:
                LocalStorageBackend.write_latest_pointer(
                    pointer_path=out_root / base_rel / "gif" / "latest.json",
                    model=model_path, layer=lid, region=region, output_type="gif",
                    run_id=cycle, available_frames=gif_names, status="complete",
                )
                latest_ptrs_to_upload.append(f"{base_rel}/gif/latest.json")
            if video_names:
                LocalStorageBackend.write_latest_pointer(
                    pointer_path=out_root / base_rel / "video" / "latest.json",
                    model=model_path, layer=lid, region=region, output_type="video",
                    run_id=cycle, available_frames=video_names, status="complete",
                )
                latest_ptrs_to_upload.append(f"{base_rel}/video/latest.json")

    if mode == "full" and s3_backend is not None:
        # Upload runs.json -> runs_index.json (with 12-run retention & tagging) -> latest.json LAST
        if runs_ptrs_to_upload:
            s3_backend.publish_run(
                local_output_root=out_root,
                asset_rel_paths=(),
                manifest_rel_path=None,
                pointer_rel_paths=runs_ptrs_to_upload,
            )
        keep_n = resolve_keep_runs(models_cfg.get(model.split("/")[0]))
        manage_s3_runs_index(
            s3_backend=s3_backend,
            model_path=model_path,
            keep_runs=keep_n,
            new_runs=[{"cycle": cycle, "status": "complete", "layer_count": len(layer_payloads)}],
            latest_run_id=cycle if any_advanced else None,
        )
        if latest_ptrs_to_upload:
            s3_backend.publish_run(
                local_output_root=out_root,
                asset_rel_paths=(),
                manifest_rel_path=None,
                pointer_rel_paths=latest_ptrs_to_upload,
            )

        # Mark cycle complete in state store
        state_dir = env_cfg.scratch_dir / "state"
        store = SchedulerStateStore(state_file_for_model(state_dir, model))
        store.mark_cycle_complete(model, cycle)
        store.save()

        # Delete local cycle outputs and cycle raw GRIB/.idx files AFTER S3 verification & pointers succeed (only if all layers complete)
        # FUTURE: If raw reprocessing from archived GRIBs is needed later, stage raw to s3://<bucket>/raw/ before deleting here.
        if not missing:
            base_model = model.split("/")[0]
            date_part, cyc_part = cycle.split("_", 1)
            hh_part = cyc_part.rstrip("zZ").zfill(2)
            raw_dirs = [raw_root / base_model / date_part / cyc_part]
            if hh_part != cyc_part:
                raw_dirs.append(raw_root / base_model / date_part / hh_part)
            if "/" in model:
                storm_part = model.split("/", 1)[1]
                raw_dirs.append(raw_root / f"{base_model}_{storm_part}" / date_part / cyc_part)
            # For HAFS multi-storm cycles, only delete shared raw dir if no other storm for this cycle is still pending
            other_storm_active = False
            if "/" in model:
                for m_key, m_cycles in (store.data.get("models") or {}).items():
                    if m_key.startswith(f"{base_model}/") and m_key != model:
                        if cycle in (m_cycles or {}) and not store.is_cycle_complete(m_key, cycle):
                            other_storm_active = True
                            break
            raw_files: List[Path] = []
            if not other_storm_active:
                for rdir in raw_dirs:
                    if rdir.is_dir():
                        raw_files.extend(rdir.rglob("*.grib2"))
                        raw_files.extend(rdir.rglob("*.grb2"))
                        raw_files.extend(rdir.rglob("*.idx"))
            ArchiveManager.cleanup_verified_s3_cycle_local(
                output_root=out_root,
                raw_root=raw_root,
                model_path=model_path,
                run_id=cycle,
                raw_files=raw_files,
            )
    else:
        if mode == "full" and model in models_cfg:
            write_model_runs_index(out_root, model, models_cfg[model], s3_backend=None)
            arch_root = env_cfg.scratch_dir / "archive"
            retention_cfg = (load_yaml(project_root / "config" / "models.yaml") or {}).get("retention", {})
            ArchiveManager.cleanup_and_archive(
                output_root=out_root,
                raw_root=raw_root,
                archive_root=arch_root,
                models_cfg=models_cfg,
                settings_cfg=settings_cfg,
                retention_cfg=retention_cfg,
                dry_run=False,
                s3_backend=None,
            )
            if not missing:
                state_dir = env_cfg.scratch_dir / "state"
                store = SchedulerStateStore(state_file_for_model(state_dir, model))
                store.mark_cycle_complete(model, cycle)
                store.save()
                # Delete local raw GRIB/.idx files for this finalized cycle (keep output_root in local mode)
                date_part, cyc_part = cycle.split("_", 1)
                hh_part = cyc_part.rstrip("zZ").zfill(2)
                raw_cycle_dir = raw_root / model_path / date_part / hh_part
                if raw_cycle_dir.is_dir():
                    for rf in list(raw_cycle_dir.rglob("*.grib2")) + list(raw_cycle_dir.rglob("*.grb2")) + list(raw_cycle_dir.rglob("*.idx")):
                        rf.unlink(missing_ok=True)

    res = {
        "status": "FINALIZED_PARTIAL" if missing else "FINALIZED",
        "model": model,
        "model_path": model_path,
        "cycle": cycle,
        "layers": len(layer_payloads),
        "published_layers": [lid for lid, *_ in layer_payloads],
        "missing": missing,
        "objects_verified": len(all_asset_rels) + len(manifest_rels),
        "latest_advanced": any_advanced,
    }
    _safe_emit_event(
        project_root,
        "job_end",
        job_type="finalize",
        model=model,
        cycle=cycle,
        status=res["status"],
        duration_s=round(time.monotonic() - _t0_fin, 3),
    )
    _notify_finalize_done(model_path, cycle, res)
    return res
