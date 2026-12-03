"""Picklable worker tasks executed by LocalJobQueue, Redis/RQ, or Celery workers."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

_LOCAL_LOCK = threading.Lock()
_LOCAL_COUNTERS: Dict[str, int] = {}


def set_local_loop_counter(counter_key: str, count: int) -> None:
    """Initialize an in-memory atomic counter for local/test queues."""
    with _LOCAL_LOCK:
        _LOCAL_COUNTERS[counter_key] = int(count)


def _dispatch_immediate_loop(
    project_root_str: str,
    model: str,
    cycle: str,
    layer: str,
    loop_meta: Dict[str, Any],
    profile: str,
    mode: str,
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
                args=(project_root_str, model, cycle, layer, hours, profile, mode),
                queue="loop",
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
            job_id=sanitize_job_id(f"loop:{model}:{cycle}:{layer}"),
        )
        return str(job.id)

    with _LOCAL_LOCK:
        if counter_key not in _LOCAL_COUNTERS:
            return None
        _LOCAL_COUNTERS[counter_key] -= 1
        rem = _LOCAL_COUNTERS[counter_key]
    if rem == 0:
        execute_loop_job(project_root_str, model, cycle, layer, hours, profile=profile, mode=mode)
        return f"local-loop-{model}-{cycle}-{layer}"
    return None


def execute_frame_job(
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layer: str,
    profile: str = "full",
    mode: str = "full",
    loop_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Render a single (model, cycle, hour, layer) frame using shared per-hour GRIB cache."""
    from ..pipeline.latest_runner import run_latest

    rep = run_latest(
        project_root=Path(project_root_str),
        models=[model],
        layers=[layer],
        mode=mode,
        profile=profile,
        hours_override=[int(hour)],
        cycle_override=cycle,
        no_gif=True,
        no_video=True,
        progressive=True,
        in_process=True,
        skip_lock=True,
        dry_run=False,
    )
    if loop_meta:
        try:
            loop_id = _dispatch_immediate_loop(project_root_str, model, cycle, layer, loop_meta, profile, mode)
            if loop_id and isinstance(rep, dict):
                rep["loop_dispatched"] = loop_id
        except Exception as exc:
            logger.warning("Immediate loop dispatch failed for %s %s %s: %s", model, cycle, layer, exc)
    return rep


def execute_loop_job(
    project_root_str: str,
    model: str,
    cycle: str,
    layer: str,
    hours: List[int],
    profile: str = "full",
    mode: str = "full",
) -> Dict[str, Any]:
    """Build incremental GIF + MP4 for a completed (model, cycle, layer) and advance latest.json."""
    from ..pipeline.latest_runner import run_latest

    return run_latest(
        project_root=Path(project_root_str),
        models=[model],
        layers=[layer],
        mode=mode,
        profile=profile,
        hours_override=[int(h) for h in hours],
        cycle_override=cycle,
        no_gif=False,
        no_video=False,
        progressive=False,
        in_process=True,
        skip_lock=True,
        dry_run=False,
    )
