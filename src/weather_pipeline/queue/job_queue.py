"""JobQueue interface with local multiprocessing and Redis/RQ backends + round-robin fairness."""

from __future__ import annotations

import heapq
import inspect
import os
import re
import threading
from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple


def sanitize_job_id(raw_id: str) -> str:
    """Sanitize RQ job ID to contain only letters, digits, underscores, and dashes."""
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_id)).strip("_") or "job"


def model_queue_priority(model: str) -> int:
    """Return Celery/Kombu priority (0=highest, 9=lowest) for a model."""
    base = str(model or "").split("/")[0].strip().lower()
    return {
        "hrrr": 0,
        "rrfs": 3,
        "hafsa": 3,
        "hafsb": 3,
        "gfs": 9,
    }.get(base, 6)


# --- Worker lanes --------------------------------------------------------------
# With RENDER_LANES=1 (docker-compose.prod.yml) fast models (HRRR, HAFS) and bulk models (GFS, RRFS)
# use separate Celery queues and workers, so a long GFS render or ffmpeg job never holds a slot that
# HRRR is waiting for. Without it every model uses the shared "render"/"loop" queues (dev compose).
_WORKER_LANE_BY_MODEL = {"hrrr": "fast", "hafsa": "fast", "hafsb": "fast", "gfs": "bulk", "rrfs": "bulk"}
LANE_QUEUES = ("render_fast", "loop_fast", "render_bulk", "loop_bulk")


def render_lanes_enabled() -> bool:
    return str(os.environ.get("RENDER_LANES", "")).strip().lower() in ("1", "true", "yes", "on")


def worker_lane_for_model(model: str) -> str:
    """'fast' (HRRR, HAFS) or 'bulk' (GFS, RRFS, and any new model by default)."""
    base = str(model or "").split("/")[0].strip().lower()
    return _WORKER_LANE_BY_MODEL.get(base, "bulk")


def render_queue_for_model(model: str) -> str:
    return f"render_{worker_lane_for_model(model)}" if render_lanes_enabled() else "render"


def loop_queue_for_model(model: str) -> str:
    """Queue for GIF/MP4 loop jobs and the atomic cycle finalize of `model`."""
    return f"loop_{worker_lane_for_model(model)}" if render_lanes_enabled() else "loop"


@dataclass
class JobSpec:
    job_id: str
    job_type: str  # "frame" or "loop"
    model: str
    cycle: str
    layer: str
    hour: Optional[int] = None
    hours: Optional[List[int]] = None
    profile: str = "full"
    mode: str = "full"
    queue_name: str = "render"
    priority: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        raw = self.job_id
        clean = sanitize_job_id(raw)
        if clean != raw:
            self.extra.setdefault("raw_job_id", raw)
            self.job_id = clean
        if self.priority is None:
            self.priority = model_queue_priority(self.model)


def round_robin_interleave(jobs_by_model: Dict[str, Sequence[JobSpec]]) -> List[JobSpec]:
    """Interleave jobs round-robin across models so one large model never starves others."""
    queues = [deque(v) for v in jobs_by_model.values() if v]
    out: List[JobSpec] = []
    while queues:
        next_queues = []
        for q in queues:
            out.append(q.popleft())
            if q:
                next_queues.append(q)
        queues = next_queues
    return out


class JobQueue(ABC):
    """Abstract queue for frame-level and incremental loop jobs."""

    @abstractmethod
    def enqueue(self, job: JobSpec, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Enqueue a job and return a handle/ID."""

    @abstractmethod
    def wait_all(self, handles: Sequence[Any], timeout_s: Optional[float] = None) -> List[Tuple[JobSpec, Any, Optional[BaseException]]]:
        """Wait for handles and return list of (JobSpec, result, exception_or_none)."""

    @abstractmethod
    def backend_name(self) -> str:
        """Return 'local' or 'redis'."""

    def is_done(self, handle: Any) -> bool:
        """Non-blocking: True once the job behind `handle` has finished (success or failure)."""
        raise NotImplementedError


class LocalJobQueue(JobQueue):
    """Local ThreadPool/ProcessPool-backed JobQueue with real priority scheduling."""

    def __init__(self, max_workers: int = 4, use_threads: bool = False) -> None:
        self.max_workers = max(1, int(max_workers))
        self.use_threads = use_threads
        pool_cls = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
        self._pool = pool_cls(max_workers=self.max_workers)
        self._meta: Dict[Future[Any], JobSpec] = {}
        self._lock = threading.RLock()
        self._pending: List[Tuple[int, int, JobSpec, Callable[..., Any], tuple, Dict[str, Any], Future[Any]]] = []
        self._seq = 0
        self._in_flight = 0

    def backend_name(self) -> str:
        return "local"

    def _submit_unlocked(
        self,
        job: JobSpec,
        fn: Callable[..., Any],
        args: tuple,
        kwargs: Dict[str, Any],
        outer_fut: Future[Any],
    ) -> None:
        self._in_flight += 1
        outer_fut.set_running_or_notify_cancel()
        pool_fut = self._pool.submit(fn, *args, **kwargs)

        def _on_done(done_fut: Future[Any]) -> None:
            try:
                res = done_fut.result()
                if not outer_fut.done():
                    outer_fut.set_result(res)
            except BaseException as exc:
                if not outer_fut.done():
                    outer_fut.set_exception(exc)
            with self._lock:
                self._in_flight -= 1
                while self._pending and self._in_flight < self.max_workers:
                    _, _, next_job, next_fn, next_args, next_kwargs, next_outer = heapq.heappop(self._pending)
                    if next_outer.cancelled():
                        continue
                    self._submit_unlocked(next_job, next_fn, next_args, next_kwargs, next_outer)

        pool_fut.add_done_callback(_on_done)

    def enqueue(self, job: JobSpec, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        outer_fut: Future[Any] = Future()
        prio = int(job.priority if job.priority is not None else model_queue_priority(job.model))
        with self._lock:
            self._meta[outer_fut] = job
            if self._in_flight < self.max_workers:
                self._submit_unlocked(job, fn, args, kwargs, outer_fut)
            else:
                self._seq += 1
                heapq.heappush(self._pending, (prio, self._seq, job, fn, args, kwargs, outer_fut))
        return outer_fut

    def is_done(self, handle: Future[Any]) -> bool:
        return handle.done()

    def wait_all(
        self,
        handles: Sequence[Future[Any]],
        timeout_s: Optional[float] = None,
    ) -> List[Tuple[JobSpec, Any, Optional[BaseException]]]:
        results: List[Tuple[JobSpec, Any, Optional[BaseException]]] = []
        for fut in as_completed(handles, timeout=timeout_s):
            job = self._meta.pop(fut)
            try:
                results.append((job, fut.result(), None))
            except BaseException as exc:
                results.append((job, None, exc))
        return results

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True)


class RedisRQQueue(JobQueue):
    """Redis + RQ backed JobQueue for multi-container Docker scaling."""

    def __init__(self, redis_url: str = "redis://redis:6379/0", default_timeout: int = 900) -> None:
        import redis
        import rq

        self.redis_url = redis_url
        self.default_timeout = int(default_timeout)
        self.conn = redis.Redis.from_url(redis_url)
        self._queues: Dict[str, rq.Queue] = {}
        self._rq = rq

    def backend_name(self) -> str:
        return "redis"

    def _get_q(self, name: str) -> Any:
        if name not in self._queues:
            self._queues[name] = self._rq.Queue(name, connection=self.conn, default_timeout=self.default_timeout)
        return self._queues[name]

    def enqueue(self, job: JobSpec, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[JobSpec, Any]:
        q = self._get_q(job.queue_name or "render")
        jid = sanitize_job_id(job.job_id)
        try:
            existing = self._rq.job.Job.fetch(jid, connection=self.conn)
            st = existing.get_status(refresh=True)
            if st in ("queued", "started", "deferred", "scheduled", "finished"):
                return (job, existing)
            existing.delete()
        except Exception:
            pass
        rq_job = q.enqueue(fn, *args, job_id=jid, result_ttl=3600, failure_ttl=3600, **kwargs)
        return (job, rq_job)

    def is_done(self, handle: Tuple[JobSpec, Any]) -> bool:
        return handle[1].get_status(refresh=True) in ("finished", "failed", "stopped", "canceled")

    def wait_all(
        self,
        handles: Sequence[Tuple[JobSpec, Any]],
        timeout_s: Optional[float] = None,
    ) -> List[Tuple[JobSpec, Any, Optional[BaseException]]]:
        import time

        t0 = time.monotonic()
        pending = list(handles)
        done: List[Tuple[JobSpec, Any, Optional[BaseException]]] = []
        while pending:
            next_pending = []
            for job, rq_job in pending:
                st = rq_job.get_status(refresh=True)
                if st == "finished":
                    done.append((job, rq_job.result, None))
                elif st in ("failed", "stopped", "canceled"):
                    done.append((job, None, RuntimeError(f"RQ job {job.job_id} {st}: {rq_job.exc_info}")))
                else:
                    next_pending.append((job, rq_job))
            if not next_pending:
                break
            if timeout_s is not None and (time.monotonic() - t0) > timeout_s:
                for job, _ in next_pending:
                    done.append((job, None, TimeoutError(f"RQ job {job.job_id} timed out")))
                break
            pending = next_pending
            time.sleep(1.0)
        return done


class CeleryQueue(JobQueue):
    """Celery + Redis backed JobQueue with dedicated download/render/loop queues."""

    def __init__(
        self,
        redis_url: str = "redis://redis:6379/0",
        default_timeout: int = 900,
        app: Optional[Any] = None,
    ) -> None:
        import redis

        self.redis_url = redis_url
        self.default_timeout = int(default_timeout)
        self.conn = redis.Redis.from_url(redis_url)
        if app is None:
            from .celery_app import celery_app

            celery_app.conf.broker_url = redis_url
            celery_app.conf.result_backend = redis_url
            self.app = celery_app
        else:
            self.app = app

    def backend_name(self) -> str:
        return "celery"

    def enqueue(self, job: JobSpec, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Tuple[JobSpec, Any]:
        fn_name = getattr(fn, "__name__", "")
        if fn_name in (
            "execute_download_hour_job",
            "execute_hour_batch_job",
            "execute_frame_job",
            "execute_loop_job",
            "execute_finalize_cycle_job",
        ):
            task_name = f"weather_pipeline.{fn_name}"
        elif job.job_type == "loop":
            task_name = "weather_pipeline.execute_loop_job"
        elif job.job_type == "download":
            task_name = "weather_pipeline.execute_download_hour_job"
        elif job.job_type == "batch":
            task_name = "weather_pipeline.execute_hour_batch_job"
        else:
            task_name = "weather_pipeline.execute_frame_job"
        qname = job.queue_name or (loop_queue_for_model(job.model) if job.job_type == "loop" else render_queue_for_model(job.model))
        prio = int(job.priority if job.priority is not None else model_queue_priority(job.model))
        send_kwargs: Dict[str, Any] = {
            "args": list(args),
            "kwargs": dict(kwargs),
            "queue": qname,
            "task_id": sanitize_job_id(job.job_id),
        }
        try:
            sig = inspect.signature(self.app.send_task)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if has_var_kw or "priority" in sig.parameters:
                send_kwargs["priority"] = prio
        except (ValueError, TypeError):
            send_kwargs["priority"] = prio
        async_res = self.app.send_task(task_name, **send_kwargs)
        return (job, async_res)

    def is_done(self, handle: Tuple[JobSpec, Any]) -> bool:
        return bool(handle[1].ready())

    def wait_all(
        self,
        handles: Sequence[Tuple[JobSpec, Any]],
        timeout_s: Optional[float] = None,
    ) -> List[Tuple[JobSpec, Any, Optional[BaseException]]]:
        import time

        t0 = time.monotonic()
        pending = list(handles)
        done: List[Tuple[JobSpec, Any, Optional[BaseException]]] = []
        while pending:
            next_pending = []
            for job, async_res in pending:
                if async_res.ready():
                    if async_res.successful():
                        done.append((job, async_res.result, None))
                    else:
                        done.append((job, None, RuntimeError(f"Celery task {job.job_id} failed: {async_res.result}")))
                else:
                    next_pending.append((job, async_res))
            if not next_pending:
                break
            if timeout_s is not None and (time.monotonic() - t0) > timeout_s:
                for job, _ in next_pending:
                    done.append((job, None, TimeoutError(f"Celery task {job.job_id} timed out")))
                break
            pending = next_pending
            time.sleep(0.25)
        return done


def build_job_queue(settings_cfg: Dict[str, Any], max_workers: int = 4) -> JobQueue:
    """Factory returning LocalJobQueue, RedisRQQueue, or CeleryQueue from settings.yaml + env."""
    qcfg = settings_cfg.get("queue") or {}
    backend = str(os.environ.get("QUEUE_BACKEND") or qcfg.get("backend") or "local").strip().lower()
    url = str(os.environ.get("REDIS_URL") or qcfg.get("redis_url") or "redis://redis:6379/0")
    if backend == "redis":
        return RedisRQQueue(redis_url=url)
    if backend == "celery":
        return CeleryQueue(redis_url=url)
    return LocalJobQueue(max_workers=max_workers)
