"""Celery application, tasks, and Beat schedule for weather-forecasting-pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from celery import Celery
from kombu import Queue

_DEFAULT_REDIS = os.environ.get("REDIS_URL", "redis://redis:6379/0")

celery_app = Celery(
    "weather_pipeline",
    broker=_DEFAULT_REDIS,
    backend=_DEFAULT_REDIS,
)

celery_app.conf.update(
    task_queues=(
        Queue("download"),
        Queue("render"),
        Queue("loop"),
        # Worker lanes (RENDER_LANES=1): fast = HRRR/HAFS, bulk = GFS/RRFS
        Queue("render_fast"),
        Queue("loop_fast"),
        Queue("render_bulk"),
        Queue("loop_bulk"),
    ),
    task_default_queue="render",
    task_default_priority=5,
    broker_transport_options={
        "priority_steps": [0, 3, 6, 9],
        "queue_order_strategy": "priority",
    },
    worker_concurrency=max(1, int(os.environ.get("CELERY_CONCURRENCY") or os.cpu_count() or 2)),
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_time_limit=900,
    task_soft_time_limit=840,
    worker_max_tasks_per_child=50,
    # Replace a pool child after a task once its RSS exceeds this (KiB); 0/unset = off.
    worker_max_memory_per_child=int(os.environ.get("CELERY_MAX_MEMORY_PER_CHILD_KB") or 0) or None,
    result_expires=86400,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    beat_schedule={
        "scheduler-poll": {
            "task": "weather_pipeline.scheduler_poll",
            "schedule": float(os.environ.get("BEAT_POLL_SECONDS", "600")),
            "options": {"queue": "download"},
        },
    },
)


@celery_app.task(
    name="weather_pipeline.execute_download_hour_job",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=5,
)
def task_execute_download_hour_job(
    self: Any,
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layers: List[str],
    profile: str = "full",
    mode: str = "full",
) -> Dict[str, Any]:
    """Celery task wrapping execute_download_hour_job on the download queue."""
    from .tasks import execute_download_hour_job

    return execute_download_hour_job(
        project_root_str=project_root_str,
        model=model,
        cycle=cycle,
        hour=hour,
        layers=layers,
        profile=profile,
        mode=mode,
    )


@celery_app.task(
    name="weather_pipeline.execute_hour_batch_job",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=5,
)
def task_execute_hour_batch_job(
    self: Any,
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layers: List[str],
    profile: str = "full",
    mode: str = "full",
    loop_metas_by_layer: Optional[Dict[str, Dict[str, Any]]] = None,
    finalize_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Celery task wrapping execute_hour_batch_job (decode once, render all layers)."""
    from .tasks import execute_hour_batch_job

    is_final = bool(getattr(self.request, "retries", 0) >= int(getattr(self, "max_retries", 0)))
    return execute_hour_batch_job(
        project_root_str=project_root_str,
        model=model,
        cycle=cycle,
        hour=hour,
        layers=layers,
        profile=profile,
        mode=mode,
        loop_metas_by_layer=loop_metas_by_layer,
        finalize_meta=finalize_meta,
        is_final_attempt=is_final,
    )


@celery_app.task(
    name="weather_pipeline.execute_frame_job",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=5,
)
def task_execute_frame_job(
    self: Any,
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layer: str,
    profile: str = "full",
    mode: str = "full",
    loop_meta: Optional[Dict[str, Any]] = None,
    finalize_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Celery task wrapping execute_frame_job with exponential backoff retry."""
    from .tasks import execute_frame_job

    is_final = bool(getattr(self.request, "retries", 0) >= int(getattr(self, "max_retries", 0)))
    return execute_frame_job(
        project_root_str=project_root_str,
        model=model,
        cycle=cycle,
        hour=hour,
        layer=layer,
        profile=profile,
        mode=mode,
        loop_meta=loop_meta,
        finalize_meta=finalize_meta,
        is_final_attempt=is_final,
    )


@celery_app.task(
    name="weather_pipeline.execute_loop_job",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=5,
)
def task_execute_loop_job(
    self: Any,
    project_root_str: str,
    model: str,
    cycle: str,
    layer: str,
    hours: List[int],
    profile: str = "full",
    mode: str = "full",
    finalize_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Celery task wrapping execute_loop_job with exponential backoff retry."""
    from .tasks import execute_loop_job

    is_final = bool(getattr(self.request, "retries", 0) >= int(getattr(self, "max_retries", 0)))
    return execute_loop_job(
        project_root_str=project_root_str,
        model=model,
        cycle=cycle,
        layer=layer,
        hours=hours,
        profile=profile,
        mode=mode,
        finalize_meta=finalize_meta,
        is_final_attempt=is_final,
    )


@celery_app.task(
    name="weather_pipeline.execute_finalize_cycle_job",
    bind=True,
    autoretry_for=(Exception,),
    retry_backoff=True,
    retry_backoff_max=300,
    retry_jitter=True,
    max_retries=5,
)
def task_execute_finalize_cycle_job(
    self: Any,
    project_root_str: str,
    model: str,
    cycle: str,
    expected_spec: Dict[str, Any],
    profile: str = "full",
    mode: str = "full",
) -> Dict[str, Any]:
    """Celery task wrapping execute_finalize_cycle_job."""
    from .tasks import execute_finalize_cycle_job

    return execute_finalize_cycle_job(
        project_root_str=project_root_str,
        model=model,
        cycle=cycle,
        expected_spec=expected_spec,
        profile=profile,
        mode=mode,
    )


@celery_app.task(name="weather_pipeline.scheduler_poll")
def task_scheduler_poll(
    project_root_str: Optional[str] = None,
    profile: Optional[str] = None,
    mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Periodic Beat task to run a single scheduler cycle check."""
    from ..scheduler.runner import SchedulerRunner

    root = Path(project_root_str or os.environ.get("PROJECT_ROOT") or "/app")
    runner = SchedulerRunner(project_root=root)
    return runner.run_once(
        profile=profile or os.environ.get("PIPELINE_PROFILE", "full"),
        mode=mode or os.environ.get("PIPELINE_MODE", "full"),
    )
