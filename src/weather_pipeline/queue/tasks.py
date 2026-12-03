"""Picklable worker tasks executed by LocalJobQueue or Redis/RQ workers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def execute_frame_job(
    project_root_str: str,
    model: str,
    cycle: str,
    hour: int,
    layer: str,
    profile: str = "full",
    mode: str = "full",
) -> Dict[str, Any]:
    """Render a single (model, cycle, hour, layer) frame using shared per-hour GRIB cache."""
    from ..pipeline.latest_runner import run_latest

    return run_latest(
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
