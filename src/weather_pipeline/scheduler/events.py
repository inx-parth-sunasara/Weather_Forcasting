"""Append-only event log for pipeline metrics and log crash/retry aggregation."""

from __future__ import annotations

import fcntl
import json
import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .state import utc_now_iso

_SIGKILL_RE = re.compile(r"\bSIGKILL\b|killed by signal 9|signal 9\b|exitcode[=:\s]+137\b", re.IGNORECASE)
_WORKER_LOST_RE = re.compile(r"WorkerLostError|Worker exited prematurely")
_RETRY_RE = re.compile(r"\bRetry:|Task\s+\S+\s+raised retry|\bautoretry\b|\bretrying\b", re.IGNORECASE)


def resolve_events_path(project_root: Path, settings_cfg: Optional[Dict[str, Any]] = None) -> Path:
    """Return the append-only events.jsonl path under output/reports."""
    try:
        from ..core.config import get_runtime_env_config, load_yaml

        cfg = settings_cfg if settings_cfg is not None else load_yaml(Path(project_root) / "config" / "settings.yaml")
        env_cfg = get_runtime_env_config(cfg, project_root=Path(project_root))
        return env_cfg.scratch_dir / "output" / "reports" / "events.jsonl"
    except Exception:
        return Path(project_root) / "data" / "output" / "reports" / "events.jsonl"


def append_event(
    events_path: Path,
    event: str,
    *,
    model: Optional[str] = None,
    cycle: Optional[str] = None,
    hour: Optional[int] = None,
    layer: Optional[str] = None,
    job_type: Optional[str] = None,
    now_dt: Optional[datetime] = None,
    **fields: Any,
) -> Dict[str, Any]:
    """Append one JSON-line event atomically (flock-guarded) so cleanup cannot erase metrics."""
    rec: Dict[str, Any] = {
        "ts": utc_now_iso(now_dt),
        "event": event,
    }
    if model is not None:
        rec["model"] = model
    if cycle is not None:
        rec["cycle"] = cycle
    if hour is not None:
        rec["hour"] = int(hour)
    if layer is not None:
        rec["layer"] = layer
    if job_type is not None:
        rec["job_type"] = job_type
    for k, v in fields.items():
        if v is not None:
            rec[k] = v

    path = Path(events_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, separators=(",", ":"), sort_keys=True) + "\n"
    with open(path, "a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    return rec


def scan_logs_for_kills_and_retries(log_paths: Sequence[Path]) -> Dict[str, int]:
    """Count worker-process kills (SIGKILL, WorkerLostError) and task retries across log files."""
    sigkill_count = 0
    worker_lost_count = 0
    retry_count = 0
    scanned = 0
    for p in log_paths:
        path = Path(p)
        if not path.is_file():
            continue
        scanned += 1
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if _SIGKILL_RE.search(line):
                        sigkill_count += 1
                    if _WORKER_LOST_RE.search(line):
                        worker_lost_count += 1
                    if _RETRY_RE.search(line):
                        retry_count += 1
        except Exception:
            continue
    return {
        "sigkill_count": sigkill_count,
        "worker_lost_count": worker_lost_count,
        "total_worker_kills": sigkill_count + worker_lost_count,
        "retry_count": retry_count,
        "log_files_scanned": scanned,
    }


def summarize_events_and_logs(
    events_path: Path,
    log_paths: Sequence[Path] = (),
) -> Dict[str, Any]:
    """Aggregate append-only events.jsonl per (model, cycle) plus log kill/retry counts."""
    cycles: Dict[str, Dict[str, Any]] = {}

    def _bucket(model: str, cycle: str) -> Dict[str, Any]:
        key = f"{model}:{cycle}"
        if key not in cycles:
            cycles[key] = {
                "model": model,
                "cycle": cycle,
                "data_available_at": None,
                "job_start_at": None,
                "job_end_at": None,
                "download_s": 0.0,
                "decode_s": 0.0,
                "draw_s": 0.0,
                "encode_s": 0.0,
                "raw_mb": 0.0,
                "png_count": 0,
                "png_mb": 0.0,
                "gif_count": 0,
                "gif_mb": 0.0,
                "mp4_count": 0,
                "mp4_mb": 0.0,
                "failures": [],
                "failure_count": 0,
                "jobs_started": 0,
                "jobs_ended": 0,
            }
        return cycles[key]

    path = Path(events_path)
    if path.is_file():
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                s = raw_line.strip()
                if not s:
                    continue
                try:
                    ev = json.loads(s)
                except Exception:
                    continue
                model = str(ev.get("model") or "")
                cycle = str(ev.get("cycle") or "")
                if not model or not cycle:
                    continue
                b = _bucket(model, cycle)
                ts = str(ev.get("ts") or "")
                etype = str(ev.get("event") or "")
                if etype == "data_available":
                    if ts and (b["data_available_at"] is None or ts < b["data_available_at"]):
                        b["data_available_at"] = ts
                elif etype == "job_start":
                    b["jobs_started"] += 1
                    if ts and (b["job_start_at"] is None or ts < b["job_start_at"]):
                        b["job_start_at"] = ts
                elif etype == "job_end":
                    b["jobs_ended"] += 1
                    if ts and (b["job_end_at"] is None or ts > b["job_end_at"]):
                        b["job_end_at"] = ts
                    for fld in (
                        "download_s",
                        "decode_s",
                        "draw_s",
                        "encode_s",
                        "raw_mb",
                        "png_mb",
                        "gif_mb",
                        "mp4_mb",
                    ):
                        b[fld] += float(ev.get(fld) or 0.0)
                    for cfld in ("png_count", "gif_count", "mp4_count"):
                        b[cfld] += int(ev.get(cfld) or 0)
                elif etype == "failure":
                    b["failure_count"] += 1
                    b["failures"].append(
                        {
                            "ts": ts,
                            "job_type": ev.get("job_type"),
                            "hour": ev.get("hour"),
                            "layer": ev.get("layer"),
                            "error": ev.get("error"),
                        }
                    )

    for b in cycles.values():
        for fld in ("download_s", "decode_s", "draw_s", "encode_s", "raw_mb", "png_mb", "gif_mb", "mp4_mb"):
            b[fld] = round(float(b[fld]), 3)

    return {
        "cycles": dict(sorted(cycles.items())),
        "worker_stats": scan_logs_for_kills_and_retries(log_paths),
    }


def format_events_report(summary: Dict[str, Any]) -> str:
    """Format aggregated event + log summary into a readable text block."""
    lines: List[str] = ["--- Append-Only Event Summary ---"]
    cycles = summary.get("cycles") or {}
    if not cycles:
        lines.append("  (no recorded events in events.jsonl)")
    for _, b in sorted(cycles.items()):
        lines.append(
            f"[{b['model']} {b['cycle']}] avail={b['data_available_at'] or 'n/a'} "
            f"start={b['job_start_at'] or 'n/a'} end={b['job_end_at'] or 'n/a'} | "
            f"raw={b['raw_mb']:.2f} MB | "
            f"PNG={b['png_count']} ({b['png_mb']:.2f} MB) "
            f"GIF={b['gif_count']} ({b['gif_mb']:.2f} MB) "
            f"MP4={b['mp4_count']} ({b['mp4_mb']:.2f} MB) | "
            f"dl={b['download_s']:.2f}s decode={b['decode_s']:.2f}s "
            f"draw={b['draw_s']:.2f}s encode={b['encode_s']:.2f}s | "
            f"failures={b['failure_count']}"
        )
    ws = summary.get("worker_stats") or {}
    lines.append("--- Worker Process Kills & Task Retries (Logs) ---")
    lines.append(
        f"  SIGKILL={ws.get('sigkill_count', 0)} WorkerLostError={ws.get('worker_lost_count', 0)} "
        f"total_kills={ws.get('total_worker_kills', 0)} task_retries={ws.get('retry_count', 0)} "
        f"(logs_scanned={ws.get('log_files_scanned', 0)})"
    )
    return "\n".join(lines)
