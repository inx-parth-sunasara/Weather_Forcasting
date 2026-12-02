"""Atomic JSON state store, JSON-lines event logger, and heartbeat writer."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional


def utc_now_iso(now_dt: Optional[datetime] = None) -> str:
    dt = now_dt or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class JsonLineLogger:
    """Emit structured JSON log lines to stdout."""

    @staticmethod
    def emit(
        event: str,
        level: str = "INFO",
        model: Optional[str] = None,
        cycle: Optional[str] = None,
        hour: Optional[int] = None,
        layer: Optional[str] = None,
        duration_s: Optional[float] = None,
        error: Optional[str] = None,
        now_dt: Optional[datetime] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "ts": utc_now_iso(now_dt),
            "level": level,
            "model": model,
            "cycle": cycle,
            "hour": hour,
            "layer": layer,
            "event": event,
            "duration_s": round(float(duration_s), 3) if duration_s is not None else None,
            "error": error,
        }
        if extra:
            rec.update(extra)
        print(json.dumps(rec, separators=(",", ":")), flush=True)
        return rec


class SchedulerStateStore:
    """Atomic JSON state store per model/cycle/hour/layer."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = Path(state_path)
        self.data: Dict[str, Any] = {"models": {}, "model_status": {}, "complete_cycles": {}}
        self.load()

    def load(self) -> None:
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.data = {
                        "models": loaded.get("models", {}),
                        "model_status": loaded.get("model_status", {}),
                        "complete_cycles": loaded.get("complete_cycles", {}),
                    }
            except Exception:
                pass

    def save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def get_entry(self, model: str, cycle: str, hour: int, layer: str) -> Dict[str, Any]:
        h_key = f"f{int(hour):03d}"
        return (
            self.data.setdefault("models", {})
            .setdefault(model, {})
            .setdefault(cycle, {})
            .setdefault(h_key, {})
            .setdefault(
                layer,
                {
                    "status": "pending",
                    "attempts": 0,
                    "updated_at": None,
                    "last_error": None,
                    "next_retry_at": None,
                },
            )
        )

    def set_entry(
        self,
        model: str,
        cycle: str,
        hour: int,
        layer: str,
        status: str,
        attempts: int,
        now_dt: Optional[datetime] = None,
        last_error: Optional[str] = None,
        next_retry_at: Optional[str] = None,
    ) -> None:
        ent = self.get_entry(model, cycle, hour, layer)
        ent["status"] = status
        ent["attempts"] = int(attempts)
        ent["updated_at"] = utc_now_iso(now_dt)
        ent["last_error"] = last_error
        ent["next_retry_at"] = next_retry_at

    def set_model_status(self, model: str, status: str, now_dt: Optional[datetime] = None) -> None:
        self.data.setdefault("model_status", {})[model] = {
            "status": status,
            "updated_at": utc_now_iso(now_dt),
        }

    def is_cycle_complete(self, model: str, cycle: str) -> bool:
        return bool(self.data.setdefault("complete_cycles", {}).get(f"{model}:{cycle}", False))

    def mark_cycle_complete(self, model: str, cycle: str, now_dt: Optional[datetime] = None) -> None:
        self.data.setdefault("complete_cycles", {})[f"{model}:{cycle}"] = {
            "completed_at": utc_now_iso(now_dt)
        }


def write_heartbeat(heartbeat_path: Path, now_dt: Optional[datetime] = None) -> Path:
    """Atomically write scheduler heartbeat JSON."""
    heartbeat_path = Path(heartbeat_path)
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = heartbeat_path.with_suffix(".json.tmp")
    payload = {"ts": utc_now_iso(now_dt), "pid": os.getpid()}
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, heartbeat_path)
    return heartbeat_path
