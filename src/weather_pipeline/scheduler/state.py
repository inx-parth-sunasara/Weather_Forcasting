"""Atomic JSON state store, JSON-lines event logger, and heartbeat writer."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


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
        self.data: Dict[str, Any] = {"models": {}, "model_status": {}, "complete_cycles": {}, "superseded_cycles": {}}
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
                        "superseded_cycles": loaded.get("superseded_cycles", {}),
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

    def mark_cycle_superseded(self, model: str, cycle: str, superseded_by: str, now_dt: Optional[datetime] = None) -> None:
        self.data.setdefault("superseded_cycles", {})[f"{model}:{cycle}"] = {
            "superseded_by": str(superseded_by),
            "superseded_at": utc_now_iso(now_dt),
        }

    def is_cycle_superseded(self, model: str, cycle: str) -> bool:
        return bool(self.data.setdefault("superseded_cycles", {}).get(f"{model}:{cycle}", False))

    def is_cycle_actively_progressing(
        self,
        model: str,
        cycle: str,
        now_dt: Optional[datetime] = None,
        stale_minutes: float = 60.0,
    ) -> bool:
        """Return True if a cycle has published/attempted work and updated recently."""
        hours_map = (self.data.get("models") or {}).get(model, {}).get(cycle, {})
        if not isinstance(hours_map, dict) or not hours_map:
            return False
        has_progress = False
        latest_dt: Optional[datetime] = None
        for lmap in hours_map.values():
            if not isinstance(lmap, dict):
                continue
            for ent in lmap.values():
                if not isinstance(ent, dict):
                    continue
                st = str(ent.get("status") or "")
                attempts = int(ent.get("attempts") or 0)
                if st == "published" or attempts > 0:
                    has_progress = True
                upd = ent.get("updated_at")
                if upd:
                    try:
                        dt = datetime.fromisoformat(str(upd).replace("Z", "+00:00"))
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=timezone.utc)
                        if latest_dt is None or dt > latest_dt:
                            latest_dt = dt
                    except Exception:
                        pass
        if not has_progress:
            return False
        if latest_dt is None:
            return True
        ref_now = now_dt or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        age_min = (ref_now - latest_dt).total_seconds() / 60.0
        return age_min <= float(stale_minutes)


def write_heartbeat(heartbeat_path: Path, now_dt: Optional[datetime] = None) -> Path:
    """Atomically write scheduler heartbeat JSON."""
    heartbeat_path = Path(heartbeat_path)
    heartbeat_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = heartbeat_path.with_suffix(".json.tmp")
    payload = {"ts": utc_now_iso(now_dt), "pid": os.getpid()}
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, heartbeat_path)
    return heartbeat_path


# --- Per-model scheduler lanes -------------------------------------------------
# One scheduler process per lane (hrrr, gfs, rrfs, hafs) so no model's pass blocks another.
# Enabled with SCHEDULER_PER_MODEL_STATE=1 (docker-compose.prod.yml); otherwise the legacy single
# scheduler_state.json / heartbeat.json is used.
_LANE_BY_MODEL = {"hafsa": "hafs", "hafsb": "hafs"}


def scheduler_lane_for_model(model: str) -> str:
    base = str(model or "").split("/")[0].strip().lower()
    return _LANE_BY_MODEL.get(base, base)


def per_model_state_enabled() -> bool:
    return str(os.environ.get("SCHEDULER_PER_MODEL_STATE", "")).strip().lower() in ("1", "true", "yes", "on")


def state_file_for_lane(state_dir: Path, lane: Optional[str]) -> Path:
    return Path(state_dir) / (f"scheduler_state.{lane}.json" if lane else "scheduler_state.json")


def heartbeat_file_for_lane(default_heartbeat: Path, lane: Optional[str]) -> Path:
    hb = Path(default_heartbeat)
    return hb.with_name(f"heartbeat.{lane}.json") if lane else hb


def state_file_for_model(state_dir: Path, model: str) -> Path:
    """State file a worker task must use for `model` (lane file when per-model state is enabled)."""
    return state_file_for_lane(state_dir, scheduler_lane_for_model(model) if per_model_state_enabled() else None)


def all_state_files(state_dir: Path) -> List[Path]:
    """Every scheduler state file in `state_dir` (legacy + per-lane), excluding temp files."""
    d = Path(state_dir)
    if not d.is_dir():
        return []
    return sorted(p for p in d.glob("scheduler_state*.json") if p.is_file() and not p.name.endswith(".tmp"))
