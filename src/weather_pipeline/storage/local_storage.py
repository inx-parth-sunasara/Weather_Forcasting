"""Local filesystem storage backend."""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Dict, Any
from .base import BaseStorageBackend
from ..core.exceptions import StorageError


class LocalStorageBackend(BaseStorageBackend):
    """Stores generated outputs on local disk."""

    def __init__(self, base_directory: Path | str) -> None:
        self.base_dir = Path(base_directory)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def save_artifact(self, local_source: Path, relative_destination: str) -> str:
        dest_path = self.base_dir / relative_destination.lstrip("/")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            shutil.copy2(local_source, dest_path)
            return str(dest_path.resolve())
        except Exception as e:
            raise StorageError(f"Failed to copy artifact to {dest_path}: {e}") from e

    def exists(self, relative_destination: str) -> bool:
        return (self.base_dir / relative_destination.lstrip("/")).exists()

    @staticmethod
    def sync_latest_directory(source_dir: Path, latest_dir: Path) -> None:
        """Atomically replace latest_dir with source_dir contents.
        
        Builds in a staging directory, performs atomic rename, and purges
        stale frames from previous runs not present in the new run.
        """
        import os
        source_dir = Path(source_dir)
        latest_dir = Path(latest_dir)

        if not source_dir.exists():
            raise FileNotFoundError(f"Source directory {source_dir} does not exist for latest sync")

        temp_dir = latest_dir.parent / f".{latest_dir.name}.tmp"
        if temp_dir.exists():
            shutil.rmtree(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        for item in source_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, temp_dir / item.name)
            elif item.is_dir():
                shutil.copytree(item, temp_dir / item.name)

        backup_dir = latest_dir.parent / f".{latest_dir.name}.old"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)

        if latest_dir.exists():
            os.rename(latest_dir, backup_dir)
        os.rename(temp_dir, latest_dir)

        if backup_dir.exists():
            shutil.rmtree(backup_dir)

    @staticmethod
    def write_latest_pointer(
        pointer_path: Path,
        model: str,
        layer: str,
        region: str,
        output_type: str,
        run_id: str,
        available_frames: List[str],
        status: str = "complete",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically write latest.json pointer file (Contract §2.5.5)."""
        pointer_path = Path(pointer_path)
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "model": model,
            "layer": layer,
            "region": region,
            "type": output_type,
            "run_id": run_id,
            "status": status,
            "frame_count": len(available_frames),
            "available_frames": available_frames,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            payload.update(extra)

        tmp_path = pointer_path.parent / f".{pointer_path.name}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, pointer_path)
        return pointer_path

    @staticmethod
    def write_runs_index(
        type_dir: Path,
        model: str,
        layer: str,
        region: str,
        output_type: str,
        expected_frames: Optional[int] = None,
    ) -> Path:
        """Scan run directories in type_dir and atomically write runs.json for UI dropdowns."""
        import re

        type_dir = Path(type_dir)
        type_dir.mkdir(parents=True, exist_ok=True)
        run_re = re.compile(r"^\d{8}_\d{2}z$")

        # Check latest.json if it exists
        latest_run_id = None
        latest_ptr = type_dir / "latest.json"
        if latest_ptr.exists():
            try:
                latest_run_id = json.loads(latest_ptr.read_text(encoding="utf-8")).get("run_id")
            except Exception:
                pass

        runs: List[Dict[str, Any]] = []
        for sub in sorted(type_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not sub.is_dir() or not run_re.match(sub.name):
                continue

            if output_type == "single":
                files = [p for p in sub.iterdir() if p.is_file() and p.suffix == ".png"]
            elif output_type == "gif":
                files = [p for p in sub.iterdir() if p.is_file() and p.suffix == ".gif"]
            else:
                files = [p for p in sub.iterdir() if p.is_file() and p.suffix in (".mp4", ".webm")]

            frame_count = len(files)
            status = "complete"
            created_at = datetime.fromtimestamp(sub.stat().st_mtime, tz=timezone.utc).isoformat()

            manifest_p = sub / "manifest.json"
            if manifest_p.exists():
                try:
                    mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
                    summ = mdata.get("summary", mdata)
                    if summ.get("frames_failed", 0) > 0:
                        status = "incomplete"
                    elif expected_frames and frame_count < expected_frames:
                        status = "incomplete"
                    if "updated_at_utc" in mdata:
                        created_at = mdata["updated_at_utc"]
                except Exception:
                    pass
            elif expected_frames and output_type == "single" and frame_count < expected_frames:
                status = "incomplete"
            elif frame_count == 0:
                status = "incomplete"

            runs.append({
                "run_id": sub.name,
                "frame_count": frame_count,
                "status": status,
                "is_latest": sub.name == latest_run_id,
                "created_at_utc": created_at,
            })

        runs_path = type_dir / "runs.json"
        tmp_path = type_dir / ".runs.json.tmp"
        payload = {
            "model": model,
            "layer": layer,
            "region": region,
            "type": output_type,
            "run_count": len(runs),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "runs": runs,
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, runs_path)
        return runs_path

        if latest_dir.exists():
            os.rename(latest_dir, backup_dir)
        os.rename(temp_dir, latest_dir)

        if backup_dir.exists():
            shutil.rmtree(backup_dir)

    @staticmethod
    def write_latest_pointer(
        pointer_path: Path,
        model: str,
        layer: str,
        region: str,
        output_type: str,
        run_id: str,
        available_frames: List[str],
        status: str = "complete",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically write latest.json pointer file (Contract §2.5.5)."""
        pointer_path = Path(pointer_path)
        pointer_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "model": model,
            "layer": layer,
            "region": region,
            "type": output_type,
            "run_id": run_id,
            "status": status,
            "frame_count": len(available_frames),
            "available_frames": available_frames,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        if extra:
            payload.update(extra)

        tmp_path = pointer_path.parent / f".{pointer_path.name}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, pointer_path)
        return pointer_path

    @staticmethod
    def write_runs_index(
        type_dir: Path,
        model: str,
        layer: str,
        region: str,
        output_type: str,
        expected_frames: Optional[int] = None,
    ) -> Path:
        """Scan run directories in type_dir and atomically write runs.json for UI dropdowns."""
        import re

        type_dir = Path(type_dir)
        type_dir.mkdir(parents=True, exist_ok=True)
        run_re = re.compile(r"^\d{8}_\d{2}z$")

        # Check latest.json if it exists
        latest_run_id = None
        latest_ptr = type_dir / "latest.json"
        if latest_ptr.exists():
            try:
                latest_run_id = json.loads(latest_ptr.read_text(encoding="utf-8")).get("run_id")
            except Exception:
                pass

        runs: List[Dict[str, Any]] = []
        for sub in sorted(type_dir.iterdir(), key=lambda p: p.name, reverse=True):
            if not sub.is_dir() or not run_re.match(sub.name):
                continue

            if output_type == "single":
                files = [p for p in sub.iterdir() if p.is_file() and p.suffix == ".png"]
            elif output_type == "gif":
                files = [p for p in sub.iterdir() if p.is_file() and p.suffix == ".gif"]
            else:
                files = [p for p in sub.iterdir() if p.is_file() and p.suffix in (".mp4", ".webm")]

            frame_count = len(files)
            status = "complete"
            created_at = datetime.fromtimestamp(sub.stat().st_mtime, tz=timezone.utc).isoformat()

            manifest_p = sub / "manifest.json"
            if manifest_p.exists():
                try:
                    mdata = json.loads(manifest_p.read_text(encoding="utf-8"))
                    summ = mdata.get("summary", mdata)
                    if summ.get("frames_failed", 0) > 0:
                        status = "incomplete"
                    elif expected_frames and frame_count < expected_frames:
                        status = "incomplete"
                    if "updated_at_utc" in mdata:
                        created_at = mdata["updated_at_utc"]
                except Exception:
                    pass
            elif expected_frames and output_type == "single" and frame_count < expected_frames:
                status = "incomplete"
            elif frame_count == 0:
                status = "incomplete"

            runs.append({
                "run_id": sub.name,
                "frame_count": frame_count,
                "status": status,
                "is_latest": sub.name == latest_run_id,
                "created_at_utc": created_at,
            })

        runs_path = type_dir / "runs.json"
        tmp_path = type_dir / ".runs.json.tmp"
        payload = {
            "model": model,
            "layer": layer,
            "region": region,
            "type": output_type,
            "run_count": len(runs),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "runs": runs,
        }
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, runs_path)
        return runs_path
