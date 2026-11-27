"""Execution manifest and job tracking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List


class JobManager:
    """Creates and persists run metadata manifests."""

    @staticmethod
    def create_manifest(
        run_id: str,
        model: str,
        init_time: str,
        forecast_hours: List[int],
        generated_files: List[str],
        source_used: str,
        output_dir: Path,
    ) -> Path:
        manifest_data = {
            "run_id": run_id,
            "model": model,
            "init_time": init_time,
            "forecast_hours": forecast_hours,
            "generated_files": generated_files,
            "source_used": source_used,
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%MZ"),
        }
        manifest_path = output_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
        return manifest_path
