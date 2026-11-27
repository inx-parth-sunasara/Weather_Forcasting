"""End-to-end pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import List, Dict, Any
from ..core.config import Settings
from ..core.logging import get_logger
from ..models.registry import ModelRegistry
from ..sources.aws_s3 import AWSS3Source
from ..sources.noaa_nomads import NOAANOMADSSource
from ..sources.fallback import SourceManager
from ..ingestion.download_manager import DownloadManager
from ..storage.local_storage import LocalStorageBackend
from ..storage.s3_storage import S3StorageBackend
from ..orchestration.job_manager import JobManager

logger = get_logger(__name__)


class WeatherPipeline:
    """Orchestrates ingestion, processing, rendering, and storage."""

    def __init__(self, settings: Settings, model_id: str) -> None:
        self.settings = settings
        self.model_id = model_id.lower()
        model_cfg = self.settings.models.get(self.model_id)
        if not model_cfg:
            raise ValueError(f"Model '{model_id}' configuration not found in settings")

        adapter_cls = ModelRegistry.get(self.model_id)
        self.adapter = adapter_cls(self.model_id, model_cfg)

        # Setup Sources
        primary_cfg = model_cfg["sources"]["primary"]
        primary_src = AWSS3Source(
            bucket_name=primary_cfg.get("bucket", ""),
            base_url=primary_cfg.get("base_url"),
            timeout=settings.app.get("pipeline", {}).get("request_timeout_seconds", 90),
        )

        fallback_src = None
        if "fallback" in model_cfg["sources"]:
            fb_cfg = model_cfg["sources"]["fallback"]
            fallback_src = NOAANOMADSSource(base_url=fb_cfg.get("base_url"))

        self.source_manager = SourceManager(primary=primary_src, fallback=fallback_src)
        raw_cache = Path(settings.config_dir.parents[0] / "data" / "raw" / self.model_id)
        self.downloader = DownloadManager(self.source_manager, raw_cache)

        # Storage backend
        out_path = Path(settings.config_dir.parents[0] / "data" / "output" / self.model_id)
        self.storage = LocalStorageBackend(out_path)

    def describe(self) -> Dict[str, Any]:
        """Return pipeline metadata and readiness."""
        return {
            "model": self.adapter.name,
            "resolution": self.adapter.resolution,
            "primary_source": self.source_manager.primary.name,
            "fallback_source": getattr(self.source_manager.fallback, "name", "None"),
        }
