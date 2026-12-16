"""Configuration loader and schema definitions."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import yaml

DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


@dataclass(frozen=True)
class RuntimeEnvConfig:
    """Resolved runtime configuration from environment variables with settings.yaml fallbacks."""

    storage_backend: str
    s3_endpoint_url: Optional[str]
    aws_region: str
    s3_bucket: str
    s3_prefix: str
    public_base_url: str
    scratch_dir: Path
    celery_broker_url: str
    celery_concurrency: int
    raw_max_age_hours: float
    min_free_disk_gb: float
    s3_expire_mode: str
    s3_keep_runs: int
    pipeline_models: Tuple[str, ...]
    render_worker_mem_limit: str
    download_worker_mem_limit: str
    scheduler_mem_limit: str
    redis_mem_limit: str


def get_runtime_env_config(
    settings_cfg: Optional[Dict[str, Any]] = None,
    project_root: Optional[Path] = None,
) -> RuntimeEnvConfig:
    """Resolve production/dev runtime settings from env vars and settings.yaml."""
    cfg = settings_cfg or {}
    st = cfg.get("storage", {}) or {}
    s3_cfg = st.get("s3", {}) or {}
    q_cfg = cfg.get("queue", {}) or {}
    arch_cfg = cfg.get("archive", {}) or {}
    ret_cfg = arch_cfg.get("retention", {}) or {}

    backend = (os.environ.get("STORAGE_BACKEND") or str(st.get("backend", "local"))).strip().lower()
    raw_ep = os.environ.get("AWS_ENDPOINT_URL")
    if raw_ep is None:
        raw_ep = s3_cfg.get("endpoint_url") or ""
    endpoint_url = str(raw_ep).strip() or None

    aws_region = (os.environ.get("AWS_REGION") or str(s3_cfg.get("region", "us-east-1"))).strip()
    s3_bucket = (
        os.environ.get("S3_BUCKET")
        or str(s3_cfg.get("bucket") or s3_cfg.get("bucket_name") or "")
    ).strip()
    s3_prefix = (
        os.environ.get("S3_PREFIX")
        if "S3_PREFIX" in os.environ
        else str(s3_cfg.get("prefix", ""))
    ).strip().strip("/")
    public_base_url = (
        os.environ.get("PUBLIC_BASE_URL")
        or str(s3_cfg.get("public_base_url", ""))
    ).strip().rstrip("/")

    root = project_root or Path(__file__).resolve().parents[3]
    scratch_raw = (os.environ.get("SCRATCH_DIR") or "").strip()
    scratch_dir = Path(scratch_raw).expanduser() if scratch_raw else (root / "data")
    if not scratch_dir.is_absolute():
        scratch_dir = (root / scratch_dir).resolve()

    broker_url = (
        os.environ.get("CELERY_BROKER_URL")
        or str(q_cfg.get("redis_url", "redis://redis:6379/0"))
    ).strip()
    concurrency = max(1, int(os.environ.get("CELERY_CONCURRENCY") or q_cfg.get("concurrency", 3)))

    raw_age_env = os.environ.get("RAW_MAX_AGE_HOURS")
    if raw_age_env is not None and raw_age_env.strip() != "":
        raw_max_age_hours = max(0.0, float(raw_age_env))
    else:
        raw_max_age_hours = max(0.0, float(ret_cfg.get("raw_grib_keep_hours", 48)))

    min_free_disk_gb = max(0.0, float(os.environ.get("MIN_FREE_DISK_GB") or st.get("min_free_disk_gb", 5.0)))

    expire_mode = (os.environ.get("S3_EXPIRE_MODE") or str(s3_cfg.get("expire_mode", "none"))).strip().lower()
    if expire_mode not in ("none", "tag"):
        raise ValueError(f"Invalid S3_EXPIRE_MODE={expire_mode!r}; expected 'none' or 'tag'")

    # Retention is per model (models.yaml keep_runs); S3_KEEP_RUNS env is no longer honoured.
    s3_keep_runs = max(1, int(s3_cfg.get("keep_runs", 12)))
    pm_raw = (os.environ.get("PIPELINE_MODELS") or "gfs,hrrr,hafsa,hafsb").strip()
    pipeline_models = tuple(m.strip().lower() for m in pm_raw.split(",") if m.strip())

    return RuntimeEnvConfig(
        storage_backend=backend,
        s3_endpoint_url=endpoint_url,
        aws_region=aws_region,
        s3_bucket=s3_bucket,
        s3_prefix=s3_prefix,
        public_base_url=public_base_url,
        scratch_dir=scratch_dir,
        celery_broker_url=broker_url,
        celery_concurrency=concurrency,
        raw_max_age_hours=raw_max_age_hours,
        min_free_disk_gb=min_free_disk_gb,
        s3_expire_mode=expire_mode,
        s3_keep_runs=s3_keep_runs,
        pipeline_models=pipeline_models,
        render_worker_mem_limit=(os.environ.get("RENDER_WORKER_MEM_LIMIT") or "10240m").strip(),
        download_worker_mem_limit=(os.environ.get("DOWNLOAD_WORKER_MEM_LIMIT") or "1536m").strip(),
        scheduler_mem_limit=(os.environ.get("SCHEDULER_MEM_LIMIT") or "1024m").strip(),
        redis_mem_limit=(os.environ.get("REDIS_MEM_LIMIT") or "512m").strip(),
    )


def load_yaml(file_path: Path) -> Dict[str, Any]:
    """Load and parse a YAML file."""
    if not file_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_path}")
    with open(file_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


class Settings:
    """Central configuration container."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = config_dir or DEFAULT_CONFIG_DIR
        self.app = load_yaml(self.config_dir / "settings.yaml")
        self.models = load_yaml(self.config_dir / "models.yaml").get("models", {})
        self.regions = load_yaml(self.config_dir / "regions.yaml").get("regions", {})
        self.layers = load_yaml(self.config_dir / "layers.yaml").get("layers", {})
        self.colortables = load_yaml(self.config_dir / "colortables.yaml").get("colortables", {})
        self.branding = load_yaml(self.config_dir / "branding.yaml").get("branding", {})


def load_config(config_dir: Path | None = None) -> Settings:
    """Factory function for settings container."""
    return Settings(config_dir)
