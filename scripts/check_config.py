#!/usr/bin/env python3
"""Preflight check for scratch disk space, Redis, and S3 write/read/tag/delete.

Never prints AWS credentials or secret values.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import uuid
from pathlib import Path
from typing import Dict
from urllib.parse import urlparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from weather_pipeline.core.config import get_runtime_env_config, load_yaml  # noqa: E402
from weather_pipeline.storage.s3_storage import build_s3_backend_from_settings  # noqa: E402


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _mask_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.password:
        netloc = f"{parsed.username or ''}:***@{parsed.hostname or ''}"
        if parsed.port:
            netloc += f":{parsed.port}"
        return parsed._replace(netloc=netloc).geturl()
    return url


def check_scratch_disk(scratch_dir: Path, min_free_gb: float) -> bool:
    scratch_dir.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(scratch_dir)
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    ok = free_gb >= min_free_gb
    status = "PASS" if ok else "FAIL"
    print(f"[DISK]  {status}: scratch_dir={scratch_dir} free={free_gb:.2f} GiB / total={total_gb:.2f} GiB (min={min_free_gb:.2f} GiB)")
    return ok


def check_redis(broker_url: str) -> bool:
    try:
        import redis
    except ImportError as exc:
        print(f"[REDIS] FAIL: redis package unavailable: {exc}")
        return False
    try:
        client = redis.from_url(broker_url, socket_connect_timeout=5, socket_timeout=5)
        pong = client.ping()
        print(f"[REDIS] PASS: {_mask_url(broker_url)} PING={pong}")
        return bool(pong)
    except Exception as exc:
        print(f"[REDIS] FAIL: {_mask_url(broker_url)} error={exc}")
        return False


def check_s3(settings_cfg: Dict[str, object]) -> bool:
    backend = build_s3_backend_from_settings(settings_cfg)
    if backend is None:
        print("[S3]    SKIP: STORAGE_BACKEND is not 's3'")
        return True
    client = backend._get_client()
    probe_key = backend.build_key(f"_healthcheck/probe_{uuid.uuid4().hex[:12]}.txt")
    payload = b"spartan-weather-check-config-probe\n"
    try:
        # 1. Write
        client.put_object(Bucket=backend.bucket_name, Key=probe_key, Body=payload, ContentType="text/plain")
        # 2. Read & verify size
        obj = client.get_object(Bucket=backend.bucket_name, Key=probe_key)
        body = obj["Body"].read()
        if body != payload:
            print(f"[S3]    FAIL: read-back mismatch on s3://{backend.bucket_name}/{probe_key}")
            return False
        # 3. Tag
        client.put_object_tagging(
            Bucket=backend.bucket_name,
            Key=probe_key,
            Tagging={"TagSet": [{"Key": "expired", "Value": "false"}]},
        )
        tags = client.get_object_tagging(Bucket=backend.bucket_name, Key=probe_key).get("TagSet", [])
        tag_map = {t["Key"]: t["Value"] for t in tags}
        if tag_map.get("expired") != "false":
            print(f"[S3]    FAIL: tag verification failed on s3://{backend.bucket_name}/{probe_key}: {tag_map}")
            return False
        # 4. Delete
        client.delete_object(Bucket=backend.bucket_name, Key=probe_key)
        print(
            f"[S3]    PASS: bucket={backend.bucket_name} prefix={backend.prefix or '(root)'} "
            f"endpoint={backend.endpoint_url or 'AWS'} write/read/tag/delete OK"
        )
        return True
    except Exception as exc:
        print(f"[S3]    FAIL: bucket={backend.bucket_name} key={probe_key} error={exc}")
        try:
            client.delete_object(Bucket=backend.bucket_name, Key=probe_key)
        except Exception:
            pass
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify scratch disk, Redis, and S3 write/read/tag/delete.")
    parser.add_argument("--env-file", type=Path, default=PROJECT_ROOT / ".env", help="Optional .env file to load")
    parser.add_argument("--skip-redis", action="store_true", help="Skip Redis PING check")
    parser.add_argument("--skip-s3", action="store_true", help="Skip S3 probe")
    args = parser.parse_args()

    _load_dotenv_if_present(args.env_file)
    settings_cfg = load_yaml(PROJECT_ROOT / "config" / "settings.yaml")
    env_cfg = get_runtime_env_config(settings_cfg, project_root=PROJECT_ROOT)

    print(
        f"[CFG]   backend={env_cfg.storage_backend} region={env_cfg.aws_region} "
        f"s3_bucket={env_cfg.s3_bucket or '(unset)'} expire_mode={env_cfg.s3_expire_mode} "
        f"concurrency={env_cfg.celery_concurrency} "
        f"raw_max_age_h={env_cfg.raw_max_age_hours} "
        f"aws_keys={'set' if os.environ.get('AWS_ACCESS_KEY_ID') else 'iam-or-unset'}"
    )
    models_cfg = (load_yaml(PROJECT_ROOT / "config" / "models.yaml") or {}).get("models", {})
    from weather_pipeline.storage.archive import resolve_keep_runs  # noqa: E402

    print("[CFG]   keep_runs per model: " + ", ".join(f"{m}={resolve_keep_runs(c)}" for m, c in models_cfg.items()))
    if os.environ.get("S3_KEEP_RUNS"):
        print("[CFG]   WARN: S3_KEEP_RUNS is set but ignored; set keep_runs per model in config/models.yaml")

    ok = check_scratch_disk(env_cfg.scratch_dir, env_cfg.min_free_disk_gb)
    if not args.skip_redis:
        ok = check_redis(env_cfg.celery_broker_url) and ok
    if not args.skip_s3:
        ok = check_s3(settings_cfg) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
