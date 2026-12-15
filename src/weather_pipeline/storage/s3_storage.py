"""AWS S3 storage backend for published outputs and optional raw GRIB pre-staging."""

from __future__ import annotations

import json
import mimetypes
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .base import BaseStorageBackend
from ..core.exceptions import StorageError

_CONTENT_TYPES = {
    ".png": "image/png",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
    ".json": "application/json",
    ".grib2": "application/octet-stream",
}


def guess_content_type(path: Path) -> str:
    ct = _CONTENT_TYPES.get(path.suffix.lower())
    if ct:
        return ct
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


class S3StorageBackend(BaseStorageBackend):
    """Stores generated outputs into an AWS S3 (or S3-compatible MinIO) bucket."""

    def __init__(
        self,
        bucket_name: str,
        prefix: str = "",
        region: str = "us-east-1",
        endpoint_url: Optional[str] = None,
        upload_workers: int = 4,
        cache_control_immutable: str = "public, max-age=31536000, immutable",
        cache_control_pointer: str = "public, max-age=60",
        public_base_url: str = "",
        expire_mode: str = "none",
        s3_client: Optional[Any] = None,
    ) -> None:
        self.bucket_name = bucket_name
        self.prefix = prefix.strip("/")
        self.region = region
        self.endpoint_url = endpoint_url.strip() if isinstance(endpoint_url, str) and endpoint_url.strip() else None
        self.upload_workers = max(1, int(upload_workers))
        self.cache_control_immutable = cache_control_immutable
        self.cache_control_pointer = cache_control_pointer
        self.public_base_url = public_base_url.strip().rstrip("/")
        self.expire_mode = expire_mode.strip().lower() if expire_mode else "none"
        self._s3_client: Optional[Any] = s3_client
        self._transfer_config: Optional[Any] = None

    def _get_client(self) -> Any:
        if self._s3_client is None:
            import os
            import boto3
            from botocore.config import Config

            # Strip empty AWS credential env vars so boto3/botocore falls back to EC2 IAM role (IMDSv2).
            for env_k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
                if env_k in os.environ and not os.environ[env_k].strip():
                    os.environ.pop(env_k, None)

            cfg = Config(
                max_pool_connections=max(10, self.upload_workers * 2),
                retries={"max_attempts": 5, "mode": "standard"},
            )
            kwargs: Dict[str, Any] = {"region_name": self.region, "config": cfg}
            if self.endpoint_url:
                kwargs["endpoint_url"] = self.endpoint_url
            self._s3_client = boto3.client("s3", **kwargs)
        return self._s3_client

    def _get_transfer_config(self) -> Any:
        if self._transfer_config is None:
            try:
                from boto3.s3.transfer import TransferConfig

                self._transfer_config = TransferConfig(max_concurrency=self.upload_workers)
            except ImportError:
                return None
        return self._transfer_config

    def build_key(self, relative_destination: str, prefix_override: Optional[str] = None) -> str:
        rel = relative_destination.lstrip("/")
        pfx = self.prefix if prefix_override is None else prefix_override.strip("/")
        return f"{pfx}/{rel}" if pfx else rel

    def save_artifact(
        self,
        local_source: Path,
        relative_destination: str,
        cache_control: Optional[str] = None,
        content_type: Optional[str] = None,
        prefix_override: Optional[str] = None,
    ) -> str:
        key = self.build_key(relative_destination, prefix_override=prefix_override)
        extra_args: Dict[str, Any] = {
            "ContentType": content_type or guess_content_type(local_source),
        }
        if cache_control:
            extra_args["CacheControl"] = cache_control
        try:
            client = self._get_client()
            tcfg = self._get_transfer_config()
            kwargs: Dict[str, Any] = {"ExtraArgs": extra_args}
            if tcfg is not None:
                kwargs["Config"] = tcfg
            client.upload_file(
                str(local_source),
                self.bucket_name,
                key,
                **kwargs,
            )
            return f"s3://{self.bucket_name}/{key}"
        except Exception as e:
            raise StorageError(f"Failed uploading {local_source} to s3://{self.bucket_name}/{key}: {e}") from e

    def publish_run(
        self,
        local_output_root: Path,
        asset_rel_paths: Sequence[str],
        manifest_rel_path: Optional[str] = None,
        pointer_rel_paths: Sequence[str] = (),
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        verify: bool = True,
    ) -> List[str]:
        """Upload run artifacts in strict order with count+size verification and retry/backoff.

        Order:
          1. Upload assets (PNG/GIF/MP4) + manifest.json
          2. Verify every uploaded asset + manifest on S3 (count + byte size)
          3. Upload pointer files (runs.json, latest.json, runs_index.json) and verify them
        If any upload or verification fails after retries, raises StorageError without
        updating pointer files (latest.json).
        """
        assets = [p for p in asset_rel_paths if (local_output_root / p).exists()]
        data_rels = list(assets)
        if manifest_rel_path and (local_output_root / manifest_rel_path).exists():
            data_rels.append(manifest_rel_path)

        uploaded: List[str] = []
        if data_rels:
            uploaded.extend(
                self._upload_and_verify_batch(
                    local_output_root=local_output_root,
                    rel_paths=data_rels,
                    cache_control=self.cache_control_immutable,
                    max_retries=max_retries,
                    backoff_base_s=backoff_base_s,
                    verify=verify,
                )
            )

        ptr_rels = [p for p in pointer_rel_paths if (local_output_root / p).exists()]
        if ptr_rels:
            uploaded.extend(
                self._upload_and_verify_batch(
                    local_output_root=local_output_root,
                    rel_paths=ptr_rels,
                    cache_control=self.cache_control_pointer,
                    max_retries=max_retries,
                    backoff_base_s=backoff_base_s,
                    verify=verify,
                    parallel=False,
                )
            )
        return uploaded

    def _upload_and_verify_batch(
        self,
        local_output_root: Path,
        rel_paths: Sequence[str],
        cache_control: str,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        verify: bool = True,
        parallel: bool = True,
    ) -> List[str]:
        attempts = max(1, int(max_retries))
        last_exc: Optional[Exception] = None
        for attempt in range(1, attempts + 1):
            try:
                batch_uploaded: List[str] = []
                if parallel and self.upload_workers > 1 and len(rel_paths) > 1:
                    with ThreadPoolExecutor(max_workers=min(self.upload_workers, len(rel_paths))) as pool:
                        futs = [
                            pool.submit(
                                self.save_artifact,
                                local_output_root / rel,
                                rel,
                                cache_control,
                            )
                            for rel in rel_paths
                        ]
                        batch_uploaded.extend(f.result() for f in futs)
                else:
                    for rel in rel_paths:
                        batch_uploaded.append(
                            self.save_artifact(local_output_root / rel, rel, cache_control=cache_control)
                        )
                if verify:
                    self.verify_uploaded_objects(local_output_root, rel_paths)
                return batch_uploaded
            except Exception as exc:
                last_exc = exc
                if attempt < attempts and backoff_base_s > 0:
                    time.sleep(backoff_base_s * (2 ** (attempt - 1)))
        raise StorageError(f"S3 upload/verify failed after {attempts} attempt(s): {last_exc}") from last_exc

    def verify_uploaded_objects(self, local_output_root: Path, rel_paths: Sequence[str]) -> Tuple[int, int]:
        """Verify every object exists on S3 and its ContentLength matches local file size."""
        client = self._get_client()
        verified_count = 0
        total_bytes = 0
        for rel in rel_paths:
            local_file = local_output_root / rel
            if not local_file.exists():
                raise StorageError(f"Cannot verify missing local file: {local_file}")
            expected_size = local_file.stat().st_size
            key = self.build_key(rel)
            try:
                head = client.head_object(Bucket=self.bucket_name, Key=key)
            except Exception as exc:
                raise StorageError(f"Verification head_object failed for s3://{self.bucket_name}/{key}: {exc}") from exc
            remote_size = int(head.get("ContentLength", -1))
            if remote_size != expected_size:
                raise StorageError(
                    f"Size mismatch for s3://{self.bucket_name}/{key}: remote={remote_size} != local={expected_size}"
                )
            verified_count += 1
            total_bytes += remote_size
        if verified_count != len(rel_paths):
            raise StorageError(f"Object count mismatch: verified={verified_count} != expected={len(rel_paths)}")
        return verified_count, total_bytes

    def get_object_bytes(self, relative_destination: str) -> Optional[bytes]:
        key = self.build_key(relative_destination)
        try:
            client = self._get_client()
            resp = client.get_object(Bucket=self.bucket_name, Key=key)
            return resp["Body"].read()
        except Exception:
            return None

    def get_json(self, relative_destination: str) -> Optional[Dict[str, Any]]:
        raw = self.get_object_bytes(relative_destination)
        if raw is None:
            return None
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def put_json(
        self,
        relative_destination: str,
        payload: Dict[str, Any],
        cache_control: Optional[str] = None,
    ) -> str:
        key = self.build_key(relative_destination)
        body = json.dumps(payload, indent=2).encode("utf-8")
        try:
            client = self._get_client()
            kwargs: Dict[str, Any] = {
                "Bucket": self.bucket_name,
                "Key": key,
                "Body": body,
                "ContentType": "application/json",
            }
            if cache_control:
                kwargs["CacheControl"] = cache_control
            client.put_object(**kwargs)
            return f"s3://{self.bucket_name}/{key}"
        except Exception as exc:
            raise StorageError(f"Failed uploading JSON to s3://{self.bucket_name}/{key}: {exc}") from exc

    def list_keys(self, relative_prefix: str = "") -> List[str]:
        """List all object keys under build_key(relative_prefix) using list_objects_v2."""
        client = self._get_client()
        pfx = self.build_key(relative_prefix)
        if pfx and not pfx.endswith("/"):
            pfx = pfx + "/"
        keys: List[str] = []
        token: Optional[str] = None
        while True:
            kwargs: Dict[str, Any] = {"Bucket": self.bucket_name, "Prefix": pfx}
            if token:
                kwargs["ContinuationToken"] = token
            resp = client.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []) or []:
                if "Key" in item:
                    keys.append(str(item["Key"]))
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return keys

    def tag_objects_expired(self, keys: Sequence[str], tag_key: str = "expired", tag_value: str = "true") -> int:
        """Tag S3 objects with expired=true (used when S3_EXPIRE_MODE=tag; never deletes)."""
        client = self._get_client()
        tagged = 0
        for key in keys:
            client.put_object_tagging(
                Bucket=self.bucket_name,
                Key=key,
                Tagging={"TagSet": [{"Key": tag_key, "Value": tag_value}]},
            )
            tagged += 1
        return tagged

    def stage_raw_files(
        self,
        raw_files: Sequence[Path],
        model: str,
        run_id: str,
        raw_prefix: str = "raw",
    ) -> List[str]:
        """Upload downloaded GRIB2 slices to s3://<bucket>/<raw_prefix>/<model>/<run_id>/."""
        staged: List[str] = []
        for p in raw_files:
            if p.exists():
                rel = f"{model}/{run_id}/{p.name}"
                staged.append(
                    self.save_artifact(
                        p,
                        rel,
                        cache_control=self.cache_control_immutable,
                        prefix_override=raw_prefix,
                    )
                )
        return staged

    def exists(self, relative_destination: str) -> bool:
        key = self.build_key(relative_destination)
        try:
            client = self._get_client()
            client.head_object(Bucket=self.bucket_name, Key=key)
            return True
        except Exception:
            return False


def build_s3_backend_from_settings(settings_cfg: Dict[str, Any], s3_client: Optional[Any] = None) -> Optional[S3StorageBackend]:
    """Build S3StorageBackend when storage.backend == 's3' (supports env var overrides for Docker/AWS)."""
    from ..core.config import get_runtime_env_config

    env_cfg = get_runtime_env_config(settings_cfg)
    if env_cfg.storage_backend != "s3":
        return None
    if not env_cfg.s3_bucket:
        raise StorageError("storage.backend is 's3' but S3_BUCKET / storage.s3.bucket is empty")
    s3_cfg = (settings_cfg or {}).get("storage", {}).get("s3", {}) or {}
    return S3StorageBackend(
        bucket_name=env_cfg.s3_bucket,
        prefix=env_cfg.s3_prefix,
        region=env_cfg.aws_region,
        endpoint_url=env_cfg.s3_endpoint_url,
        upload_workers=int(s3_cfg.get("upload_workers", 4)),
        cache_control_immutable=str(s3_cfg.get("cache_control_immutable", "public, max-age=31536000, immutable")),
        cache_control_pointer=str(s3_cfg.get("cache_control_pointer", "public, max-age=60")),
        public_base_url=env_cfg.public_base_url,
        expire_mode=env_cfg.s3_expire_mode,
        s3_client=s3_client,
    )
