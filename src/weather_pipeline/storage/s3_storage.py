"""AWS S3 storage backend for future cloud deployments."""

from __future__ import annotations

from pathlib import Path
from typing import Optional
from .base import BaseStorageBackend
from ..core.exceptions import StorageError


class S3StorageBackend(BaseStorageBackend):
    """Stores generated outputs into a private or public AWS S3 bucket."""

    def __init__(self, bucket_name: str, prefix: str = "", region: str = "us-east-1") -> None:
        self.bucket_name = bucket_name
        self.prefix = prefix.strip("/")
        self.region = region
        self._s3_client: Optional[object] = None

    def _get_client(self):
        if self._s3_client is None:
            import boto3
            self._s3_client = boto3.client("s3", region_name=self.region)
        return self._s3_client

    def save_artifact(self, local_source: Path, relative_destination: str) -> str:
        key = f"{self.prefix}/{relative_destination.lstrip('/')}" if self.prefix else relative_destination.lstrip("/")
        try:
            client = self._get_client()
            client.upload_file(str(local_source), self.bucket_name, key)
            return f"s3://{self.bucket_name}/{key}"
        except Exception as e:
            raise StorageError(f"Failed uploading {local_source} to s3://{self.bucket_name}/{key}: {e}") from e

    def exists(self, relative_destination: str) -> bool:
        key = f"{self.prefix}/{relative_destination.lstrip('/')}" if self.prefix else relative_destination.lstrip("/")
        try:
            client = self._get_client()
            client.head_object(Bucket=self.bucket_name, Key=key)
            return True
        except Exception:
            return False
