#!/usr/bin/env python3
"""Apply deploy/s3_lifecycle.json to an S3/MinIO bucket (only runs when explicitly invoked)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import boto3

REPO_ROOT = Path(__file__).resolve().parent.parent


def apply_lifecycle(bucket: str, lifecycle_path: Path, endpoint_url: str | None = None, region: str = "us-east-1") -> None:
    cfg = json.loads(lifecycle_path.read_text(encoding="utf-8"))
    kw = {"region_name": region}
    if endpoint_url:
        kw["endpoint_url"] = endpoint_url
    client = boto3.client("s3", **kw)
    client.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration=cfg)
    print(f"Applied lifecycle rules from {lifecycle_path} to s3://{bucket}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default=os.environ.get("S3_BUCKET", "weather-local"))
    ap.add_argument("--endpoint-url", default=os.environ.get("AWS_ENDPOINT_URL") or None)
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument("--lifecycle", type=Path, default=REPO_ROOT / "deploy" / "s3_lifecycle.json")
    args = ap.parse_args()
    apply_lifecycle(args.bucket, args.lifecycle, endpoint_url=args.endpoint_url, region=args.region)


if __name__ == "__main__":
    main()
