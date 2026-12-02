"""Unit tests for S3StorageBackend, upload ordering, metadata, raw staging, and latest_runner wiring."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest
import yaml

from weather_pipeline.core.exceptions import StorageError
from weather_pipeline.pipeline.latest_runner import update_pointers_if_valid
from weather_pipeline.storage.s3_storage import S3StorageBackend, build_s3_backend_from_settings

REPO_ROOT = Path(__file__).resolve().parents[2]


class FakeS3Client:
    """In-memory fake S3 client recording upload_file calls in exact execution order."""

    def __init__(self, fail_first_n: int = 0) -> None:
        self.uploads: List[Dict[str, Any]] = []
        self.fail_first_n = fail_first_n
        self.attempts = 0

    def upload_file(
        self,
        Filename: str,
        Bucket: str,
        Key: str,
        ExtraArgs: Dict[str, Any] | None = None,
        Config: Any = None,
    ) -> None:
        self.attempts += 1
        if self.attempts <= self.fail_first_n:
            raise RuntimeError("transient S3 error")
        self.uploads.append(
            {
                "filename": Filename,
                "bucket": Bucket,
                "key": Key,
                "extra_args": dict(ExtraArgs or {}),
                "config": Config,
                "bytes": Path(Filename).read_bytes(),
            }
        )

    def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        for u in self.uploads:
            if u["bucket"] == Bucket and u["key"] == Key:
                return {"ContentLength": len(u["bytes"])}
        raise FileNotFoundError(Key)


def test_settings_yaml_storage_block() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "config" / "settings.yaml").read_text())
    st = cfg["storage"]
    assert st["backend"] == "local"
    assert build_s3_backend_from_settings(cfg) is None
    assert st["s3"]["cache_control_immutable"]
    assert "60" in st["s3"]["cache_control_pointer"]
    assert st["raw_stage"]["enabled"] is False


def test_s3_publish_run_order_content_type_and_cache_control(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    base = out_root / "gfs" / "temperature_2m" / "CONUS_mercator"
    sdir = base / "single" / "20261130_06z"
    gdir = base / "gif" / "20261130_06z"
    sdir.mkdir(parents=True)
    gdir.mkdir(parents=True)

    (sdir / "f000.png").write_bytes(b"png0")
    (sdir / "f003.png").write_bytes(b"png3")
    (gdir / "anim.gif").write_bytes(b"gif0")

    fake = FakeS3Client()
    backend = S3StorageBackend(
        bucket_name="wx-prod",
        prefix="weather-output",
        upload_workers=1,
        s3_client=fake,
    )

    advanced = update_pointers_if_valid(
        output_root=out_root,
        model="gfs",
        layer_id="temperature_2m",
        region="CONUS_mercator",
        run_id="20261130_06z",
        frame_names=["f000.png", "f003.png"],
        gif_names=["anim.gif"],
        manifest={"run_id": "20261130_06z", "frames": ["f000.png", "f003.png"]},
        qc_passed=True,
        s3_backend=backend,
    )
    assert advanced is True

    keys = [u["key"] for u in fake.uploads]
    # 1. Assets (PNGs + GIF) first
    assert keys[:3] == [
        "weather-output/gfs/temperature_2m/CONUS_mercator/single/20261130_06z/f000.png",
        "weather-output/gfs/temperature_2m/CONUS_mercator/single/20261130_06z/f003.png",
        "weather-output/gfs/temperature_2m/CONUS_mercator/gif/20261130_06z/anim.gif",
    ]
    # 2. Manifest next
    assert keys[3] == "weather-output/gfs/temperature_2m/CONUS_mercator/single/20261130_06z/manifest.json"
    # 3. Pointers last (runs.json / latest.json)
    assert keys[4:] == [
        "weather-output/gfs/temperature_2m/CONUS_mercator/single/runs.json",
        "weather-output/gfs/temperature_2m/CONUS_mercator/single/latest.json",
        "weather-output/gfs/temperature_2m/CONUS_mercator/gif/runs.json",
        "weather-output/gfs/temperature_2m/CONUS_mercator/gif/latest.json",
    ]

    by_key = {u["key"]: u for u in fake.uploads}
    assert by_key[keys[0]]["extra_args"]["ContentType"] == "image/png"
    assert by_key[keys[0]]["extra_args"]["CacheControl"] == "public, max-age=31536000, immutable"
    assert by_key[keys[2]]["extra_args"]["ContentType"] == "image/gif"
    assert by_key[keys[3]]["extra_args"]["ContentType"] == "application/json"
    assert by_key[keys[3]]["extra_args"]["CacheControl"] == "public, max-age=31536000, immutable"
    assert by_key[keys[5]]["extra_args"]["ContentType"] == "application/json"
    assert by_key[keys[5]]["extra_args"]["CacheControl"] == "public, max-age=60"
    assert json.loads(by_key[keys[5]]["bytes"])["run_id"] == "20261130_06z"


def test_s3_raw_stage_and_retry_error(tmp_path: Path) -> None:
    grib = tmp_path / "gfs_f024.grib2"
    grib.write_bytes(b"GRIB")

    fake_ok = FakeS3Client()
    backend = S3StorageBackend(bucket_name="wx-prod", prefix="weather-output", s3_client=fake_ok)
    staged = backend.stage_raw_files([grib], model="gfs", run_id="20261130_06z", raw_prefix="raw")
    assert staged == ["s3://wx-prod/raw/gfs/20261130_06z/gfs_f024.grib2"]
    assert fake_ok.uploads[0]["extra_args"]["ContentType"] == "application/octet-stream"
    assert backend.exists("../raw/gfs/20261130_06z/gfs_f024.grib2") is False

    fake_err = FakeS3Client(fail_first_n=1)
    err_backend = S3StorageBackend(bucket_name="wx-prod", prefix="weather-output", s3_client=fake_err)
    with pytest.raises(StorageError):
        err_backend.save_artifact(grib, "gfs/test.grib2")
    # Second call succeeds after transient failure
    uri = err_backend.save_artifact(grib, "gfs/test.grib2")
    assert uri == "s3://wx-prod/weather-output/gfs/test.grib2"
