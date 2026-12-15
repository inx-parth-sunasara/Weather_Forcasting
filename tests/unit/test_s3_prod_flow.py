"""Tests for Part A-D production S3/IONOS flow (config, verify, retry, skip, 12-run index & tagging)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from weather_pipeline.core.config import get_runtime_env_config
from weather_pipeline.core.exceptions import StorageError
from weather_pipeline.pipeline.latest_runner import (
    is_cycle_already_passed,
    read_old_latest_cycle,
    update_pointers_if_valid,
)
from weather_pipeline.storage.archive import ArchiveManager, manage_s3_runs_index
from weather_pipeline.storage.s3_storage import S3StorageBackend


class _InMemoryS3Client:
    """In-memory S3 mock supporting upload_file, put_object, get_object, head_object, list_objects_v2, tagging."""

    def __init__(self, fail_uploads: int = 0, corrupt_size_once: bool = False) -> None:
        self.objects: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.tags: Dict[tuple[str, str], List[Dict[str, str]]] = {}
        self.fail_uploads = fail_uploads
        self.corrupt_size_once = corrupt_size_once
        self.upload_calls = 0
        self.delete_calls = 0

    def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: Any = None, Config: Any = None) -> None:
        self.upload_calls += 1
        if self.fail_uploads > 0:
            self.fail_uploads -= 1
            raise RuntimeError("simulated S3 upload failure")
        data = Path(Filename).read_bytes()
        self.objects[(Bucket, Key)] = {
            "bytes": data,
            "content_type": (ExtraArgs or {}).get("ContentType", "application/octet-stream"),
            "cache_control": (ExtraArgs or {}).get("CacheControl"),
        }

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "application/octet-stream", CacheControl: str | None = None) -> None:
        raw = Body.encode("utf-8") if isinstance(Body, str) else bytes(Body)
        self.objects[(Bucket, Key)] = {
            "bytes": raw,
            "content_type": ContentType,
            "cache_control": CacheControl,
        }

    def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise FileNotFoundError(Key)
        size = len(obj["bytes"])
        if self.corrupt_size_once:
            self.corrupt_size_once = False
            size = max(0, size - 1)
        return {"ContentLength": size}

    def get_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise FileNotFoundError(Key)

        class _Body:
            def __init__(self, b: bytes) -> None:
                self._b = b

            def read(self) -> bytes:
                return self._b

        return {"Body": _Body(obj["bytes"])}

    def list_objects_v2(self, Bucket: str, Prefix: str = "", ContinuationToken: str | None = None) -> Dict[str, Any]:
        contents = [
            {"Key": k}
            for (b, k) in sorted(self.objects.keys())
            if b == Bucket and k.startswith(Prefix)
        ]
        return {"Contents": contents, "IsTruncated": False}

    def put_object_tagging(self, Bucket: str, Key: str, Tagging: Dict[str, Any]) -> None:
        self.tags[(Bucket, Key)] = list(Tagging.get("TagSet", []))

    def get_object_tagging(self, Bucket: str, Key: str) -> Dict[str, Any]:
        return {"TagSet": self.tags.get((Bucket, Key), [])}

    def delete_object(self, Bucket: str, Key: str) -> None:
        self.delete_calls += 1
        self.objects.pop((Bucket, Key), None)


def test_runtime_env_config_validation_and_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET", "prod-wx")
    monkeypatch.setenv("S3_PREFIX", "/wx-out/")
    monkeypatch.setenv("PUBLIC_BASE_URL", "https://cdn.example.com/wx/")
    monkeypatch.setenv("SCRATCH_DIR", str(tmp_path / "ssd"))
    monkeypatch.setenv("RAW_MAX_AGE_HOURS", "1.5")
    monkeypatch.setenv("MIN_FREE_DISK_GB", "10")
    monkeypatch.setenv("S3_EXPIRE_MODE", "tag")
    monkeypatch.setenv("S3_KEEP_RUNS", "12")
    monkeypatch.setenv("CELERY_CONCURRENCY", "3")

    cfg = get_runtime_env_config({})
    assert cfg.storage_backend == "s3"
    assert cfg.s3_bucket == "prod-wx"
    assert cfg.s3_prefix == "wx-out"
    assert cfg.public_base_url == "https://cdn.example.com/wx"
    assert cfg.scratch_dir == (tmp_path / "ssd")
    assert cfg.raw_max_age_hours == 1.5
    assert cfg.min_free_disk_gb == 10.0
    assert cfg.s3_expire_mode == "tag"
    assert cfg.s3_keep_runs == 12
    assert cfg.celery_concurrency == 3

    monkeypatch.setenv("S3_EXPIRE_MODE", "invalid")
    with pytest.raises(ValueError, match="S3_EXPIRE_MODE"):
        get_runtime_env_config({})


def test_proof1_and_proof3_upload_verify_cleanup_and_s3_restart_skip(tmp_path: Path) -> None:
    scratch = tmp_path / "scratch"
    out_root = scratch / "output"
    raw_root = scratch / "raw"
    raw_file = raw_root / "hrrr" / "20261214" / "00" / "hrrr.t00z.wrfsfcf00.grib2"
    raw_file.parent.mkdir(parents=True)
    raw_file.write_bytes(b"GRIB_SLICE")
    Path(f"{raw_file}.idx").write_bytes(b"IDX_SLICE")

    base = out_root / "hrrr" / "temp_2m" / "CONUS_hrrr"
    run_id = "20261214_00z"
    (base / "single" / run_id).mkdir(parents=True)
    (base / "gif" / run_id).mkdir(parents=True)
    (base / "video" / run_id).mkdir(parents=True)
    (base / "single" / run_id / "f000.png").write_bytes(b"PNG0" * 100)
    (base / "single" / run_id / "f001.png").write_bytes(b"PNG1" * 100)
    (base / "gif" / run_id / "temp_2m_000_001.gif").write_bytes(b"GIFDATA")
    (base / "video" / run_id / "temp_2m_000_001.mp4").write_bytes(b"MP4DATA")

    s3_client = _InMemoryS3Client()
    backend = S3StorageBackend(bucket_name="wx-test", prefix="weather-output", upload_workers=2, s3_client=s3_client)

    manifest = {
        "run_id": run_id,
        "summary": {"status": "complete", "frames_succeeded": 2, "frames_failed": 0, "qc_passed": True},
    }
    advanced = update_pointers_if_valid(
        output_root=out_root,
        model="hrrr",
        layer_id="temp_2m",
        region="CONUS_hrrr",
        run_id=run_id,
        frame_names=["f000.png", "f001.png"],
        gif_names=["temp_2m_000_001.gif"],
        manifest=manifest,
        qc_passed=True,
        s3_backend=backend,
        video_names=["temp_2m_000_001.mp4"],
    )
    assert advanced is True

    # Proof 1: verify S3 objects + sizes and clean local scratch
    expected_rels = [
        f"hrrr/temp_2m/CONUS_hrrr/single/{run_id}/f000.png",
        f"hrrr/temp_2m/CONUS_hrrr/single/{run_id}/f001.png",
        f"hrrr/temp_2m/CONUS_hrrr/gif/{run_id}/temp_2m_000_001.gif",
        f"hrrr/temp_2m/CONUS_hrrr/video/{run_id}/temp_2m_000_001.mp4",
        f"hrrr/temp_2m/CONUS_hrrr/single/{run_id}/manifest.json",
    ]
    cnt, total_b = backend.verify_uploaded_objects(out_root, expected_rels)
    assert cnt == 5
    assert total_b > 800

    cleaned = ArchiveManager.cleanup_verified_s3_cycle_local(
        output_root=out_root, raw_root=raw_root, model_path="hrrr", run_id=run_id, raw_files=[raw_file]
    )
    # 5 uploaded assets/manifest + 3 latest.json + 3 runs.json pointers (cleaned since db9f697)
    assert cleaned["output_files_deleted"] == 11
    assert cleaned["raw_files_deleted"] == 2
    assert not raw_file.exists()
    assert not (base / "single" / run_id).exists()

    # Proof 3: after restart / local delete, S3 manifest + latest.json prevent re-render
    assert read_old_latest_cycle(out_root, "hrrr", "temp_2m", "CONUS_hrrr", s3_backend=backend) == run_id
    assert is_cycle_already_passed(out_root, "hrrr", "temp_2m", "CONUS_hrrr", run_id, 2, s3_backend=backend) is True


def test_proof2_upload_failure_preserves_local_and_latest_then_retry_succeeds(tmp_path: Path) -> None:
    out_root = tmp_path / "output"
    base = out_root / "hrrr" / "temp_2m" / "CONUS_hrrr"
    (base / "single").mkdir(parents=True)
    # Existing prior latest.json pointing to 20261213_18z
    prior_latest = {"model": "hrrr", "run_id": "20261213_18z", "status": "complete"}
    (base / "single" / "latest.json").write_text(json.dumps(prior_latest), encoding="utf-8")

    run_id = "20261214_00z"
    (base / "single" / run_id).mkdir(parents=True)
    (base / "single" / run_id / "f000.png").write_bytes(b"PNG0")

    # Fail all 3 attempts inside publish_run
    s3_client = _InMemoryS3Client(fail_uploads=10)
    backend = S3StorageBackend(bucket_name="wx-test", prefix="weather-output", upload_workers=1, s3_client=s3_client)
    manifest = {"run_id": run_id, "summary": {"status": "complete", "frames_succeeded": 1, "frames_failed": 0, "qc_passed": True}}

    with pytest.raises(StorageError):
        backend.publish_run(
            local_output_root=out_root,
            asset_rel_paths=[f"hrrr/temp_2m/CONUS_hrrr/single/{run_id}/f000.png"],
            manifest_rel_path=None,
            pointer_rel_paths=[f"hrrr/temp_2m/CONUS_hrrr/single/latest.json"],
            max_retries=2,
            backoff_base_s=0.0,
        )

    # Local latest.json & PNG must remain untouched and S3 has no latest.json
    assert json.loads((base / "single" / "latest.json").read_text())["run_id"] == "20261213_18z"
    assert (base / "single" / run_id / "f000.png").exists()
    assert not backend.exists("hrrr/temp_2m/CONUS_hrrr/single/latest.json")

    # Retry succeeds
    s3_client.fail_uploads = 0
    advanced = update_pointers_if_valid(
        output_root=out_root,
        model="hrrr",
        layer_id="temp_2m",
        region="CONUS_hrrr",
        run_id=run_id,
        frame_names=["f000.png"],
        gif_names=[],
        manifest=manifest,
        qc_passed=True,
        s3_backend=backend,
    )
    assert advanced is True
    assert backend.get_json("hrrr/temp_2m/CONUS_hrrr/single/latest.json")["run_id"] == run_id


def test_proof4_thirteen_plus_runs_keeps_12_and_tags_older_protecting_latest() -> None:
    s3_client = _InMemoryS3Client()
    backend = S3StorageBackend(
        bucket_name="wx-test",
        prefix="weather-output",
        expire_mode="tag",
        s3_client=s3_client,
    )
    cycles = [f"202612{10 + (i // 4):02d}_{(i % 4) * 6:02d}z" for i in range(14)]
    for cid in cycles:
        backend.put_json(f"hrrr/temp_2m/CONUS_hrrr/single/{cid}/manifest.json", {"run_id": cid})

    protected_oldest = cycles[0]  # 20261210_00z
    new_runs = [{"cycle": cid, "status": "complete", "layer_count": 1} for cid in cycles]
    res = manage_s3_runs_index(
        s3_backend=backend,
        model_path="hrrr",
        keep_runs=12,
        new_runs=new_runs,
        latest_run_id=protected_oldest,
    )

    idx = backend.get_json("hrrr/runs_index.json")
    assert idx is not None
    assert len(idx["runs"]) == 12
    kept_cycles = [r["cycle"] for r in idx["runs"]]
    assert protected_oldest in kept_cycles
    assert len(res["dropped"]) == 2
    assert protected_oldest not in res["dropped"]
    assert s3_client.delete_calls == 0

    for cid in cycles:
        key = backend.build_key(f"hrrr/temp_2m/CONUS_hrrr/single/{cid}/manifest.json")
        tags = {t["Key"]: t["Value"] for t in s3_client.tags.get(("wx-test", key), [])}
        if cid in res["dropped"]:
            assert tags.get("expired") == "true"
        else:
            assert "expired" not in tags


def test_raw_max_age_protects_pending_multihour_cycle(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Multi-hour layer still pending after 3h keeps its raw even when RAW_MAX_AGE_HOURS=2."""
    import os
    from datetime import datetime, timezone

    scratch = tmp_path / "scratch"
    raw_root = scratch / "raw"
    out_root = scratch / "output"
    arch_root = scratch / "archive"
    state_file = scratch / "state" / "scheduler_state.json"
    for d in (raw_root, out_root, arch_root, state_file.parent):
        d.mkdir(parents=True, exist_ok=True)

    # Pending multi-hour cycle (20261214_00z) NOT in complete_cycles
    state_payload = {
        "models": {
            "gfs": {
                "20261214_00z": {
                    "f000": {"precip_24h": {"status": "done"}},
                    "f024": {"precip_24h": {"status": "pending"}},
                },
                "20261213_18z": {
                    "f000": {"precip_24h": {"status": "done"}},
                },
            }
        },
        "complete_cycles": {"gfs": ["20261213_18z"]},
    }
    state_file.write_text(json.dumps(state_payload), encoding="utf-8")

    pending_raw = raw_root / "gfs" / "20261214" / "00" / "gfs.t00z.pgrb2.0p25.f000.grib2"
    pending_raw.parent.mkdir(parents=True)
    pending_raw.write_bytes(b"PENDING_RAW")

    finished_raw = raw_root / "gfs" / "20261213" / "18" / "gfs.t18z.pgrb2.0p25.f000.grib2"
    finished_raw.parent.mkdir(parents=True)
    finished_raw.write_bytes(b"FINISHED_RAW")

    # Age both files by 3.5 hours (> RAW_MAX_AGE_HOURS=2)
    now_dt = datetime(2026, 12, 14, 4, 0, 0, tzinfo=timezone.utc)
    old_ts = now_dt.timestamp() - 3.5 * 3600.0
    os.utime(pending_raw, (old_ts, old_ts))
    os.utime(finished_raw, (old_ts, old_ts))

    monkeypatch.setenv("RAW_MAX_AGE_HOURS", "2")
    report = ArchiveManager.cleanup_and_archive(
        output_root=out_root,
        raw_root=raw_root,
        archive_root=arch_root,
        models_cfg={"gfs": {"keep_runs": 12}},
        settings_cfg={},
        dry_run=False,
        now_dt=now_dt,
        state_file=state_file,
    )
    assert pending_raw.exists(), "Pending multi-hour cycle raw file must NOT be deleted by age"
    assert not finished_raw.exists(), "Finished cycle raw file older than RAW_MAX_AGE_HOURS should be deleted"
    assert str(finished_raw) in report["raw_deleted"]
    assert str(pending_raw) not in report["raw_deleted"]


def test_s3_iam_role_auth_when_key_env_vars_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY must be stripped so boto3 uses EC2 IAM role (IMDSv2)."""
    import os
    import sys
    import types

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "   ")
    monkeypatch.setenv("AWS_SESSION_TOKEN", "")

    captured: Dict[str, Any] = {}

    def _fake_boto3_client(service: str, **kwargs: Any) -> str:
        captured["service"] = service
        captured["kwargs"] = kwargs
        captured["env_key"] = os.environ.get("AWS_ACCESS_KEY_ID")
        captured["env_secret"] = os.environ.get("AWS_SECRET_ACCESS_KEY")
        return "fake_client"

    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = _fake_boto3_client  # type: ignore[attr-defined]
    fake_botocore = types.ModuleType("botocore")
    fake_botocore_config = types.ModuleType("botocore.config")
    fake_botocore_config.Config = lambda **kw: kw  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setitem(sys.modules, "botocore", fake_botocore)
    monkeypatch.setitem(sys.modules, "botocore.config", fake_botocore_config)

    backend = S3StorageBackend(bucket_name="prod-wx", region="us-east-1", endpoint_url=None)
    client = backend._get_client()
    assert client == "fake_client"
    assert captured["service"] == "s3"
    assert captured["env_key"] is None
    assert captured["env_secret"] is None
    assert "endpoint_url" not in captured["kwargs"]


def test_pipeline_models_env_switch_and_hafs_archive_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PIPELINE_MODELS", raising=False)
    assert get_runtime_env_config({}).pipeline_models == ("gfs", "hrrr", "hafsa", "hafsb")

    monkeypatch.setenv("PIPELINE_MODELS", "gfs,hrrr,hafsa,hafsb,rrfs")
    assert get_runtime_env_config({}).pipeline_models == ("gfs", "hrrr", "hafsa", "hafsb", "rrfs")

    # HAFS storm partial/old cycle cleanup
    out_root = tmp_path / "output"
    raw_root = tmp_path / "raw"
    arch_root = tmp_path / "archive"
    sroot = out_root / "hafsa" / "05s" / "refc_mslp" / "HAFS_storm" / "single"
    cycles = [f"202612{10 + (i // 4):02d}_{(i % 4) * 6:02d}z" for i in range(14)]
    for cid in cycles:
        (sroot / cid).mkdir(parents=True)
        (sroot / cid / "f000.png").write_bytes(b"PNG")
    (sroot / "latest.json").write_text(json.dumps({"run_id": cycles[-1]}), encoding="utf-8")

    rep = ArchiveManager.cleanup_and_archive(
        output_root=out_root,
        raw_root=raw_root,
        archive_root=arch_root,
        models_cfg={"hafsa": {"keep_runs": 12}},
        settings_cfg={"archive": {"enabled": False}},
        dry_run=False,
    )
    assert len(rep["models"]["hafsa"]["archived"]) == 2
    assert not (sroot / cycles[0]).exists()
    assert (sroot / cycles[-1]).exists()
