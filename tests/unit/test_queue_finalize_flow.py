"""Tests for queue-path frame -> loop -> atomic finalize cycle flow (2 layers x 3 hours)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import pytest

from weather_pipeline.pipeline.latest_runner import is_cycle_already_passed
from weather_pipeline.queue import tasks as queue_tasks
from weather_pipeline.queue.tasks import (
    _tick_cycle_finalize,
    execute_finalize_cycle_job,
    execute_frame_job,
    execute_loop_job,
    set_local_finalize_counter,
    set_local_loop_counter,
)
from weather_pipeline.storage.s3_storage import S3StorageBackend


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: Dict[tuple[str, str], Dict[str, Any]] = {}
        self.tags: Dict[tuple[str, str], List[Dict[str, str]]] = {}

    def upload_file(self, Filename: str, Bucket: str, Key: str, ExtraArgs: Any = None, Config: Any = None) -> None:
        self.objects[(Bucket, Key)] = {"bytes": Path(Filename).read_bytes()}

    def put_object(self, Bucket: str, Key: str, Body: bytes, ContentType: str = "application/octet-stream", CacheControl: str | None = None) -> None:
        raw = Body.encode("utf-8") if isinstance(Body, str) else bytes(Body)
        self.objects[(Bucket, Key)] = {"bytes": raw}

    def head_object(self, Bucket: str, Key: str) -> Dict[str, Any]:
        obj = self.objects.get((Bucket, Key))
        if obj is None:
            raise FileNotFoundError(Key)
        return {"ContentLength": len(obj["bytes"])}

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
        contents = [{"Key": k} for (b, k) in sorted(self.objects.keys()) if b == Bucket and k.startswith(Prefix)]
        return {"Contents": contents, "IsTruncated": False}

    def put_object_tagging(self, Bucket: str, Key: str, Tagging: Dict[str, Any]) -> None:
        self.tags[(Bucket, Key)] = list(Tagging.get("TagSet", []))


def _setup_fake_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    scratch = tmp_path / "scratch"
    (repo / "config").mkdir(parents=True)
    (repo / "config" / "settings.yaml").write_text(
        "storage:\n  backend: s3\n  s3:\n    bucket: wx-test\n    prefix: weather-output\n",
        encoding="utf-8",
    )
    (repo / "config" / "models.yaml").write_text(
        "models:\n  hrrr:\n    default_region: CONUS_hrrr\n    keep_runs: 12\n",
        encoding="utf-8",
    )
    (scratch / "raw" / "hrrr" / "20261214" / "00").mkdir(parents=True)
    for h in (0, 1, 2):
        (scratch / "raw" / "hrrr" / "20261214" / "00" / f"hrrr.t00z.wrfsfcf{h:02d}.grib2").write_bytes(b"GRIB")
    return repo, scratch


def _fake_run_latest_factory(scratch: Path, fail_hour_layer: tuple[int, str] | None = None):
    def _fake_run_latest(**kwargs: Any) -> Dict[str, Any]:
        model = kwargs["models"][0]
        layer = kwargs["layers"][0]
        cycle = kwargs["cycle_override"]
        hours = kwargs["hours_override"]
        no_gif = kwargs.get("no_gif", True)
        no_video = kwargs.get("no_video", True)
        # Never allow update_pointers=True from frame/loop jobs
        assert kwargs.get("update_pointers") is False

        base = scratch / "output" / model / layer / "CONUS_hrrr"
        sdir = base / "single" / cycle
        sdir.mkdir(parents=True, exist_ok=True)
        for h in hours:
            if fail_hour_layer and (int(h), layer) == fail_hour_layer:
                return {"results": [{"model": model, "layer": layer, "new_cycle": cycle, "status": "FAILED", "reason": "boom"}]}
            (sdir / f"f{int(h):03d}.png").write_bytes(f"PNG-{layer}-{h}".encode())

        if not no_gif:
            gdir = base / "gif" / cycle
            gdir.mkdir(parents=True, exist_ok=True)
            (gdir / f"{layer}_000_002.gif").write_bytes(b"GIF_BYTES")
        if not no_video:
            vdir = base / "video" / cycle
            vdir.mkdir(parents=True, exist_ok=True)
            (vdir / f"{layer}_000_002.mp4").write_bytes(b"MP4_BYTES")

        manifest = {
            "run_id": cycle,
            "summary": {
                "status": "complete",
                "frames_succeeded": len(hours),
                "frames_failed": 0,
                "qc_passed": True,
            },
        }
        (sdir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return {"results": [{"model": model, "layer": layer, "new_cycle": cycle, "status": "VERIFIED"}]}

    return _fake_run_latest


def test_queue_frame_loop_finalize_2x3_and_concurrent_finalize(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    repo, scratch = _setup_fake_repo(tmp_path)
    monkeypatch.setenv("SCRATCH_DIR", str(scratch))
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET", "wx-test")
    monkeypatch.setenv("S3_PREFIX", "weather-output")

    fake_s3 = _FakeS3Client()
    backend = S3StorageBackend(bucket_name="wx-test", prefix="weather-output", upload_workers=1, s3_client=fake_s3)
    monkeypatch.setattr("weather_pipeline.storage.s3_storage.build_s3_backend_from_settings", lambda *a, **kw: backend)
    monkeypatch.setattr("weather_pipeline.pipeline.latest_runner.run_latest", _fake_run_latest_factory(scratch))

    layers = ["temperature_2m", "precip_1h"]
    hours = [0, 1, 2]
    cycle = "20261214_00z"
    expected_spec = {
        "model_path": "hrrr",
        "region": "CONUS_hrrr",
        "layers": {lid: list(hours) for lid in layers},
        "no_video": False,
    }
    fkey = f"finalize_rem:hrrr:{cycle}"
    set_local_finalize_counter(fkey, len(layers) * len(hours) + len(layers))  # 6 frames + 2 loops = 8
    finalize_meta = {"counter_key": fkey, "expected_spec": expected_spec, "backend": "local"}

    loop_metas = {}
    for lid in layers:
        ckey = f"loop_rem:hrrr:{cycle}:{lid}"
        set_local_loop_counter(ckey, len(hours))
        loop_metas[lid] = {"counter_key": ckey, "hours": hours, "backend": "local"}

    # Run first 5 frames — no latest.json, no runs_index.json, raw & local PNGs still present
    for lid, h in [("temperature_2m", 0), ("temperature_2m", 1), ("temperature_2m", 2), ("precip_1h", 0), ("precip_1h", 1)]:
        execute_frame_job(
            str(repo), "hrrr", cycle, h, lid,
            loop_meta=loop_metas[lid], finalize_meta=finalize_meta,
        )

    assert not any(k.endswith("latest.json") or k.endswith("runs_index.json") for (_, k) in fake_s3.objects)
    assert (scratch / "raw" / "hrrr" / "20261214" / "00" / "hrrr.t00z.wrfsfcf00.grib2").exists()
    assert (scratch / "output" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "gif" / cycle / "temperature_2m_000_002.gif").exists()

    # Final frame triggers precip_1h loop + finalize
    execute_frame_job(
        str(repo), "hrrr", cycle, 2, "precip_1h",
        loop_meta=loop_metas["precip_1h"], finalize_meta=finalize_meta,
    )

    # Verify GIF + MP4 + latest.json + runs_index.json uploaded, and local scratch cleaned
    keys = [k for (_, k) in fake_s3.objects]
    assert sum(1 for k in keys if k.endswith(".png")) == 6
    assert sum(1 for k in keys if k.endswith(".gif")) == 2
    assert sum(1 for k in keys if k.endswith(".mp4")) == 2
    assert sum(1 for k in keys if k.endswith("latest.json")) == 6  # 2 layers x (single, gif, video)
    assert any(k.endswith("hrrr/runs_index.json") for k in keys)
    assert not (scratch / "raw" / "hrrr" / "20261214" / "00" / "hrrr.t00z.wrfsfcf00.grib2").exists()
    assert not (scratch / "output" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / cycle).exists()

    # Prove finalize runs ONLY ONCE even when concurrent last jobs race on counter == 0
    calls = []
    orig_fin = queue_tasks.execute_finalize_cycle_job
    monkeypatch.setattr(queue_tasks, "execute_finalize_cycle_job", lambda **kw: calls.append(kw) or {"status": "FINALIZED"})
    set_local_finalize_counter("race_key", 2)
    fmeta_race = {"counter_key": "race_key", "expected_spec": expected_spec, "backend": "local"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_tick_cycle_finalize, str(repo), "hrrr", cycle, fmeta_race, "full", "full", 1)
        f2 = pool.submit(_tick_cycle_finalize, str(repo), "hrrr", cycle, fmeta_race, "full", "full", 1)
        f1.result()
        f2.result()
    assert len(calls) == 1
    monkeypatch.setattr(queue_tasks, "execute_finalize_cycle_job", orig_fin)


def test_failed_frame_keeps_latest_unchanged_and_midcycle_restart_resumes_only_missing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo, scratch = _setup_fake_repo(tmp_path)
    monkeypatch.setenv("SCRATCH_DIR", str(scratch))
    monkeypatch.setenv("STORAGE_BACKEND", "s3")
    monkeypatch.setenv("S3_BUCKET", "wx-test")
    monkeypatch.setenv("S3_PREFIX", "weather-output")

    fake_s3 = _FakeS3Client()
    backend = S3StorageBackend(bucket_name="wx-test", prefix="weather-output", upload_workers=1, s3_client=fake_s3)
    # Seed prior latest.json
    backend.put_json("hrrr/temperature_2m/CONUS_hrrr/single/latest.json", {"run_id": "20261213_18z"})
    backend.put_json("hrrr/precip_1h/CONUS_hrrr/single/latest.json", {"run_id": "20261213_18z"})
    monkeypatch.setattr("weather_pipeline.storage.s3_storage.build_s3_backend_from_settings", lambda *a, **kw: backend)
    # Fail precip_1h f002
    monkeypatch.setattr(
        "weather_pipeline.pipeline.latest_runner.run_latest",
        _fake_run_latest_factory(scratch, fail_hour_layer=(2, "precip_1h")),
    )

    layers = ["temperature_2m", "precip_1h"]
    hours = [0, 1, 2]
    cycle = "20261214_00z"
    expected_spec = {"model_path": "hrrr", "region": "CONUS_hrrr", "layers": {lid: list(hours) for lid in layers}, "no_video": False}
    fkey = f"finalize_rem:hrrr:{cycle}"
    set_local_finalize_counter(fkey, len(layers) * len(hours) + len(layers))
    finalize_meta = {"counter_key": fkey, "expected_spec": expected_spec, "backend": "local"}

    loop_metas = {}
    for lid in layers:
        ckey = f"loop_rem:hrrr:{cycle}:{lid}"
        set_local_loop_counter(ckey, len(hours))
        loop_metas[lid] = {"counter_key": ckey, "hours": hours, "backend": "local"}

    for lid in layers:
        for h in hours:
            execute_frame_job(str(repo), "hrrr", cycle, h, lid, loop_meta=loop_metas[lid], finalize_meta=finalize_meta)

    # Complete layer (temperature_2m) IS published (partial finalize), failed layer (precip_1h) stays at 20261213_18z
    assert backend.get_json("hrrr/temperature_2m/CONUS_hrrr/single/latest.json")["run_id"] == cycle
    assert backend.get_json("hrrr/precip_1h/CONUS_hrrr/single/latest.json")["run_id"] == "20261213_18z"
    assert (scratch / "raw" / "hrrr" / "20261214" / "00" / "hrrr.t00z.wrfsfcf00.grib2").exists()
    assert (scratch / "output" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / cycle / "f000.png").exists()

    # Mid-cycle restart check: precip_1h did NOT finalize -> NOT treated as done; temperature_2m IS done
    assert is_cycle_already_passed(
        scratch / "output", "hrrr", "precip_1h", "CONUS_hrrr", cycle, 3, s3_backend=backend
    ) is False
    t2m_manifest = scratch / "output" / "hrrr" / "temperature_2m" / "CONUS_hrrr" / "single" / cycle / "manifest.json"
    saved_manifest = t2m_manifest.read_bytes()
    t2m_manifest.unlink()
    assert is_cycle_already_passed(
        scratch / "output", "hrrr", "temperature_2m", "CONUS_hrrr", cycle, 3, s3_backend=backend
    ) is True
    t2m_manifest.write_bytes(saved_manifest)

    # Retry only missing frame (precip_1h f002) + loop + finalize succeeds
    monkeypatch.setattr("weather_pipeline.pipeline.latest_runner.run_latest", _fake_run_latest_factory(scratch))
    set_local_finalize_counter(fkey, 2)
    execute_frame_job(str(repo), "hrrr", cycle, 2, "precip_1h", finalize_meta=finalize_meta)
    execute_loop_job(str(repo), "hrrr", cycle, "precip_1h", hours, finalize_meta=finalize_meta)
    assert backend.get_json("hrrr/precip_1h/CONUS_hrrr/single/latest.json")["run_id"] == cycle
    assert not (scratch / "raw" / "hrrr" / "20261214" / "00" / "hrrr.t00z.wrfsfcf00.grib2").exists()
