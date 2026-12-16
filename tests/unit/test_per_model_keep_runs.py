"""Part C: per-model keep_runs from models.yaml; global S3_KEEP_RUNS env is ignored."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.unit.test_s3_prod_flow import _InMemoryS3Client
from weather_pipeline.storage.archive import DEFAULT_KEEP_RUNS, manage_s3_runs_index, resolve_keep_runs
from weather_pipeline.storage.s3_storage import S3StorageBackend

ROOT = Path(__file__).resolve().parents[2]


def test_resolve_keep_runs_defaults_and_ignores_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("S3_KEEP_RUNS", "2")
    assert resolve_keep_runs(None) == DEFAULT_KEEP_RUNS == 12
    assert resolve_keep_runs({}) == 12
    assert resolve_keep_runs({"keep_runs": 5}) == 5
    assert resolve_keep_runs({"keep_runs": "bad"}) == 12
    models = yaml.safe_load((ROOT / "config" / "models.yaml").read_text())["models"]
    for m in ("gfs", "hrrr", "rrfs", "hafsa", "hafsb"):
        assert resolve_keep_runs(models[m]) == 12, m


@pytest.mark.parametrize("model,keep", [("gfs", 12), ("hrrr", 5)])
def test_fake_old_runs_tagged_per_model_keep(monkeypatch: pytest.MonkeyPatch, model: str, keep: int) -> None:
    monkeypatch.setenv("S3_KEEP_RUNS", "1")  # must have no effect
    s3_client = _InMemoryS3Client()
    backend = S3StorageBackend(bucket_name="wx", prefix="weather-output", expire_mode="tag", s3_client=s3_client)
    cycles = [f"202612{1 + i // 4:02d}_{(i % 4) * 6:02d}z" for i in range(keep + 4)]
    for cid in cycles:
        backend.put_json(f"{model}/lyr/REG/single/{cid}/manifest.json", {"run_id": cid})

    res = manage_s3_runs_index(
        s3_backend=backend,
        model_path=model,
        keep_runs=resolve_keep_runs({"keep_runs": keep}),
        new_runs=[{"cycle": c, "status": "complete"} for c in cycles],
        latest_run_id=cycles[-1],
    )
    idx = backend.get_json(f"{model}/runs_index.json")
    assert idx["keep_runs"] == keep
    assert [r["cycle"] for r in idx["runs"]] == sorted(cycles, reverse=True)[:keep]
    assert sorted(res["dropped"]) == sorted(cycles)[:4]
    assert s3_client.delete_calls == 0
    for cid in cycles:
        key = backend.build_key(f"{model}/lyr/REG/single/{cid}/manifest.json")
        tags = {t["Key"]: t["Value"] for t in s3_client.tags.get(("wx", key), [])}
        assert (tags.get("expired") == "true") == (cid in res["dropped"])
