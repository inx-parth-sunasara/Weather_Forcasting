"""Unit tests for Step 3 separate render and GIF ProcessPoolExecutors."""

from __future__ import annotations

from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch
import numpy as np
import yaml

from weather_pipeline.core.config import load_config
from weather_pipeline.pipeline.latest_runner import run_latest


def test_settings_yaml_worker_limits() -> None:
    cfg = load_config(Path(__file__).resolve().parents[2] / "config")
    pcfg = cfg.app["pipeline"]
    assert pcfg["max_concurrent_workers"] == 4
    assert pcfg["gif_concurrent_workers"] == 2
    assert pcfg["loop_concurrent_workers"] == 1
    assert pcfg["download_threads"] == 6
    assert pcfg["per_source_max_concurrent"] == 4


def _setup_mini_project(tmp_path: Path, active_layers: list[str]) -> Path:
    src_cfg = Path(__file__).resolve().parents[2] / "config"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("settings.yaml", "regions.yaml", "colortables.yaml", "branding.yaml", "layers.yaml"):
        (cfg_dir / fn).write_text((src_cfg / fn).read_text())
    mcfg = yaml.safe_load((src_cfg / "models.yaml").read_text())
    mcfg["models"]["hrrr"]["active_layers"] = active_layers
    (cfg_dir / "models.yaml").write_text(yaml.safe_dump(mcfg))
    return tmp_path


def test_separate_pools_scheduling_no_dupes_and_failure_isolation(tmp_path: Path) -> None:
    """Verify render & GIF tasks use separate pools, no duplicate GIF jobs, and clean shutdown."""
    proj = _setup_mini_project(tmp_path, ["temperature_2m", "dewpoint_2m"])
    created_pools = []

    class RecordingPool:
        def __init__(self, max_workers=None, **kw):
            self.max_workers = max_workers
            self.submitted = []
            self.exited = False
            created_pools.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.exited = True
            return False

        def submit(self, fn, *args, **kwargs):
            self.submitted.append(fn.__name__)
            fut = Future()
            try:
                fut.set_result(fn(*args, **kwargs))
            except Exception as exc:
                fut.set_exception(exc)
            return fut

    def fake_dl(self, model, date, cycle, forecast_hour, relative_grib_path, relative_idx_path, queries):
        out = {}
        d = self._get_hour_cache_dir(model, date, cycle)
        d.mkdir(parents=True, exist_ok=True)
        for q in queries:
            p = d / self.build_cache_filename(model, date, cycle, forecast_hour, q["var"], q["level"], tag=q.get("tag"))
            p.write_bytes(b"GRIB")
            out[(q["var"], q["level"])] = p
        return out

    def fake_read(path, *a, **kw):
        arr = np.full((2, 2), 280.0, dtype=np.float32)
        lats = np.array([[30.0, 30.0], [31.0, 31.0]], dtype=np.float32)
        lons = np.array([[-100.0, -99.0], [-100.0, -99.0]], dtype=np.float32)
        return arr, lats, lons, {"grid_proj": None}

    def fake_render(*a, dest_path, **kw):
        Path(dest_path).parent.mkdir(parents=True, exist_ok=True)
        Path(dest_path).write_bytes(b"PNG" * 20000)

    gif_calls = []

    def fake_gif(frames, dest_path, *a, **kw):
        gif_calls.append(dest_path.name)
        if "dewpoint_2m" in dest_path.name:
            raise RuntimeError("Simulated GIF failure")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"GIF89a" * 100)

    def fake_plan(settings, pipeline_layers, model, cycle=None, max_hour=None, layers_filter=None):
        return ["temperature_2m", "dewpoint_2m"], {"temperature_2m": [0, 1], "dewpoint_2m": [0, 1]}

    with patch("concurrent.futures.ProcessPoolExecutor", RecordingPool), \
         patch("weather_pipeline.pipeline.latest_runner.resolve_latest_complete_cycle", return_value=("20261127", "08")), \
         patch("weather_pipeline.pipeline.latest_runner.get_model_layer_plan", side_effect=fake_plan), \
         patch("weather_pipeline.pipeline.latest_runner._prebuild_static_overlays", return_value=0.01), \
         patch("weather_pipeline.pipeline.latest_runner.DownloadManager.download_hour_fields", autospec=True, side_effect=fake_dl), \
         patch("weather_pipeline.pipeline.latest_runner.GribReader.read_message", side_effect=fake_read), \
         patch("weather_pipeline.pipeline.latest_runner.FastTemperatureRenderer.render_frame", side_effect=fake_render), \
         patch("weather_pipeline.pipeline.latest_runner.run_independent_value_qc", return_value={"status": "PASS", "max_diff": 0.0, "points": 8}), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.create_gif", side_effect=fake_gif), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.validate_gif", return_value=[]):
        rep = run_latest(proj, models=["hrrr"], workers=4, gif_workers=2)

    assert len(created_pools) == 2
    render_pool, gif_pool = created_pools
    assert render_pool.max_workers == 4
    assert gif_pool.max_workers == 2
    assert render_pool.exited is True
    assert gif_pool.exited is True

    assert "_gif_segment_task" not in render_pool.submitted
    assert "_render_frame_task" in render_pool.submitted
    assert "_value_qc_task" in render_pool.submitted
    assert set(gif_pool.submitted) == {"_gif_segment_task"}
    # Exactly 1 GIF job per layer (no duplicates)
    assert len(gif_calls) == 2

    by_layer = {r["layer"]: r for r in rep["results"]}
    assert by_layer["temperature_2m"]["status"] == "UPDATED"
    assert by_layer["dewpoint_2m"]["status"] == "FAILED"
    assert rep["workers"] == 4
    assert rep["gif_workers"] == 2
    assert rep["loop_workers"] == 1
