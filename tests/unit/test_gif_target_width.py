"""Unit tests for per-layer gif_target_width configuration and single-pass 1200w GIF generation."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from weather_pipeline.pipeline.latest_runner import _gif_segment_task, load_pipeline_layers


def _make_base_job(tmp_path: Path, model: str = "gfs", layer: str = "dewpoint_2m", gif_target_width=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    frames = []
    for i in range(2):
        p = tmp_path / f"f{i:03d}.png"
        p.write_bytes(b"PNG")
        frames.append(str(p))
    gdir = tmp_path / "gif"
    gdir.mkdir(parents=True, exist_ok=True)
    job = {
        "model": model,
        "layer": layer,
        "seg_idx": 0,
        "segment": "f000-f003",
        "seg_frames": frames,
        "gdir": str(gdir),
        "colortable_key": "temperature",
        "colortables": {},
        "gif_qc": {
            "max_gif_mb": 8.0,
            "pass_mean_threshold": 4.0,
            "pass_mean_threshold_1200w": 4.5,
            "pass_cb_threshold": 6.0,
        },
    }
    if gif_target_width is not None:
        job["gif_target_width"] = gif_target_width
    return job


def test_configured_1200w_skips_1400_build(tmp_path: Path) -> None:
    """When gif_target_width=1200, create_gif is called once at 1200px and writes *_1200w.gif."""
    job = _make_base_job(tmp_path, gif_target_width=1200)
    calls = []

    def fake_create_gif(seg_frames, dest_path, target_width=1400, **kwargs):
        calls.append((dest_path.name, target_width))
        dest_path.write_bytes(b"0" * (6 * 1024 * 1024))
        return dest_path, []

    val_calls = []

    def fake_validate_gif(gif_path, seg_frames, pass_mean_threshold=4.0, **kwargs):
        val_calls.append((gif_path.name, pass_mean_threshold))
        return []

    with patch("weather_pipeline.pipeline.latest_runner.GifGenerator.create_gif", side_effect=fake_create_gif), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.validate_gif", side_effect=fake_validate_gif):
        res = _gif_segment_task(job)

    assert calls == [("dewpoint_2m_f000-f003_1200w.gif", 1200)]
    assert val_calls == [("dewpoint_2m_f000-f003_1200w.gif", 4.5)]
    assert res["selected_name"] == "dewpoint_2m_f000-f003_1200w.gif"
    assert res["seg_meta"]["width"] == 1200
    assert res["seg_meta"]["gif_1400_mb"] is None
    assert res["qc_ok"] is True


def test_per_model_gif_target_width_dict(tmp_path: Path) -> None:
    """Per-model dict applies 1200w to matching model and defaults others to 1400w."""
    cfg = {"gfs": 1200}

    def fake_create_gif(seg_frames, dest_path, target_width=1400, **kwargs):
        dest_path.write_bytes(b"0" * (5 * 1024 * 1024))
        return dest_path, []

    with patch("weather_pipeline.pipeline.latest_runner.GifGenerator.create_gif", side_effect=fake_create_gif), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.validate_gif", return_value=[]):
        res_gfs = _gif_segment_task(_make_base_job(tmp_path / "gfs", model="gfs", gif_target_width=cfg))
        res_hrrr = _gif_segment_task(_make_base_job(tmp_path / "hrrr", model="hrrr", gif_target_width=cfg))

    assert res_gfs["seg_meta"]["width"] == 1200
    assert res_gfs["selected_name"].endswith("_1200w.gif")
    assert res_hrrr["seg_meta"]["width"] == 1400
    assert res_hrrr["selected_name"] == "dewpoint_2m_f000-f003.gif"


def test_default_1400w_falls_back_when_over_limit(tmp_path: Path) -> None:
    """Without gif_target_width, oversized 1400px GIFs still fall back to 1200w."""
    job = _make_base_job(tmp_path)
    calls = []

    def fake_create_gif(seg_frames, dest_path, target_width=1400, **kwargs):
        calls.append((dest_path.name, target_width))
        size = (9 * 1024 * 1024) if target_width == 1400 else (6 * 1024 * 1024)
        dest_path.write_bytes(b"0" * size)
        return dest_path, []

    with patch("weather_pipeline.pipeline.latest_runner.GifGenerator.create_gif", side_effect=fake_create_gif), \
         patch("weather_pipeline.pipeline.latest_runner.GifGenerator.validate_gif", return_value=[]):
        res = _gif_segment_task(job)

    assert calls == [
        ("dewpoint_2m_f000-f003.gif", 1400),
        ("dewpoint_2m_f000-f003_1200w.gif", 1200),
    ]
    assert res["seg_meta"]["width"] == 1200
    assert res["seg_meta"]["gif_1400_mb"] == 9.0
    assert res["seg_meta"]["gif_mb"] == 6.0


def test_layers_yaml_gif_target_width_config() -> None:
    """Verify expected oversized layers in config/layers.yaml have gif_target_width configured."""
    pl = load_pipeline_layers(Path(__file__).resolve().parents[2] / "config")
    assert pl["dewpoint_2m"]["gif_target_width"] == {"gfs": 1200}
    assert pl["pwat"]["gif_target_width"] == 1200
    assert pl["rh_500mb"]["gif_target_width"] == 1200
    assert pl["rh_700mb"]["gif_target_width"] == 1200
