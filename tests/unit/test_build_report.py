"""Tests for scripts/build_report.py QA report structure and Part 2 layer activation."""

from __future__ import annotations

from pathlib import Path
from weather_pipeline.core.config import load_config
from weather_pipeline.pipeline.latest_runner import get_model_layer_plan, load_pipeline_layers


def test_full_profile_activates_all_renderable_gfs_and_hrrr_layers() -> None:
    proj = Path(__file__).resolve().parents[2]
    settings = load_config(proj / "config")
    pl = load_pipeline_layers(proj / "config")

    gfs_act, _ = get_model_layer_plan(settings, pl, "gfs", profile="full")
    hrrr_act, _ = get_model_layer_plan(settings, pl, "hrrr", profile="full")
    assert len(gfs_act) >= 45
    assert len(hrrr_act) >= 22
    assert "cape_sfc" in gfs_act and "cape_sfc" in hrrr_act
    assert "gusts_10m" in hrrr_act and "ir_sat" in hrrr_act


def test_build_report_local_generates_review_demo_html(tmp_path: Path) -> None:
    from scripts.build_report import render_report_html
    proj = Path(__file__).resolve().parents[2]
    settings = load_config(proj / "config")
    html_text = render_report_html(
        settings.regions,
        [
            {"model": "gfs", "status": "ok", "cycle": "20261203_00z", "frames_done": 1, "frames_expected": 1, "rendered": 1, "skipped": 0, "failed": 0, "blocked_count": 0, "gifs": 0, "mp4s": 0, "layers": [], "blocked": []},
            {"model": "hrrr", "status": "ok", "cycle": "20261203_00z", "frames_done": 1, "frames_expected": 1, "rendered": 1, "skipped": 0, "failed": 0, "blocked_count": 0, "gifs": 0, "mp4s": 0, "layers": [], "blocked": []},
            {"model": "hafsa", "status": "no_active_storm", "cycle": "none", "layers": [], "blocked": []},
            {"model": "hafsb", "status": "no_active_storm", "cycle": "none", "layers": [], "blocked": []},
        ],
        "2026-12-03T06:00:00Z",
    )
    assert "Projection Facts" in html_text
    assert "GFS" in html_text and "HRRR" in html_text and "HAFS-A" not in html_text or "HAFSA" in html_text
    assert "No active storm" in html_text
