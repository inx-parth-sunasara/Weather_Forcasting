"""Tests for self-contained demo.html and demo_config.json viewer generation."""

from __future__ import annotations

import json
from pathlib import Path

from weather_pipeline.outputs.demo_viewer import write_demo_viewer


def test_write_demo_viewer_creates_self_contained_html_and_config(tmp_path: Path) -> None:
    proj = Path(__file__).resolve().parents[2]
    out_root = tmp_path / "output"
    cdir = out_root / "gfs" / "temperature_2m" / "CONUS_mercator" / "single" / "20261202_00z"
    cdir.mkdir(parents=True)
    (cdir / "f000.png").write_bytes(b"png")
    (cdir / "f003.png").write_bytes(b"png")
    (cdir / "manifest.json").write_text(
        json.dumps({"summary": {"status": "complete", "palette_confirmation": "verified"}}),
        encoding="utf-8",
    )

    gdir = out_root / "gfs" / "temperature_2m" / "CONUS_mercator" / "gif" / "20261202_00z"
    gdir.mkdir(parents=True)
    (gdir / "temperature_2m_f000-f003.gif").write_bytes(b"gif")

    html_path, cfg_path = write_demo_viewer(out_root, proj)
    assert html_path.exists()
    assert cfg_path.exists()

    html = html_path.read_text(encoding="utf-8")
    assert "http://" not in html and "https://" not in html
    assert "./demo_config.json" in html
    assert "runs_index.json" in html

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    gfs_layers = {l["id"]: l for l in cfg["models"]["gfs"]["layers"]}
    cyc = gfs_layers["temperature_2m"]["regions"]["CONUS_mercator"]["cycles"]["20261202_00z"]
    assert cyc["hours"] == [0, 3]
    assert cyc["gifs"] == ["temperature_2m_f000-f003.gif"]
    assert cyc["status"] == "complete"
