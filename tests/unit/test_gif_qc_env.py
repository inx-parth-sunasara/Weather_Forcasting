"""GIF QC env toggles: defaults unchanged; GIF output bytes never depend on them."""

from __future__ import annotations

from pathlib import Path

from weather_pipeline.outputs.gif_generator import GifGenerator

from tests.unit.test_gif_memory_opt import _make_test_pngs

CT = {"temperature": {"stops": [[0, "#2878c8"], [50, "#7878c8"], [100, "#c878c8"]]}}


def _gif(tmp_path: Path, n: int) -> tuple[Path, list[Path]]:
    pngs = _make_test_pngs(tmp_path / "frames", count=n, size=(160, 120))
    gp = tmp_path / "out.gif"
    GifGenerator.create_gif(pngs, gp, colortables_cfg=CT, colortable_key="temperature", target_width=120, return_resized=False)
    return gp, pngs


def test_default_checks_every_frame_and_prints_table(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GIF_QC_REPORT", raising=False)
    monkeypatch.delenv("GIF_QC_FRAME_STRIDE", raising=False)
    gp, pngs = _gif(tmp_path, 7)
    res = GifGenerator.validate_gif(gp, pngs, pass_mean_threshold=10.0, pass_cb_threshold=10.0)
    assert len(res) == 7
    assert "AUTOMATED GIF QC REPORT" in capsys.readouterr().out


def test_report_off_hides_table_but_still_checks(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GIF_QC_REPORT", "0")
    monkeypatch.delenv("GIF_QC_FRAME_STRIDE", raising=False)
    gp, pngs = _gif(tmp_path, 4)
    res = GifGenerator.validate_gif(gp, pngs, pass_mean_threshold=10.0, pass_cb_threshold=10.0)
    assert len(res) == 4
    assert "AUTOMATED GIF QC REPORT" not in capsys.readouterr().out
    # Gate still active: an impossible threshold must still fail.
    try:
        GifGenerator.validate_gif(gp, pngs, pass_mean_threshold=-1.0, pass_cb_threshold=10.0)
        raise AssertionError("QC gate did not fire with report off")
    except ValueError:
        pass


def test_stride_keeps_first_and_last(tmp_path, monkeypatch):
    monkeypatch.setenv("GIF_QC_FRAME_STRIDE", "3")
    monkeypatch.setenv("GIF_QC_REPORT", "0")
    gp, pngs = _gif(tmp_path, 8)
    res = GifGenerator.validate_gif(gp, pngs, pass_mean_threshold=10.0, pass_cb_threshold=10.0)
    assert [r["frame"] for r in res] == ["f000", "f003", "f006", "f007"]


def test_bad_stride_falls_back_to_every_frame(tmp_path, monkeypatch):
    monkeypatch.setenv("GIF_QC_FRAME_STRIDE", "abc")
    monkeypatch.setenv("GIF_QC_REPORT", "0")
    gp, pngs = _gif(tmp_path, 3)
    assert len(GifGenerator.validate_gif(gp, pngs, pass_mean_threshold=10.0, pass_cb_threshold=10.0)) == 3


def test_gif_bytes_independent_of_qc_env(tmp_path, monkeypatch):
    monkeypatch.delenv("GIF_QC_REPORT", raising=False)
    monkeypatch.delenv("GIF_QC_FRAME_STRIDE", raising=False)
    a, _ = _gif(tmp_path / "a", 5)
    monkeypatch.setenv("GIF_QC_REPORT", "0")
    monkeypatch.setenv("GIF_QC_FRAME_STRIDE", "4")
    b, _ = _gif(tmp_path / "b", 5)
    assert a.read_bytes() == b.read_bytes()
