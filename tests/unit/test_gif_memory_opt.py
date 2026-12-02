"""Unit tests for Step 2 GIF memory optimizations (streaming quantization, input release, float32 QC)."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from weather_pipeline.outputs.gif_generator import GifGenerator


def _make_test_pngs(tmp_path: Path, count: int = 4, size: tuple[int, int] = (160, 120)) -> list[Path]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = []
    for idx in range(count):
        arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        arr[:, :, 0] = (40 + idx * 40) % 255
        arr[:, :, 1] = 120
        arr[:, :, 2] = 200
        # White colorbar/margin strip at bottom
        arr[-10:, :, :] = 255
        p = tmp_path / f"f{idx:03d}.png"
        Image.fromarray(arr, mode="RGB").save(p)
        paths.append(p)
    return paths


def test_streaming_gif_matches_in_memory_gif_and_validate(tmp_path: Path) -> None:
    """Streaming quantization (return_resized=False) must match return_resized=True bit-for-bit."""
    pngs = _make_test_pngs(tmp_path / "frames", count=4, size=(160, 120))
    ct_cfg = {
        "temperature": {
            "stops": [[0, "#2878c8"], [50, "#7878c8"], [100, "#c878c8"]],
        }
    }

    gif_stream = tmp_path / "stream.gif"
    gif_mem = tmp_path / "mem.gif"

    out_s = GifGenerator.create_gif(
        pngs, gif_stream, colortables_cfg=ct_cfg, colortable_key="temperature", target_width=120, return_resized=False
    )
    out_m, resized = GifGenerator.create_gif(
        pngs, gif_mem, colortables_cfg=ct_cfg, colortable_key="temperature", target_width=120, return_resized=True
    )
    assert out_s == gif_stream and out_m == gif_mem
    assert len(resized) == 4

    with Image.open(gif_stream) as gs, Image.open(gif_mem) as gm:
        for i in range(4):
            gs.seek(i)
            gm.seek(i)
            assert np.array_equal(np.asarray(gs.convert("RGB")), np.asarray(gm.convert("RGB")))

    qc = GifGenerator.validate_gif(gif_stream, pngs, pass_mean_threshold=10.0, pass_cb_threshold=10.0)
    assert len(qc) == 4
    assert all(r["passed"] for r in qc)


def test_encode_and_save_gif_releases_inputs_when_requested(tmp_path: Path) -> None:
    """_encode_and_save_gif(release_inputs=True) clears loaded_images list."""
    pngs = _make_test_pngs(tmp_path / "frames", count=2, size=(100, 80))
    loaded = [GifGenerator._load_and_resize_frame(p, 100) for p in pngs]
    dest = tmp_path / "out.gif"
    GifGenerator._encode_and_save_gif(loaded_images=loaded, dest_path=dest, release_inputs=True)
    assert dest.exists()
    assert loaded == []
