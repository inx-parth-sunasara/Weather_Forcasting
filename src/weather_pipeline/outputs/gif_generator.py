"""GIF and animation compiler with colortable-based fixed palette and automated quality verification."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import List, Union, Optional, Dict, Any, Tuple
import numpy as np
from PIL import Image

from ..core.logging import get_logger

logger = get_logger(__name__)


def gif_qc_report_enabled() -> bool:
    """GIF_QC_REPORT=0 hides the per-frame QC table on stdout. Default on (unchanged). QC still runs and gates."""
    return os.environ.get("GIF_QC_REPORT", "1").strip().lower() not in ("0", "false", "no", "off")


def gif_qc_frame_stride() -> int:
    """GIF_QC_FRAME_STRIDE=N checks every Nth frame plus first and last. Default 1 = every frame (unchanged)."""
    try:
        return max(1, int(os.environ.get("GIF_QC_FRAME_STRIDE", "1")))
    except ValueError:
        return 1


class GifGenerator:
    """Compiles sequential forecast frames into high-fidelity animated GIFs with automated QC."""

    @staticmethod
    def build_colortable_palette(
        colortables_cfg: Dict[str, Any],
        sample_images: List[Image.Image],
        colortable_key: str = "temperature",
        ui_colors_count: int = 75,
    ) -> Image.Image:
        """Construct fixed 256-color palette: all stops from active colortable + UI colors."""
        temp_cfg = colortables_cfg.get(colortable_key, {})
        stops = temp_cfg.get("stops", [])

        # 1. Exact colortable stops or discrete colors
        table_rgbs = []
        for _, hex_c in stops:
            h = hex_c.lstrip("#")
            table_rgbs.append(tuple(int(h[i:i+2], 16) for i in (0, 2, 4)))
        for hex_c in temp_cfg.get("colors", []):
            h = hex_c.lstrip("#")
            table_rgbs.append(tuple(int(h[i:i+2], 16) for i in (0, 2, 4)))
        over_val = temp_cfg.get("over")
        if isinstance(over_val, str) and over_val.startswith("#"):
            h = over_val.lstrip("#")
            table_rgbs.append(tuple(int(h[i:i+2], 16) for i in (0, 2, 4)))
        table_unique = list(dict.fromkeys(table_rgbs))

        # 2. Extract non-contour UI/border/text pixels using all remaining slots up to 256
        # Reserve pure white (255,255,255) and pure black (0,0,0) explicitly so margins & text have 0 quantization error
        reserved = [(255, 255, 255), (0, 0, 0)]
        reserved_buckets = {(r >> 3, g >> 3, b >> 3) for r, g, b in reserved}
        effective_ui_count = max(10, 256 - len(table_unique) - len(reserved))
        table_f = np.array(table_unique, dtype=np.float32) if table_unique else np.array([[255, 255, 255]], dtype=np.float32)
        dist_thresh = 8.0 if len(table_unique) >= 120 else 2.0
        dist_thresh_sq = float(dist_thresh * dist_thresh)
        all_parts = []
        cb_parts = []
        for im in sample_images:
            arr = np.asarray(im)
            ih = arr.shape[0]
            cb_sub = arr[int(ih * 0.93):int(ih * 0.985), :, :].reshape(-1, 3)
            cb_not_ext = ~((cb_sub.min(axis=1) >= 248) | (cb_sub.max(axis=1) <= 8))
            if np.any(cb_not_ext):
                cb_parts.append(cb_sub[cb_not_ext])
            sub = arr[::2, ::2, :].reshape(-1, 3)
            # Exclude near-white and near-black so mediancut doesn't create a 5-bit bucket collision with reserved
            not_extremes = ~((sub.min(axis=1) >= 248) | (sub.max(axis=1) <= 8))
            sub_mid = sub[not_extremes]
            if len(sub_mid) == 0:
                continue
            for start in range(0, len(sub_mid), 20_000):
                chunk = sub_mid[start:start + 20_000]
                chunk_f = chunk.astype(np.float32)
                delta = chunk_f[:, None, :] - table_f[None, :, :]
                min_dists_sq = np.min(np.sum(delta * delta, axis=-1), axis=-1)
                filtered = chunk[min_dists_sq > dist_thresh_sq]
                if len(filtered) > 0:
                    all_parts.append(filtered)

        cb_slots = min(48, effective_ui_count // 3) if cb_parts else 0
        main_slots = max(1, effective_ui_count - cb_slots)
        ui_rgbs = []
        if cb_slots > 0:
            cb_pixels = np.concatenate(cb_parts, axis=0)
            cb_im = Image.fromarray(cb_pixels.reshape(1, -1, 3))
            cb_quant = cb_im.quantize(colors=cb_slots, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
            cb_pal = cb_quant.getpalette()[:cb_slots * 3]
            ui_rgbs.extend(
                (cb_pal[i], cb_pal[i+1], cb_pal[i+2])
                for i in range(0, len(cb_pal), 3)
                if (cb_pal[i] >> 3, cb_pal[i+1] >> 3, cb_pal[i+2] >> 3) not in reserved_buckets
            )

        all_diff_pixels = np.concatenate(all_parts, axis=0) if all_parts else np.zeros((10, 3), dtype=np.uint8)
        ui_im = Image.fromarray(all_diff_pixels.reshape(1, -1, 3))
        ui_quant = ui_im.quantize(colors=main_slots, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        ui_pal = ui_quant.getpalette()[:main_slots * 3]
        ui_rgbs.extend(
            (ui_pal[i], ui_pal[i+1], ui_pal[i+2])
            for i in range(0, len(ui_pal), 3)
            if (ui_pal[i] >> 3, ui_pal[i+1] >> 3, ui_pal[i+2] >> 3) not in reserved_buckets
        )

        full_pal = table_unique + reserved + ui_rgbs
        while len(full_pal) < 256:
            full_pal.append((0, 0, 0))
        full_pal = full_pal[:256]

        flat_pal = [c for rgb in full_pal for c in rgb]
        pal_img = Image.new("P", (1, 1))
        pal_img.putpalette(flat_pal)
        return pal_img

    @staticmethod
    def _load_and_resize_frame(frame_path: Path, target_width: Optional[int]) -> Image.Image:
        """Load one frame as RGB and downscale with BOX resampling if wider than target_width."""
        with Image.open(frame_path) as raw:
            im = raw.convert("RGB")
        if target_width and im.width > target_width:
            target_height = int(round(target_width * im.height / im.width))
            resized = im.resize((target_width, target_height), Image.Resampling.BOX)
            im.close()
            return resized
        return im

    @classmethod
    def create_gif(
        cls,
        frame_paths: List[Path],
        dest_path: Path,
        colortables_cfg: Optional[Dict[str, Any]] = None,
        colortable_key: str = "temperature",
        duration_ms: Union[int, List[int]] = 600,
        pause_last_ms: int = 1500,
        loop: int = 0,
        optimize: bool = True,
        target_width: Optional[int] = 1400,
        latest_path: Optional[Path] = None,
        return_resized: bool = False,
    ) -> Union[Path, Tuple[Path, List[Image.Image]]]:
        """Compile sequence of PNG frames into color-accurate looping GIF."""
        if not frame_paths:
            raise ValueError("No frames provided for GIF generation")

        dest_path.parent.mkdir(parents=True, exist_ok=True)

        # Streaming path: when return_resized is False and colortables_cfg is provided,
        # build palette from sampled frames first, then quantize one frame at a time
        # so only 1 RGB image is held in memory at once.
        if not return_resized and colortables_cfg:
            step = max(1, len(frame_paths) // 8)
            sample_indices = list(range(0, len(frame_paths), step))
            sample_subset = [cls._load_and_resize_frame(frame_paths[i], target_width) for i in sample_indices]
            palette_im = cls.build_colortable_palette(colortables_cfg, sample_subset, colortable_key=colortable_key)
            for sim in sample_subset:
                sim.close()
            del sample_subset

            quantized_images = []
            for p in frame_paths:
                im = cls._load_and_resize_frame(p, target_width)
                quantized_images.append(im.quantize(palette=palette_im, dither=Image.Dither.NONE))
                im.close()

            out_path = cls._save_quantized_gif(
                quantized_images=quantized_images,
                dest_path=dest_path,
                duration_ms=duration_ms,
                pause_last_ms=pause_last_ms,
                loop=loop,
                optimize=optimize,
                latest_path=latest_path,
            )
            return out_path

        # 1. Load and downscale frames (BOX resampling preserves block color integrity)
        loaded_images = [cls._load_and_resize_frame(p, target_width) for p in frame_paths]

        out_path = cls._encode_and_save_gif(
            loaded_images=loaded_images,
            dest_path=dest_path,
            colortables_cfg=colortables_cfg,
            colortable_key=colortable_key,
            duration_ms=duration_ms,
            pause_last_ms=pause_last_ms,
            loop=loop,
            optimize=optimize,
            latest_path=latest_path,
            release_inputs=not return_resized,
        )
        return (out_path, loaded_images) if return_resized else out_path

    @classmethod
    def _save_quantized_gif(
        cls,
        quantized_images: List[Image.Image],
        dest_path: Path,
        duration_ms: Union[int, List[int]] = 600,
        pause_last_ms: int = 1500,
        loop: int = 0,
        optimize: bool = True,
        latest_path: Optional[Path] = None,
    ) -> Path:
        """Save pre-quantized P-mode frames as an animated GIF."""
        if isinstance(duration_ms, int):
            durations = [duration_ms] * len(quantized_images)
            if len(durations) > 0 and pause_last_ms > 0:
                durations[-1] = pause_last_ms
        else:
            durations = list(duration_ms)

        quantized_images[0].save(
            dest_path,
            save_all=True,
            append_images=quantized_images[1:],
            duration=durations,
            loop=loop,
            optimize=optimize,
            disposal=2,
        )

        if latest_path:
            latest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest_path, latest_path)

        return dest_path

    @classmethod
    def _encode_and_save_gif(
        cls,
        loaded_images: List[Image.Image],
        dest_path: Path,
        colortables_cfg: Optional[Dict[str, Any]] = None,
        colortable_key: str = "temperature",
        duration_ms: Union[int, List[int]] = 600,
        pause_last_ms: int = 1500,
        loop: int = 0,
        optimize: bool = True,
        latest_path: Optional[Path] = None,
        release_inputs: bool = False,
    ) -> Path:
        """Build colortable palette, quantize frames, and save animated GIF."""
        # 2. Build fixed palette from colortable + non-contour UI sample
        if colortables_cfg:
            sample_subset = [loaded_images[i] for i in range(0, len(loaded_images), max(1, len(loaded_images) // 8))]
            palette_im = cls.build_colortable_palette(colortables_cfg, sample_subset, colortable_key=colortable_key)
        else:
            sample_pixels = np.concatenate([np.asarray(im)[::8, ::8, :] for im in loaded_images[::2]], axis=0)
            sample_im = Image.fromarray(sample_pixels)
            palette_im = sample_im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

        quantized_images = [
            im.quantize(palette=palette_im, dither=Image.Dither.NONE)
            for im in loaded_images
        ]
        if release_inputs:
            for im in loaded_images:
                im.close()
            loaded_images.clear()

        return cls._save_quantized_gif(
            quantized_images=quantized_images,
            dest_path=dest_path,
            duration_ms=duration_ms,
            pause_last_ms=pause_last_ms,
            loop=loop,
            optimize=optimize,
            latest_path=latest_path,
        )

    @staticmethod
    def validate_gif(
        gif_path: Path,
        frame_paths: List[Path],
        pass_mean_threshold: float = 4.0,
        pass_cb_threshold: float = 6.0,
        spot_points: Optional[Dict[str, Tuple[int, int]]] = None,
        pre_resized_images: Optional[List[Image.Image]] = None,
    ) -> List[Dict[str, Any]]:
        """Validate rendered GIF against source PNGs. Fails if mean RGB dist >= 4 or colorbar >= 6."""
        with Image.open(gif_path) as gif:
            pts = spot_points or {
                "Purple (400, 200)": (200, 400),
                "Teal (850, 580)": (580, 850),
                "Red (950, 850)": (850, 950),
            }

            results = []
            failed_frames = []
            stride = gif_qc_frame_stride()
            last_idx = len(frame_paths) - 1

            for idx, png_path in enumerate(frame_paths):
                if stride > 1 and idx % stride != 0 and idx != last_idx:
                    continue
                gif.seek(idx)
                gif_frame = gif.convert("RGB")
                target_w = gif_frame.width
                target_h = gif_frame.height

                if pre_resized_images is not None and pre_resized_images[idx].size == (target_w, target_h):
                    png_res = pre_resized_images[idx]
                    close_png_res = False
                else:
                    with Image.open(png_path) as raw:
                        png = raw.convert("RGB")
                    png_res = png.resize((target_w, target_h), Image.Resampling.BOX) if png.size != (target_w, target_h) else png
                    if png_res is not png:
                        png.close()
                    close_png_res = True

                g_arr = np.asarray(gif_frame, dtype=np.float32)
                p_arr = np.asarray(png_res, dtype=np.float32)
                delta = g_arr - p_arr
                diff = np.sqrt(np.sum(delta * delta, axis=-1))

                mean_dist = float(diff.mean())
                p99_dist = float(np.percentile(diff, 99))

                cb_start = int(target_h * 0.94)
                cb_end = int(target_h * 0.975)
                cb_diff = float(diff[cb_start:cb_end, :].mean())

                spots = {}
                for name, (y, x) in pts.items():
                    yy = min(y, target_h - 1)
                    xx = min(x, target_w - 1)
                    spots[name] = float(diff[yy, xx])

                gif_frame.close()
                if close_png_res:
                    png_res.close()

                passed = (mean_dist < pass_mean_threshold) and (cb_diff < pass_cb_threshold)
                if not passed:
                    failed_frames.append(png_path.stem)

                results.append({
                    "frame": png_path.stem,
                    "mean_dist": round(mean_dist, 2),
                    "p99_dist": round(p99_dist, 2),
                    "cb_diff": round(cb_diff, 2),
                    "spots": {k: round(v, 2) for k, v in spots.items()},
                    "passed": passed,
                })

        if gif_qc_report_enabled():
            print("\n================ AUTOMATED GIF QC REPORT ================")
            hdr = "{:<6} | {:<9} | {:<8} | {:<8} | {:<12} | {:<10} | {:<9} | {}".format(
                "Frame", "Mean Dist", "P99 Dist", "ColorBar", "Purple Spot", "Teal Spot", "Red Spot", "Status"
            )
            print(hdr)
            print("-" * len(hdr))
            for r in results:
                sp = r["spots"]
                status_str = "PASS" if r["passed"] else "FAIL"
                row = "{:<6} | {:9.2f} | {:8.2f} | {:8.2f} | {:12.2f} | {:10.2f} | {:9.2f} | {}".format(
                    r["frame"],
                    r["mean_dist"],
                    r["p99_dist"],
                    r["cb_diff"],
                    sp.get("Purple (400, 200)", 0.0),
                    sp.get("Teal (850, 580)", 0.0),
                    sp.get("Red (950, 850)", 0.0),
                    status_str,
                )
                print(row)
            print("-" * len(hdr))

        if failed_frames:
            raise ValueError(
                f"Automated GIF QC check failed on frames: {failed_frames}. "
                f"Mean distance threshold: {pass_mean_threshold}, ColorBar threshold: {pass_cb_threshold}"
            )

        if gif_qc_report_enabled():
            print(f"GIF QC: ALL {len(results)} FRAMES PASSED AUTOMATED ACCURACY CRITERIA!")
        return results
