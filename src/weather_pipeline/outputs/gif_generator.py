"""GIF and animation compiler with colortable-based fixed palette and automated quality verification."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Union, Optional, Dict, Any, Tuple
import numpy as np
from PIL import Image

from ..core.logging import get_logger

logger = get_logger(__name__)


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
        if temp_cfg.get("over"):
            h = temp_cfg["over"].lstrip("#")
            table_rgbs.append(tuple(int(h[i:i+2], 16) for i in (0, 2, 4)))
        table_unique = list(dict.fromkeys(table_rgbs))

        # 2. Extract non-contour UI/border/text pixels using all remaining slots up to 256
        # Reserve pure white (255,255,255) and pure black (0,0,0) explicitly so margins & text have 0 quantization error
        reserved = [(255, 255, 255), (0, 0, 0)]
        reserved_buckets = {(r >> 3, g >> 3, b >> 3) for r, g, b in reserved}
        effective_ui_count = max(10, 256 - len(table_unique) - len(reserved))
        table_arr = np.array(table_unique) if table_unique else np.array([[255, 255, 255]])
        dist_thresh = 8.0 if len(table_unique) >= 120 else 2.0
        all_parts = []
        for im in sample_images:
            arr = np.array(im)
            sub = arr[::2, ::2, :].reshape(-1, 3)
            # Exclude near-white and near-black so mediancut doesn't create a 5-bit bucket collision with reserved
            not_extremes = ~((sub.min(axis=1) >= 248) | (sub.max(axis=1) <= 8))
            sub_mid = sub[not_extremes]
            if len(sub_mid) == 0:
                continue
            for start in range(0, len(sub_mid), 50_000):
                chunk = sub_mid[start:start + 50_000]
                min_dists = np.min(np.linalg.norm(chunk[:, None, :] - table_arr[None, :, :], axis=-1), axis=-1)
                filtered = chunk[min_dists > dist_thresh]
                if len(filtered) > 0:
                    all_parts.append(filtered)

        all_diff_pixels = np.concatenate(all_parts, axis=0) if all_parts else np.zeros((10, 3), dtype=np.uint8)
        ui_im = Image.fromarray(all_diff_pixels.reshape(1, -1, 3))
        ui_quant = ui_im.quantize(colors=effective_ui_count, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        ui_pal = ui_quant.getpalette()[:effective_ui_count * 3]
        ui_rgbs = [
            (ui_pal[i], ui_pal[i+1], ui_pal[i+2])
            for i in range(0, len(ui_pal), 3)
            if (ui_pal[i] >> 3, ui_pal[i+1] >> 3, ui_pal[i+2] >> 3) not in reserved_buckets
        ]

        full_pal = table_unique + reserved + ui_rgbs
        while len(full_pal) < 256:
            full_pal.append((0, 0, 0))
        full_pal = full_pal[:256]

        flat_pal = [c for rgb in full_pal for c in rgb]
        pal_img = Image.new("P", (1, 1))
        pal_img.putpalette(flat_pal)
        return pal_img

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

        # 1. Load and downscale frames (BOX resampling preserves block color integrity)
        loaded_images = []
        for p in frame_paths:
            with Image.open(p) as raw:
                im = raw.convert("RGB")
            if target_width and im.width > target_width:
                target_height = int(round(target_width * im.height / im.width))
                im = im.resize((target_width, target_height), Image.Resampling.BOX)
            loaded_images.append(im)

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
        )
        return (out_path, loaded_images) if return_resized else out_path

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
    ) -> Path:
        """Build colortable palette, quantize frames, and save animated GIF."""
        # 2. Build fixed palette from colortable + non-contour UI sample
        if colortables_cfg:
            sample_subset = [loaded_images[i] for i in range(0, len(loaded_images), max(1, len(loaded_images) // 8))]
            palette_im = cls.build_colortable_palette(colortables_cfg, sample_subset, colortable_key=colortable_key)
        else:
            sample_pixels = np.concatenate([np.array(im)[::8, ::8, :] for im in loaded_images[::2]], axis=0)
            sample_im = Image.fromarray(sample_pixels)
            palette_im = sample_im.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)

        quantized_images = [
            im.quantize(palette=palette_im, dither=Image.Dither.NONE)
            for im in loaded_images
        ]

        # 3. Calculate per-frame duration list
        if isinstance(duration_ms, int):
            durations = [duration_ms] * len(quantized_images)
            if len(durations) > 0 and pause_last_ms > 0:
                durations[-1] = pause_last_ms
        else:
            durations = list(duration_ms)

        # 4. Save animated GIF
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

            for idx, png_path in enumerate(frame_paths):
                gif.seek(idx)
                gif_frame = gif.convert("RGB")
                target_w = gif_frame.width
                target_h = gif_frame.height

                if pre_resized_images is not None and pre_resized_images[idx].size == (target_w, target_h):
                    png_res = pre_resized_images[idx]
                else:
                    with Image.open(png_path) as raw:
                        png = raw.convert("RGB")
                    png_res = png.resize((target_w, target_h), Image.Resampling.BOX)

                g_arr = np.array(gif_frame).astype(float)
                p_arr = np.array(png_res).astype(float)
                diff = np.linalg.norm(g_arr - p_arr, axis=-1)

                mean_dist = float(diff.mean())
                p99_dist = float(np.percentile(diff, 99))

                cb_start = int(target_h * 0.94)
                cb_end = int(target_h * 0.975)
                cb_diff = float(diff[cb_start:cb_end, :].mean())

                spots = {}
                for name, (y, x) in pts.items():
                    yy = min(y, target_h - 1)
                    xx = min(x, target_w - 1)
                    spots[name] = float(np.linalg.norm(g_arr[yy, xx] - p_arr[yy, xx]))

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

        print(f"GIF QC: ALL {len(results)} FRAMES PASSED AUTOMATED ACCURACY CRITERIA!")
        return results
