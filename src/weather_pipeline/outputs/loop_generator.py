"""Video loop generator for MP4 and WebM outputs (Contract §2.5.3)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Any, Optional
import imageio_ffmpeg

from ..core.logging import get_logger

logger = get_logger(__name__)


class LoopGenerator:
    """Compiles forecast frames into modern video loops (MP4 and WebM)."""

    @staticmethod
    def get_ffmpeg_path() -> str:
        return imageio_ffmpeg.get_ffmpeg_exe()

    @classmethod
    def create_loops(
        cls,
        frame_paths: List[Path],
        output_dir: Path,
        layer_name: str = "temperature_2m",
        frame_duration_s: float = 0.6,
        last_frame_pause_s: float = 1.5,
        target_width: int = 1400,
        crf_mp4: int = 20,
        crf_webm: int = 25,
        formats: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Generate video loops (default: MP4 only; WebM optional via `formats`)."""
        if not frame_paths:
            raise ValueError("No frames provided for loop generation")

        enabled_formats = [f.lower() for f in (formats if formats is not None else ["mp4"])]
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        ffmpeg_bin = cls.get_ffmpeg_path()

        mp4_path = output_dir / f"{layer_name}.mp4"
        webm_path = output_dir / f"{layer_name}.webm"

        with tempfile.TemporaryDirectory() as tmp_dir:
            concat_txt = Path(tmp_dir) / "concat.txt"
            with open(concat_txt, "w") as f:
                for p in frame_paths[:-1]:
                    f.write(f"file '{p.resolve()}'\n")
                    f.write(f"duration {frame_duration_s}\n")
                # Last frame held for extended duration
                f.write(f"file '{frame_paths[-1].resolve()}'\n")
                f.write(f"duration {last_frame_pause_s}\n")
                # Concat demuxer requirement: repeat last frame
                f.write(f"file '{frame_paths[-1].resolve()}'\n")

            result: Dict[str, Any] = {
                "frame_count": len(frame_paths),
                "target_width": target_width,
                "duration_s": round((len(frame_paths) - 1) * frame_duration_s + last_frame_pause_s, 2),
            }

            # 1. Generate MP4 (H.264, yuv420p, crf 20, faststart)
            if "mp4" in enabled_formats:
                cmd_mp4 = [
                    ffmpeg_bin, "-y",
                    "-f", "concat", "-safe", "0",
                    "-i", str(concat_txt),
                    "-vf", f"scale={target_width}:-2",
                    "-c:v", "libx264",
                    "-threads", "2",
                    "-pix_fmt", "yuv420p",
                    "-crf", str(crf_mp4),
                    "-movflags", "+faststart",
                    str(mp4_path),
                ]
                logger.info("Encoding MP4 (%d frames) via %s -> %s", len(frame_paths), ffmpeg_bin, mp4_path.name)
                res_mp4 = subprocess.run(cmd_mp4, capture_output=True, text=True, timeout=300)
                if res_mp4.returncode != 0:
                    raise RuntimeError(f"FFmpeg MP4 generation failed: {res_mp4.stderr}")
                mp4_kb = mp4_path.stat().st_size / 1024.0
                result["mp4"] = {
                    "filename": mp4_path.name,
                    "path": str(mp4_path),
                    "size_kb": round(mp4_kb, 1),
                    "size_mb": round(mp4_kb / 1024.0, 2),
                    "codec": "h264",
                    "pixel_format": "yuv420p",
                }

            # 2. Generate WebM (VP9, yuv420p, crf 25) if enabled
            if "webm" in enabled_formats:
                cmd_webm = [
                    ffmpeg_bin, "-y",
                    "-f", "concat", "-safe", "0",
                    "-i", str(concat_txt),
                    "-vf", f"scale={target_width}:-2",
                    "-c:v", "libvpx-vp9",
                    "-pix_fmt", "yuv420p",
                    "-crf", str(crf_webm),
                    "-b:v", "0",
                    str(webm_path),
                ]
                res_webm = subprocess.run(cmd_webm, capture_output=True, text=True)
                if res_webm.returncode != 0:
                    raise RuntimeError(f"FFmpeg WebM generation failed: {res_webm.stderr}")
                webm_kb = webm_path.stat().st_size / 1024.0
                result["webm"] = {
                    "filename": webm_path.name,
                    "path": str(webm_path),
                    "size_kb": round(webm_kb, 1),
                    "size_mb": round(webm_kb / 1024.0, 2),
                    "codec": "vp9",
                    "pixel_format": "yuv420p",
                }

        logger.info("Loop files generated (%s): %s", ", ".join(enabled_formats), output_dir)
        return result
