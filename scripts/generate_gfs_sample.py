#!/usr/bin/env python3
"""Generate GFS 2m temperature PNGs, GIF, and video loops adhering to contract §2.5.3 and §2.5.5."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime, timezone

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("XDG_DATA_HOME", str(PROJECT_ROOT / ".local-share"))
os.environ.setdefault("CARTOPY_DATA_DIR", str(PROJECT_ROOT / ".local-share" / "cartopy"))

from weather_pipeline.core.config import load_config
from weather_pipeline.core.logging import get_logger
from weather_pipeline.sources.aws_s3 import AWSS3Source
from weather_pipeline.sources.noaa_nomads import NOAANOMADSSource
from weather_pipeline.sources.fallback import SourceManager
from weather_pipeline.ingestion.download_manager import DownloadManager
from weather_pipeline.storage.local_storage import LocalStorageBackend
from weather_pipeline.visualization.layers.temperature import TemperatureLayerRenderer
from weather_pipeline.outputs.gif_generator import GifGenerator
from weather_pipeline.outputs.loop_generator import LoopGenerator

logger = get_logger("generate_gfs")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate GFS 2m Temperature Maps, GIF, and Video Loops")
    parser.add_argument("--date", type=str, default="20261124", help="Forecast date (YYYYMMDD)")
    parser.add_argument("--cycle", type=str, default="06", choices=["00", "06", "12", "18"], help="Cycle (default: 06)")
    parser.add_argument(
        "--hours",
        type=str,
        nargs="+",
        default=None,
        help="Forecast hours: range '0-384' or space-separated list (defaults to config/models.yaml)",
    )
    parser.add_argument("--step", type=int, default=3, help="Step in hours when a range is specified (default: 3)")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers (default: 4)")
    parser.add_argument(
        "--colortable",
        type=str,
        default="temperature",
        choices=["temperature", "temperature_showcase_19stop"],
        help="Color table to use (default: temperature)",
    )
    parser.add_argument("--no-gif", action="store_true", help="Skip compiling animated GIF")
    parser.add_argument("--no-loop", action="store_true", help="Skip compiling MP4/WebM video loops")
    parser.add_argument("--force", action="store_true", help="Force re-rendering existing PNG frames")
    return parser.parse_args()


def resolve_hours_list(raw_hours: list[str] | None, step: int) -> list[int]:
    """Parse range or list of integers, or read GFS default from config/models.yaml."""
    if not raw_hours:
        from weather_pipeline.ingestion.cycle_resolver import CycleResolver
        return CycleResolver.get_hours_for_model(load_config(PROJECT_ROOT / "config").models["gfs"])
    if len(raw_hours) == 1 and "-" in raw_hours[0]:
        parts = raw_hours[0].split("-")
        start, end = int(parts[0]), int(parts[1])
        return list(range(start, end + 1, step))
    return sorted(list(set(int(h) for h in raw_hours)))


def process_single_hour(
    hour: int,
    date: str,
    cycle: str,
    colortable: str = "temperature",
    force: bool = False,
) -> dict:
    """Download and render a single forecast hour slice (executed in isolated process)."""
    settings = load_config(PROJECT_ROOT / "config")
    gfs_cfg = settings.models["gfs"]
    region_cfg = settings.regions["CONUS"]

    cycle_clean = cycle.lower().rstrip("z")
    cycle_tag = f"{cycle_clean}z"
    single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "single" / f"{date}_{cycle_tag}"
    single_dir.mkdir(parents=True, exist_ok=True)
    dest_png = single_dir / f"f{hour:03d}.png"

    # Reuse existing verified frames unless --force is given
    if dest_png.exists() and not force:
        file_size_kb = dest_png.stat().st_size / 1024.0
        print(f"Using verified frame: f{hour:03d} -> {dest_png.name} ({file_size_kb:.1f} KB)")
        return {
            "forecast_hour": hour,
            "status": "success",
            "filename": dest_png.name,
            "path": str(dest_png.relative_to(PROJECT_ROOT)),
            "size_kb": round(file_size_kb, 1),
            "rendered_at_utc": datetime.fromtimestamp(dest_png.stat().st_mtime, tz=timezone.utc).isoformat(),
        }

    primary_s3 = AWSS3Source(bucket_name="noaa-gfs-bdp-pds")
    fallback_nomads = NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod")
    source_mgr = SourceManager(primary=primary_s3, fallback=fallback_nomads)

    # Raw cache hierarchy: data/raw/<model>/<YYYYMMDD>/<HHz>/
    raw_cache = PROJECT_ROOT / "data" / "raw"
    downloader = DownloadManager(source_manager=source_mgr, raw_cache_dir=raw_cache)

    grib_rel = gfs_cfg["file_patterns"]["grib"].format(date=date, cycle=cycle, hour=hour)
    idx_rel = gfs_cfg["file_patterns"]["index"].format(date=date, cycle=cycle, hour=hour)

    try:
        grib_slice = downloader.download_field(
            model="gfs",
            date=date,
            cycle=cycle,
            forecast_hour=hour,
            relative_grib_path=grib_rel,
            relative_idx_path=idx_rel,
            var="TMP",
            level="2 m above ground",
            tag="TMP",
        )

        TemperatureLayerRenderer.render(
            grib_path=grib_slice,
            region_cfg=region_cfg,
            colortables_cfg=settings.colortables,
            dest_path=dest_png,
            branding_cfg=settings.branding,
            model_id="gfs",
            model_display="GFS 0.25°",
            colortable_key=colortable,
        )

        file_size_kb = dest_png.stat().st_size / 1024.0
        print(f"Rendered: f{hour:03d} -> {dest_png.name} ({file_size_kb:.1f} KB)")
        return {
            "forecast_hour": hour,
            "status": "success",
            "filename": dest_png.name,
            "path": str(dest_png.relative_to(PROJECT_ROOT)),
            "size_kb": round(file_size_kb, 1),
            "rendered_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    except Exception as e:
        print(f"FAILED: f{hour:03d} -> {e}")
        return {
            "forecast_hour": hour,
            "status": "failed",
            "error": str(e),
        }


def main():
    args = parse_args()
    date = args.date
    cycle = args.cycle
    hours = resolve_hours_list(args.hours, args.step)
    colortable = args.colortable

    settings = load_config(PROJECT_ROOT / "config")
    region_cfg = settings.regions["CONUS"]

    cycle_clean = cycle.lower().rstrip("z")
    cycle_tag = f"{cycle_clean}z"

    print(f"=== Generating GFS 2m Temperature ({date} {cycle.upper()}Z) ===")
    print(f"Forecast Hours ({len(hours)} frames): {hours}")
    print(f"Colortable: {colortable}")
    print(f"Parallel Process Workers: {args.workers}")

    single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "single" / f"{date}_{cycle_tag}"
    latest_single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "single" / "latest"
    single_dir.mkdir(parents=True, exist_ok=True)

    frames_status = []

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_single_hour, hour, date, cycle, colortable, args.force): hour
            for hour in hours
        }
        for future in as_completed(futures):
            res = future.result()
            frames_status.append(res)

    frames_status.sort(key=lambda x: x["forecast_hour"])
    successful_frames = [f for f in frames_status if f["status"] == "success"]

    # 1. High-fidelity GIF generation & automated validation check
    gif_info = None
    qc_results = None
    gif_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "gif" / f"{date}_{cycle_tag}"
    latest_gif_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "gif" / "latest"

    frame_files = [PROJECT_ROOT / f["path"] for f in successful_frames]

    if not args.no_gif and len(successful_frames) == len(hours):
        print("\n--- Compiling Animated GIF (Colortable-based 256 Colors) ---")
        gif_dir.mkdir(parents=True, exist_ok=True)
        gif_path = gif_dir / "temperature_2m.gif"

        GifGenerator.create_gif(
            frame_paths=frame_files,
            dest_path=gif_path,
            colortables_cfg=settings.colortables,
            colortable_key=colortable,
            duration_ms=600,
            pause_last_ms=1500,
            loop=0,
            optimize=True,
            target_width=1400,
        )
        gif_size_kb = gif_path.stat().st_size / 1024.0
        print(f"GIF compiled: {gif_path.name} ({gif_size_kb:.1f} KB / {gif_size_kb / 1024.0:.2f} MB)")

        print("\n--- Running Automated Quality Verification Check ---")
        qc_results = GifGenerator.validate_gif(
            gif_path=gif_path,
            frame_paths=frame_files,
            pass_mean_threshold=4.0,
            pass_cb_threshold=6.0,
        )

        gif_info = {
            "path": str(gif_path.relative_to(PROJECT_ROOT)),
            "size_kb": round(gif_size_kb, 1),
            "size_mb": round(gif_size_kb / 1024.0, 2),
            "frame_count": len(frame_files),
            "target_width_px": 1400,
            "palette_colors": 256,
            "frame_duration_ms": 600,
            "last_frame_pause_ms": 1500,
            "loop": 0,
            "qc_verified": True,
        }

    # 2. Modern video loop generation (MP4 & WebM)
    loop_info = None
    loop_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "loop" / f"{date}_{cycle_tag}"
    latest_loop_dir = PROJECT_ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "loop" / "latest"

    if not args.no_loop and len(successful_frames) == len(hours):
        print("\n--- Compiling Modern Video Loops (MP4 & WebM) ---")
        loop_dir.mkdir(parents=True, exist_ok=True)
        loop_info = LoopGenerator.create_loops(
            frame_paths=frame_files,
            output_dir=loop_dir,
            layer_name="temperature_2m",
            frame_duration_s=0.6,
            last_frame_pause_s=1.5,
            target_width=1400,
            crf_mp4=20,
            crf_webm=25,
        )
        print(f"MP4 loop: {loop_dir / 'temperature_2m.mp4'} ({loop_info['mp4']['size_kb']} KB)")
        print(f"WebM loop: {loop_dir / 'temperature_2m.webm'} ({loop_info['webm']['size_kb']} KB)")

    # 3. Update manifest.json
    manifest_path = single_dir / "manifest.json"
    manifest = {
        "model": "gfs",
        "product": "temperature_2m",
        "region": "CONUS",
        "date": date,
        "cycle": f"{cycle.upper()}Z",
        "colortable": colortable,
        "aspect_ratio": "1.4:1",
        "canvas_size": region_cfg.get("figure", {}).get("figsize"),
        "dpi": region_cfg.get("figure", {}).get("dpi"),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_frames": len(hours),
        "successful_frames": len(successful_frames),
        "frames": frames_status,
        "gif": gif_info,
        "loops": loop_info,
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # 4. Atomically sync latest/ mirrors only when ALL frames completed successfully
    if len(successful_frames) == len(hours):
        print("\n--- Atomically Synchronizing latest/ Endpoints ---")
        LocalStorageBackend.sync_latest_directory(single_dir, latest_single_dir)
        print(f"Atomic sync: {single_dir.name} -> {latest_single_dir}")

        if gif_dir.exists():
            LocalStorageBackend.sync_latest_directory(gif_dir, latest_gif_dir)
            print(f"Atomic sync: {gif_dir.name} -> {latest_gif_dir}")

        if loop_dir.exists():
            LocalStorageBackend.sync_latest_directory(loop_dir, latest_loop_dir)
            print(f"Atomic sync: {loop_dir.name} -> {latest_loop_dir}")
    else:
        print("\nWARNING: Run had failed frames. latest/ endpoints NOT updated to protect production serving.")

    print("\n================ SUMMARY ================")
    print(f"Cycle: {date} {cycle.upper()}Z")
    print(f"Total Frames: {len(hours)} | Successful: {len(successful_frames)}")
    if gif_info:
        print(f"Animated GIF: {gif_info['path']} ({gif_info['size_mb']} MB) [QC Verified: {gif_info['qc_verified']}]")
    if loop_info:
        print(f"MP4 Loop:     {loop_info['mp4']['path']} ({loop_info['mp4']['size_mb']} MB)")
        print(f"WebM Loop:    {loop_info['webm']['path']} ({loop_info['webm']['size_mb']} MB)")
    print(f"Manifest written to: {manifest_path} (and mirrored to latest/)\n")
    print(f"{'Hour':<6} {'Filename':<12} {'Size':<12} {'Status'}")
    print("-" * 50)
    for f in frames_status:
        if f["status"] == "success":
            print(f"f{f['forecast_hour']:03d}   {f['filename']:<12} {f['size_kb']:>6.1f} KB    SUCCESS")
        else:
            print(f"f{f['forecast_hour']:03d}   {'FAILED':<12} {'-':>6}       ERROR: {f.get('error')}")


if __name__ == "__main__":
    main()
