#!/usr/bin/env python3
"""16-day GFS pilot (f000..f384 step 3, 129 frames) with single-pass multi-field ingestion,
segmented GIF/MP4/WebM compilation, QC checks, latest.json pointers, and timing telemetry."""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, List

import numpy as np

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
from weather_pipeline.ingestion.cycle_resolver import CycleResolver
from weather_pipeline.ingestion.download_manager import DownloadManager
from weather_pipeline.storage.local_storage import LocalStorageBackend
from weather_pipeline.visualization.layers.temperature import TemperatureLayerRenderer
from weather_pipeline.visualization.layers.dewpoint import DewpointLayerRenderer
from weather_pipeline.outputs.gif_generator import GifGenerator
from weather_pipeline.outputs.loop_generator import LoopGenerator

logger = get_logger("gfs_pilot")


def parse_args():
    parser = argparse.ArgumentParser(description="Run GFS 16-day pilot (f000..f384)")
    parser.add_argument("--layer", type=str, default="temperature_2m", choices=["temperature_2m", "dewpoint_2m"], help="Layer to build")
    parser.add_argument("--date", type=str, default=None, help="Optional YYYYMMDD (auto-resolves latest if omitted)")
    parser.add_argument("--cycle", type=str, default=None, choices=["00", "06", "12", "18"], help="Optional cycle")
    parser.add_argument("--early-start", action="store_true", help="Start cycle when f000 exists and wait for later hours")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes (default: 4)")
    parser.add_argument("--force", action="store_true", help="Force re-render existing PNG frames")
    parser.add_argument("--skip-segments", action="store_true", help="Skip GIF/MP4/WebM segment compilation")
    return parser.parse_args()


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return total / (1024.0 * 1024.0)


def process_single_hour(
    hour: int,
    date: str,
    cycle: str,
    early_start: bool = False,
    force: bool = False,
    layer: str = "temperature_2m",
) -> Dict[str, Any]:
    """Single-pass multi-field download + render with per-stage timing."""
    t0 = time.perf_counter()
    settings = load_config(PROJECT_ROOT / "config")
    gfs_cfg = settings.models["gfs"]
    region_name = settings.branding.get("default_region", "CONUS_pivotal")
    region_cfg = settings.regions[region_name]

    cycle_clean = cycle.lower().rstrip("z")
    cycle_tag = f"{cycle_clean}z"
    single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / layer / region_name / "single" / f"{date}_{cycle_tag}"
    single_dir.mkdir(parents=True, exist_ok=True)
    dest_png = single_dir / f"f{hour:03d}.png"

    if dest_png.exists() and not force:
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
        return {
            "forecast_hour": hour,
            "status": "success",
            "resumed": True,
            "filename": dest_png.name,
            "path": str(dest_png.relative_to(PROJECT_ROOT)),
            "size_kb": round(dest_png.stat().st_size / 1024.0, 1),
            "download_s": 0.0,
            "extract_s": 0.0,
            "render_s": 0.0,
            "total_s": 0.0,
            "peak_rss_mb": round(rss_mb, 1),
        }

    primary_s3 = AWSS3Source(bucket_name="noaa-gfs-bdp-pds")
    fallback_nomads = NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod")
    source_mgr = SourceManager(primary=primary_s3, fallback=fallback_nomads)
    downloader = DownloadManager(source_manager=source_mgr, raw_cache_dir=PROJECT_ROOT / "data" / "raw")

    grib_rel = gfs_cfg["file_patterns"]["grib"].format(date=date, cycle=cycle_clean, hour=hour)
    idx_rel = gfs_cfg["file_patterns"]["index"].format(date=date, cycle=cycle_clean, hour=hour)

    try:
        if early_start:
            CycleResolver.wait_for_hour(source_mgr, idx_rel, max_wait_s=300.0)

        # Stage 1: Single-pass download of ALL configured layer fields for this hour
        t_dl0 = time.perf_counter()
        queries = DownloadManager.collect_queries_for_model(settings.layers, "gfs", hour)
        field_paths = downloader.download_hour_fields(
            model="gfs",
            date=date,
            cycle=cycle_clean,
            forecast_hour=hour,
            relative_grib_path=grib_rel,
            relative_idx_path=idx_rel,
            queries=queries,
        )
        download_s = time.perf_counter() - t_dl0

        # Stage 2 & 3: Extract & Render target layer from cached slice
        if layer == "dewpoint_2m":
            dpt_grib = field_paths[("DPT", "2 m above ground")]
            _, metrics = DewpointLayerRenderer.render(
                grib_path=dpt_grib,
                region_cfg=region_cfg,
                colortables_cfg=settings.colortables,
                dest_path=dest_png,
                branding_cfg=settings.branding,
                model_id="gfs",
                model_display="GFS 0.25 deg",
                colortable_key="dewpoint_pivotal_sampled",
                return_metrics=True,
            )
        else:
            t2m_grib = field_paths[("TMP", "2 m above ground")]
            _, metrics = TemperatureLayerRenderer.render(
                grib_path=t2m_grib,
                region_cfg=region_cfg,
                colortables_cfg=settings.colortables,
                dest_path=dest_png,
                branding_cfg=settings.branding,
                model_id="gfs",
                model_display="GFS 0.25°",
                colortable_key="temperature",
                return_metrics=True,
            )

        total_s = time.perf_counter() - t0
        # macOS ru_maxrss is in bytes
        rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)

        return {
            "forecast_hour": hour,
            "status": "success",
            "resumed": False,
            "filename": dest_png.name,
            "path": str(dest_png.relative_to(PROJECT_ROOT)),
            "size_kb": round(dest_png.stat().st_size / 1024.0, 1),
            "download_s": round(download_s, 3),
            "extract_s": round(metrics["extract_s"], 3),
            "render_s": round(metrics["render_s"], 3),
            "total_s": round(total_s, 3),
            "peak_rss_mb": round(rss_mb, 1),
        }
    except Exception as e:
        return {
            "forecast_hour": hour,
            "status": "failed",
            "resumed": False,
            "error": str(e),
            "download_s": 0.0,
            "extract_s": 0.0,
            "render_s": 0.0,
            "total_s": round(time.perf_counter() - t0, 3),
            "peak_rss_mb": 0.0,
        }


def main():
    args = parse_args()
    settings = load_config(PROJECT_ROOT / "config")
    gfs_cfg = settings.models["gfs"]
    idx_pattern = gfs_cfg["file_patterns"]["index"]

    primary_s3 = AWSS3Source(bucket_name="noaa-gfs-bdp-pds")
    fallback_nomads = NOAANOMADSSource(base_url="https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod")
    source_mgr = SourceManager(primary=primary_s3, fallback=fallback_nomads)

    # 1. Cycle Resolution & Availability Check
    hours = CycleResolver.get_hours_for_model(gfs_cfg)
    if args.date and args.cycle:
        date_str, cycle_str = args.date, args.cycle
        resolved_src = "manual"
    else:
        req_hour = 0 if args.early_start else (max(hours) if hours else 0)
        date_str, cycle_str, resolved_src = CycleResolver.find_latest_cycle(
            source_mgr=source_mgr,
            idx_pattern=idx_pattern,
            require_hour=req_hour,
            lookback_days=3,
            model_cfg=gfs_cfg,
        )

    print(f"=== GFS Pilot: {date_str} {cycle_str}z (source: {resolved_src}) ===")
    print(f"Checking availability for all {len(hours)} hours (f{hours[0]:03d}..f{hours[-1]:03d})...")
    avail_report = CycleResolver.check_hours_availability(
        source_mgr=source_mgr,
        idx_pattern=idx_pattern,
        date=date_str,
        cycle=cycle_str,
        hours=hours,
        max_workers=16,
    )
    print(
        f"Availability: {avail_report['available_count']}/{avail_report['total_expected']} hours exist. "
        f"Missing: {avail_report['missing_hours'] or 'None'}"
    )

    layer = args.layer
    region_name = settings.branding.get("default_region", "CONUS_pivotal")
    region_cfg = settings.regions[region_name]
    colortable_key = "dewpoint_pivotal_sampled" if layer == "dewpoint_2m" else "temperature"
    cycle_tag = f"{cycle_str}z"
    run_id = f"{date_str}_{cycle_tag}"
    single_dir = PROJECT_ROOT / "data" / "output" / "gfs" / layer / region_name / "single" / run_id
    gif_dir = PROJECT_ROOT / "data" / "output" / "gfs" / layer / region_name / "gif" / run_id
    loop_dir = PROJECT_ROOT / "data" / "output" / "gfs" / layer / region_name / "loop" / run_id

    # 2. Parallel Processing (Download + Extract + Render)
    t_wall0 = time.perf_counter()
    frames_status: List[Dict[str, Any]] = []
    completed_count = 0

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(process_single_hour, h, date_str, cycle_str, args.early_start, args.force, layer): h
            for h in hours
        }
        for fut in as_completed(futures):
            res = fut.result()
            frames_status.append(res)
            completed_count += 1
            if res["status"] == "failed":
                print(f"[{completed_count:3d}/129] FAILED f{res['forecast_hour']:03d}: {res.get('error')}")
            elif completed_count % 15 == 0 or completed_count == len(hours):
                print(
                    f"[{completed_count:3d}/129] f{res['forecast_hour']:03d} "
                    f"(dl={res['download_s']:.2f}s, ext={res['extract_s']:.2f}s, ren={res['render_s']:.2f}s)"
                )

    wall_s = time.perf_counter() - t_wall0
    frames_status.sort(key=lambda x: x["forecast_hour"])
    successful = [f for f in frames_status if f["status"] == "success"]
    failed = [f for f in frames_status if f["status"] == "failed"]

    # Compute timing stats on newly rendered frames (or all if none resumed)
    fresh = [f for f in successful if not f.get("resumed")]
    stat_pool = fresh if fresh else successful

    dl_times = [f["download_s"] for f in stat_pool]
    ext_times = [f["extract_s"] for f in stat_pool]
    ren_times = [f["render_s"] for f in stat_pool]
    tot_times = [f["total_s"] for f in stat_pool]
    peak_mem_mb = max([f["peak_rss_mb"] for f in successful] + [0.0])

    avg_dl = float(np.mean(dl_times)) if dl_times else 0.0
    avg_ext = float(np.mean(ext_times)) if ext_times else 0.0
    avg_ren = float(np.mean(ren_times)) if ren_times else 0.0
    avg_tot = float(np.mean(tot_times)) if tot_times else 0.0
    p95_tot = float(np.percentile(tot_times, 95)) if tot_times else 0.0

    # 3. Segmented GIF, MP4 & WebM compilation
    segment_reports: List[Dict[str, Any]] = []
    if not args.skip_segments and len(successful) == len(hours):
        segments_cfg = gfs_cfg.get("forecast_schedule", {}).get("animation_segments", [])
        gif_dir.mkdir(parents=True, exist_ok=True)
        loop_dir.mkdir(parents=True, exist_ok=True)
        frame_by_hour = {f["forecast_hour"]: PROJECT_ROOT / f["path"] for f in successful}

        print(f"\n--- Building {len(segments_cfg)} Animation Segments (GIF, MP4, WebM) ---")
        for seg in segments_cfg:
            seg_name = seg["name"]
            seg_hours = list(range(seg["start_hour"], seg["end_hour"] + 1, seg["step"]))
            seg_frames = [frame_by_hour[h] for h in seg_hours if h in frame_by_hour]
            if not seg_frames:
                continue

            gif_path = gif_dir / f"{layer}_{seg_name}.gif"
            GifGenerator.create_gif(
                frame_paths=seg_frames,
                dest_path=gif_path,
                colortables_cfg=settings.colortables,
                colortable_key=colortable_key,
                duration_ms=600,
                pause_last_ms=1500,
                loop=0,
                optimize=True,
                target_width=1400,
            )
            gif_qc_cfg = settings.app.get("gif_qc", {})
            max_gif_mb = float(gif_qc_cfg.get("max_gif_mb", 8.0))
            mean_thresh = float(gif_qc_cfg.get("pass_mean_threshold", 4.0))
            mean_thresh_1200 = float(gif_qc_cfg.get("pass_mean_threshold_1200w", 4.0))
            cb_thresh = float(gif_qc_cfg.get("pass_cb_threshold", 6.0))

            GifGenerator.validate_gif(gif_path=gif_path, frame_paths=seg_frames, pass_mean_threshold=mean_thresh, pass_cb_threshold=cb_thresh)
            gif_mb = gif_path.stat().st_size / (1024.0 * 1024.0)

            gif_1200_mb = None
            if gif_mb > max_gif_mb:
                gif_1200_path = gif_dir / f"{layer}_{seg_name}_1200w.gif"
                print(f"Segment {seg_name} GIF is {gif_mb:.2f} MB (> {max_gif_mb} MB). Generating 1200px version...")
                GifGenerator.create_gif(
                    frame_paths=seg_frames,
                    dest_path=gif_1200_path,
                    colortables_cfg=settings.colortables,
                    colortable_key=colortable_key,
                    duration_ms=600,
                    pause_last_ms=1500,
                    loop=0,
                    optimize=True,
                    target_width=1200,
                )
                GifGenerator.validate_gif(
                    gif_path=gif_1200_path,
                    frame_paths=seg_frames,
                    pass_mean_threshold=mean_thresh_1200,
                    pass_cb_threshold=cb_thresh,
                )
                gif_1200_mb = round(gif_1200_path.stat().st_size / (1024.0 * 1024.0), 2)

            import yaml as _yaml
            _m_raw = _yaml.safe_load((PROJECT_ROOT / "config" / "models.yaml").read_text())
            loop_formats = _m_raw.get("outputs", {}).get("loop_formats", ["mp4"])

            loop_res = LoopGenerator.create_loops(
                frame_paths=seg_frames,
                output_dir=loop_dir,
                layer_name=f"{layer}_{seg_name}",
                frame_duration_s=0.6,
                last_frame_pause_s=1.5,
                target_width=1400,
                crf_mp4=20,
                crf_webm=25,
                formats=loop_formats,
            )

            seg_rep = {
                "segment": seg_name,
                "frames": len(seg_frames),
                "gif_mb": round(gif_mb, 2),
                "gif_1200_mb": gif_1200_mb,
                "mp4_mb": loop_res["mp4"]["size_mb"] if "mp4" in loop_res else None,
                "webm_mb": loop_res["webm"]["size_mb"] if "webm" in loop_res else None,
                "qc_passed": True,
            }
            segment_reports.append(seg_rep)
            print(
                f"  Segment {seg_name} ({len(seg_frames)}f): "
                f"GIF={seg_rep['gif_mb']}MB"
                + (f" (1200w={gif_1200_mb}MB)" if gif_1200_mb else "")
                + (f" | MP4={seg_rep['mp4_mb']}MB" if seg_rep["mp4_mb"] is not None else "")
                + (f" | WebM={seg_rep['webm_mb']}MB" if seg_rep["webm_mb"] is not None else "")
                + " [QC PASS]"
            )

    # 4. Atomic latest.json pointers (replaces latest/ copy mirrors)
    if len(successful) == len(hours):
        LocalStorageBackend.write_latest_pointer(
            pointer_path=single_dir.parent / "latest.json",
            model="gfs",
            layer=layer,
            region=region_name,
            output_type="single",
            run_id=run_id,
            available_frames=[f["filename"] for f in successful],
            status="complete",
        )
        if segment_reports:
            LocalStorageBackend.write_latest_pointer(
                pointer_path=gif_dir.parent / "latest.json",
                model="gfs",
                layer=layer,
                region=region_name,
                output_type="gif",
                run_id=run_id,
                available_frames=[p.name for p in sorted(gif_dir.glob("*.gif"))],
                status="complete",
            )
            LocalStorageBackend.write_latest_pointer(
                pointer_path=loop_dir.parent / "latest.json",
                model="gfs",
                layer=layer,
                region=region_name,
                output_type="loop",
                run_id=run_id,
                available_frames=[p.name for p in sorted(loop_dir.glob("*.*"))],
                status="complete",
            )
        print("\nUpdated latest.json pointers atomically for single, gif, and loop.")

    LocalStorageBackend.write_runs_index(single_dir.parent, "gfs", layer, region_name, "single", expected_frames=len(hours))
    if gif_dir.exists():
        LocalStorageBackend.write_runs_index(gif_dir.parent, "gfs", layer, region_name, "gif")
    if loop_dir.exists():
        LocalStorageBackend.write_runs_index(loop_dir.parent, "gfs", layer, region_name, "loop")
    print("Updated runs.json indexes atomically.")

    # 5. Summary & Projections
    raw_mb = _dir_size_mb(PROJECT_ROOT / "data" / "raw" / "gfs" / date_str / cycle_tag)
    single_mb = _dir_size_mb(single_dir)
    gif_mb_tot = _dir_size_mb(gif_dir)
    loop_mb_tot = _dir_size_mb(loop_dir)
    total_disk_mb = raw_mb + single_mb + gif_mb_tot + loop_mb_tot

    projected_images_day = 129 * 70 * 4
    projected_cpu_hours_day = (projected_images_day * avg_tot) / 3600.0

    summary = {
        "run_id": run_id,
        "frames_expected": len(hours),
        "frames_succeeded": len(successful),
        "frames_failed": len(failed),
        "wall_time_s": round(wall_s, 2),
        "avg_download_s": round(avg_dl, 3),
        "avg_extract_s": round(avg_ext, 3),
        "avg_render_s": round(avg_ren, 3),
        "avg_total_s_per_frame": round(avg_tot, 3),
        "p95_total_s_per_frame": round(p95_tot, 3),
        "peak_worker_rss_mb": round(peak_mem_mb, 1),
        "disk_mb": {
            "raw_grib": round(raw_mb, 2),
            "single_png": round(single_mb, 2),
            "gif": round(gif_mb_tot, 2),
            "loop_video": round(loop_mb_tot, 2),
            "total": round(total_disk_mb, 2),
        },
        "segments": segment_reports,
        "projection_70_layers_4_runs": {
            "images_per_day": projected_images_day,
            "cpu_hours_per_day": round(projected_cpu_hours_day, 2),
        },
    }

    manifest_path = single_dir / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump({"summary": summary, "frames": frames_status}, f, indent=2)

    print("\n================ 16-DAY PILOT TELEMETRY ================")
    print(f"Run:                 {run_id}")
    print(f"Frames:              {len(successful)}/{len(hours)} succeeded ({len(failed)} failed)")
    print(f"Wall Clock Time:     {wall_s:.2f} s ({args.workers} workers)")
    print(f"Stage Avg (dl/ext/ren): {avg_dl:.2f}s / {avg_ext:.2f}s / {avg_ren:.2f}s")
    print(f"Sec / Frame (Avg/P95):  {avg_tot:.2f}s / {p95_tot:.2f}s")
    print(f"Peak Worker RSS:     {peak_mem_mb:.1f} MB")
    print(f"Disk Used:           {total_disk_mb:.2f} MB (raw={raw_mb:.1f}, png={single_mb:.1f}, gif={gif_mb_tot:.1f}, loop={loop_mb_tot:.1f})")
    print(f"Projection (70L x 4R):  {projected_images_day:,} images/day | {projected_cpu_hours_day:.2f} CPU-hours/day")


if __name__ == "__main__":
    main()
