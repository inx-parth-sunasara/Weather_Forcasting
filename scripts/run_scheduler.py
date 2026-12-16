#!/usr/bin/env python3
"""Run the autonomous forecast cycle scheduler (--once or --loop)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from weather_pipeline.scheduler.runner import SchedulerRunner  # noqa: E402
from weather_pipeline.scheduler.state import per_model_state_enabled, scheduler_lane_for_model  # noqa: E402


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "parity-check":
        sys.path.insert(0, str(PROJECT_ROOT))
        from tools.parity_check import main as parity_main
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        parity_main()
        return

    ap = argparse.ArgumentParser(description="Autonomous weather pipeline scheduler.")
    mode_grp = ap.add_mutually_exclusive_group()
    mode_grp.add_argument("--once", action="store_true", help="Run one scheduler pass and exit.")
    mode_grp.add_argument("--loop", action="store_true", help="Poll continuously on poll_interval_min.")
    ap.add_argument("--profile", choices=["smoke", "demo", "full"], default="smoke")
    ap.add_argument("--mode", choices=["verify", "full"], default="full")
    ap.add_argument("--model", type=str, default=None, help="Optional comma-separated model IDs.")
    ap.add_argument("--cycle", type=str, default=None, help="Optional cycle override (YYYYMMDD_HHz).")
    ap.add_argument("--dry-run", action="store_true", help="Plan and log without downloading, rendering, or deleting.")
    ap.add_argument("--no-video", action="store_true", help="Skip MP4 video generation.")
    args = ap.parse_args()

    models = [m.strip() for m in args.model.split(",") if m.strip()] if args.model else None
    cycles_override = {m: [args.cycle] for m in (models or [])} if args.cycle and models else None

    lane = None
    if per_model_state_enabled():
        lanes = sorted({scheduler_lane_for_model(m) for m in (models or [])})
        if len(lanes) != 1:
            ap.error(
                "SCHEDULER_PER_MODEL_STATE=1 needs --model with models from exactly one lane "
                f"(hrrr | gfs | rrfs | hafsa,hafsb); got lanes={lanes or 'none'}"
            )
        lane = lanes[0]
    runner = SchedulerRunner(project_root=PROJECT_ROOT, lane=lane)
    if args.loop:
        runner.run_loop(models=models, profile=args.profile, mode=args.mode, dry_run=args.dry_run, no_video=args.no_video, cycles_override=cycles_override)
    else:
        runner.run_once(models=models, profile=args.profile, mode=args.mode, dry_run=args.dry_run, no_video=args.no_video, cycles_override=cycles_override)


if __name__ == "__main__":
    main()
