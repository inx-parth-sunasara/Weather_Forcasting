#!/usr/bin/env python3
"""Run latest available cycles for configured models & layers (supports --models and --dry-run)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))
os.environ.setdefault("XDG_CACHE_HOME", str(PROJECT_ROOT / ".cache"))
os.environ.setdefault("XDG_DATA_HOME", str(PROJECT_ROOT / ".local-share"))
os.environ.setdefault("CARTOPY_DATA_DIR", str(PROJECT_ROOT / ".local-share" / "cartopy"))

from weather_pipeline.pipeline.latest_runner import run_latest


def print_plan(plan: dict) -> None:
    print(f"\n=== EXECUTION PLAN (mode={plan['mode']}, max_hour={plan['max_hour']}) ===")
    headers = ["model", "cycle type", "layers", "frames/layer", "total PNGs", "est DL (MB)", "est CPU (s)"]
    rows = []
    for r in plan["rows"]:
        fvals = sorted(set(r["frames_per_layer"].values()))
        f_str = str(fvals[0]) if len(fvals) == 1 else f"{min(fvals)}..{max(fvals)}"
        rows.append([r["model"], r["cycle_type"], str(r["layers"]), f_str, str(r["total_pngs"]), str(r["est_dl_mb"]), str(r["est_cpu_s"])])
    widths = [max(len(h), max((len(row[i]) for row in rows), default=0)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        print(fmt.format(*row))
    print(sep)
    print(f"Total (primary cycle): {plan['total_pngs']} PNGs | ~{plan['est_dl_mb']} MiB download | ~{plan['est_cpu_s']}s CPU (~{plan['est_cpu_s']/60:.1f} min)")
    if plan.get("notes"):
        for note in plan["notes"]:
            print(f"  Note: {note}")


def print_summary(report: dict) -> None:
    mode = "DRY-RUN" if report.get("dry_run") else f"REAL RUN ({report.get('mode', 'full')})"
    ret = report["retention_preview"]
    print(f"\n=== RUN_LATEST ({mode}) ===")
    print(f"Free disk space: {report['free_gb']:.2f} GB | Estimated download+output needed: {report['est_mb_needed']:.1f} MB")
    print(f"Retention dry-run: would delete {len(ret['deleted_dirs'])} dir(s) ({ret['mb_freed']} MB)")
    if ret["deleted_dirs"]:
        for d in ret["deleted_dirs"]:
            print(f"  - would delete: {d}")

    rows = report["results"]
    headers = ["model", "layer", "old cycle", "new cycle", "status", "failure reason", "dl/ren/gif (s)"]
    col_keys = ["model", "layer", "old_cycle", "new_cycle", "status", "reason"]
    widths = [max(len(h), max((len(str(r[k])) for r in rows), default=0)) for h, k in zip(headers[:-1], col_keys)]
    widths.append(max(len(headers[-1]), max((len(f"{r['dl_s']:.1f}/{r['ren_s']:.1f}/{r['gif_s']:.1f}") for r in rows), default=0)))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for r in rows:
        tstr = f"{r['dl_s']:.1f}/{r['ren_s']:.1f}/{r['gif_s']:.1f}"
        print(fmt.format(r["model"], r["layer"], r["old_cycle"], r["new_cycle"], r["status"], r["reason"], tstr))
    print(sep)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run latest weather model cycles cleanly.")
    parser.add_argument("--models", "--model", dest="models", type=str, default="gfs,hrrr", help="Comma-separated model IDs")
    parser.add_argument("--layers", type=str, default=None, help="Optional comma-separated layer IDs")
    parser.add_argument("--mode", type=str, default="full", choices=["full", "verify"], help="Run mode: full (data/output + latest) or verify (data/review only)")
    parser.add_argument("--profile", type=str, default="full", choices=["smoke", "demo", "full"], help="Run profile: smoke (3h, 6 layers), demo (<=24h), full (all configured)")
    parser.add_argument("--hours", type=str, default=None, help="Optional comma-separated forecast hours override (e.g. 0,6,24)")
    parser.add_argument("--max-hour", type=int, default=None, help="Optional max forecast hour for --mode verify")
    parser.add_argument("--cycle", type=str, default=None, help="Optional cycle: latest | YYYYMMDD_HHz | HH")
    parser.add_argument("--plan", action="store_true", help="Print frame/size/CPU plan without downloading or rendering")
    parser.add_argument("--progressive", action="store_true", help="Process available hours progressively without requiring full cycle")
    parser.add_argument("--dry-run", action="store_true", help="Plan only; no downloads, writes, or deletes")
    parser.add_argument("--no-gif", action="store_true", help="Skip GIF generation")
    parser.add_argument("--no-video", action="store_true", help="Skip video loop generation")
    parser.add_argument("--workers", type=int, default=None, help="Shared pool worker count (defaults to config/settings.yaml)")
    parser.add_argument("--output-root", type=str, default=None, help="Optional output root directory")
    parser.add_argument("--storm", type=str, default=None, help="Optional HAFS storm ID (e.g. 97s) or model:storm")
    parser.add_argument("--max-storms", type=int, default=None, help="Max HAFS storms per cycle (defaults to models.yaml)")
    args = parser.parse_args()

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    layers = [l.strip() for l in args.layers.split(",") if l.strip()] if args.layers else None
    storm_overrides = None
    if args.storm:
        storm_overrides = {}
        for tok in args.storm.split(","):
            tok = tok.strip()
            if ":" in tok:
                m_id, st_id = tok.split(":", 1)
                storm_overrides[m_id.strip()] = st_id.strip().lower()
            else:
                for m_id in models:
                    if m_id.startswith("hafs"):
                        storm_overrides[m_id] = tok.lower()
    hours_override = [int(x.strip()) for x in args.hours.split(",") if x.strip()] if args.hours else None
    cycle_arg = None if (args.cycle is None or args.cycle.lower() == "latest") else args.cycle
    out_root = Path(args.output_root) if args.output_root else None
    report = run_latest(
        PROJECT_ROOT,
        models=models,
        dry_run=args.dry_run,
        workers=args.workers,
        output_root=out_root,
        mode=args.mode,
        profile=args.profile,
        hours_override=hours_override,
        no_gif=args.no_gif,
        no_video=args.no_video,
        max_hour=args.max_hour,
        layers=layers,
        plan_only=(args.plan or args.dry_run),
        cycle_override=cycle_arg,
        progressive=args.progressive,
        storm_overrides=storm_overrides,
        max_storms=args.max_storms,
    )
    if args.plan or args.dry_run:
        print_plan(report)
        return
    print_summary(report)
    if "wall_clock_s" in report:
        print(f"Wall clock: {report['wall_clock_s']}s | CPU time: {report['cpu_time_s']}s | Peak RSS: {report['peak_rss_mib']} MiB | Workers: {report['workers']}")


if __name__ == "__main__":
    main()
