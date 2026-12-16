#!/usr/bin/env python3
"""Print live scheduler/queue/storage status per model and write data/review/run_report.csv."""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def _redis_stats(settings_cfg: Dict[str, Any]) -> Tuple[str, int, int, int]:
    q_backend = str(os.environ.get("QUEUE_BACKEND") or (settings_cfg.get("queue") or {}).get("backend") or "local").lower()
    if q_backend not in ("redis", "celery"):
        return q_backend, 0, 0, 0
    import redis

    url = str(os.environ.get("REDIS_URL") or (settings_cfg.get("queue") or {}).get("redis_url") or "redis://redis:6379/0")
    conn = redis.Redis.from_url(url, socket_timeout=3)
    conn.ping()
    if q_backend == "celery":
        q_len = sum(int(conn.llen(n)) for n in ("download", "render", "loop"))
        return f"celery ({url})", q_len, 0, 0
    import rq

    q_len = sum(rq.Queue(n, connection=conn).count for n in ("render", "loop"))
    workers = rq.Worker.all(connection=conn)
    busy = sum(1 for w in workers if w.get_state() == "busy")
    return f"redis ({url})", q_len, len(workers), busy


def _storage_counts(settings_cfg: Dict[str, Any]) -> Tuple[str, Dict[str, Dict[str, int]]]:
    out: Dict[str, Dict[str, int]] = defaultdict(lambda: {"png": 0, "gif": 0, "mp4": 0})
    backend = str(os.environ.get("STORAGE_BACKEND") or (settings_cfg.get("storage") or {}).get("backend") or "local").lower()
    if backend == "s3":
        import boto3

        ep = os.environ.get("AWS_ENDPOINT_URL") or (settings_cfg.get("storage") or {}).get("s3", {}).get("endpoint_url") or None
        bucket = os.environ.get("S3_BUCKET") or (settings_cfg.get("storage") or {}).get("s3", {}).get("bucket") or "weather-local"
        prefix = (os.environ.get("S3_PREFIX") or (settings_cfg.get("storage") or {}).get("s3", {}).get("prefix") or "weather-output").strip("/")
        region = os.environ.get("AWS_REGION") or (settings_cfg.get("storage") or {}).get("s3", {}).get("region") or "us-east-1"
        s3 = boto3.client("s3", endpoint_url=ep, region_name=region)
        p = s3.get_paginator("list_objects_v2")
        total_objs = 0
        for pg in p.paginate(Bucket=bucket, Prefix=prefix):
            for o in pg.get("Contents", []):
                total_objs += 1
                k = o["Key"]
                rel = k[len(prefix) + 1:] if prefix and k.startswith(prefix + "/") else k
                mod = rel.split("/")[0]
                ext = k.rsplit(".", 1)[-1].lower() if "." in k else ""
                if ext in ("png", "gif", "mp4"):
                    out[mod][ext] += 1
        src_desc = f"MinIO/S3 (endpoint={ep}, bucket={bucket}, prefix={prefix}, objects={total_objs})"
        if total_objs == 0:
            raise RuntimeError(f"Storage source is EMPTY: {src_desc}")
        return src_desc, out

    out_root = PROJECT_ROOT / "data" / "output"
    src_desc = f"local ({out_root})"
    if not out_root.exists():
        raise RuntimeError(f"Storage directory missing: {out_root}")
    for mdir in out_root.iterdir():
        if not mdir.is_dir():
            continue
        for ext in ("png", "gif", "mp4"):
            out[mdir.name][ext] = sum(1 for _ in mdir.rglob(f"*.{ext}"))
    if sum(v["png"] + v["gif"] + v["mp4"] for v in out.values()) == 0:
        raise RuntimeError(f"Storage source is EMPTY: {src_desc}")
    return src_desc, out


def main() -> None:
    settings_cfg = _load_yaml(PROJECT_ROOT / "config" / "settings.yaml")
    models_cfg = _load_yaml(PROJECT_ROOT / "config" / "models.yaml").get("models") or {}
    if os.environ.get("STATE_FILE"):
        state_paths = [Path(os.environ["STATE_FILE"])]
    else:
        # Legacy scheduler_state.json plus per-lane scheduler_state.<lane>.json files
        state_dir = Path(os.environ["SCRATCH_DIR"]) / "state" if os.environ.get("SCRATCH_DIR") else PROJECT_ROOT / "data" / "state"
        state_paths = sorted(p for p in state_dir.glob("scheduler_state*.json") if p.is_file())
    state_paths = [p for p in state_paths if p.exists()]
    if not state_paths:
        print("ERROR: No scheduler state file found", file=sys.stderr)
        sys.exit(1)
    state: dict = {}
    for sp in state_paths:
        part = json.loads(sp.read_text(encoding="utf-8"))
        for key, val in part.items():
            if isinstance(val, dict):
                state.setdefault(key, {}).update(val)
            else:
                state[key] = val

    try:
        q_desc, q_len, w_total, w_busy = _redis_stats(settings_cfg)
        src_desc, scounts = _storage_counts(settings_cfg)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Data source : {src_desc}")
    print(f"State file  : {state_path}")
    print(f"Queue       : {q_desc} | queued={q_len} workers={w_total} (busy={w_busy})")

    csv_rows: List[List[str]] = []
    for mod in ("gfs", "hrrr", "hafsa", "hafsb"):
        mcfg = models_cfg.get(mod) or {}
        active = list(mcfg.get("active_layers") or [])
        mstate = (state.get("models") or {}).get(mod) or {}
        cycles = sorted(k for k, v in mstate.items() if isinstance(v, dict))
        current_cyc = cycles[-1] if cycles else "none"
        older_cycs = cycles[:-1]
        hrs_done = 0
        hrs_total = 0
        rendered_l: Dict[str, int] = Counter()
        skipped_l: Dict[str, str] = {}
        failed_l: Dict[str, str] = {}

        if current_cyc != "none":
            cdict = mstate[current_cyc]
            hrs_map = cdict.get("hours", cdict) if isinstance(cdict.get("hours"), dict) else cdict
            hrs_total = len(hrs_map)
            for h_str, hv in sorted(hrs_map.items()):
                if not isinstance(hv, dict):
                    continue
                lmap = hv.get("layers", hv) if isinstance(hv.get("layers"), dict) else hv
                all_done = True
                for lid, lv in lmap.items():
                    if not isinstance(lv, dict):
                        continue
                    st = str(lv.get("status") or "pending")
                    err = str(lv.get("last_error") or "")
                    csv_rows.append([mod, current_cyc, lid, str(h_str), st, err])
                    if st == "published":
                        rendered_l[lid] += 1
                    elif st == "skipped":
                        skipped_l.setdefault(lid, err or "skipped")
                    elif st == "failed":
                        failed_l.setdefault(lid, err or "failed")
                    else:
                        all_done = False
                if all_done and lmap:
                    hrs_done += 1

        mc = scounts.get(mod, {"png": 0, "gif": 0, "mp4": 0})
        print(
            f"\n[{mod.upper()}] current_cycle={current_cyc} hours={hrs_done}/{hrs_total} "
            f"PNG={mc['png']} GIF={mc['gif']} MP4={mc['mp4']} | older_cycles={older_cycs}"
        )
        print(f"  rendered ({len(rendered_l)}/{len(active)}): {sorted(rendered_l.keys())}")
        print(f"  skipped  ({len(skipped_l)}): {skipped_l}")
        print(f"  failed   ({len(failed_l)}): {failed_l}")

    rep_path = PROJECT_ROOT / "data" / "review" / "run_report.csv"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with rep_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cycle", "layer", "hour", "status", "reason"])
        w.writerows(csv_rows)
    print(f"\nWrote {rep_path} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
