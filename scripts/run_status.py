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


def _redis_stats(settings_cfg: Dict[str, Any]) -> Tuple[int, int, int]:
    q_backend = str(os.environ.get("QUEUE_BACKEND") or (settings_cfg.get("queue") or {}).get("backend") or "local").lower()
    if q_backend != "redis":
        return 0, 0, 0
    try:
        import redis
        import rq

        url = str(os.environ.get("REDIS_URL") or (settings_cfg.get("queue") or {}).get("redis_url") or "redis://redis:6379/0")
        conn = redis.Redis.from_url(url, socket_timeout=3)
        q_len = sum(rq.Queue(n, connection=conn).count for n in ("render", "loop"))
        workers = rq.Worker.all(connection=conn)
        busy = sum(1 for w in workers if w.get_state() == "busy")
        return q_len, len(workers), busy
    except Exception:
        return -1, -1, -1


def _storage_counts(settings_cfg: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = defaultdict(lambda: {"png": 0, "gif": 0, "mp4": 0})
    backend = str(os.environ.get("STORAGE_BACKEND") or (settings_cfg.get("storage") or {}).get("backend") or "local").lower()
    if backend == "s3":
        try:
            import boto3

            ep = os.environ.get("AWS_ENDPOINT_URL") or (settings_cfg.get("storage") or {}).get("s3", {}).get("endpoint_url") or None
            bucket = os.environ.get("S3_BUCKET") or (settings_cfg.get("storage") or {}).get("s3", {}).get("bucket") or "weather-local"
            prefix = (os.environ.get("S3_PREFIX") or (settings_cfg.get("storage") or {}).get("s3", {}).get("prefix") or "weather-output").strip("/")
            region = os.environ.get("AWS_REGION") or (settings_cfg.get("storage") or {}).get("s3", {}).get("region") or "us-east-1"
            s3 = boto3.client("s3", endpoint_url=ep, region_name=region)
            p = s3.get_paginator("list_objects_v2")
            for pg in p.paginate(Bucket=bucket, Prefix=prefix):
                for o in pg.get("Contents", []):
                    k = o["Key"]
                    rel = k[len(prefix) + 1:] if prefix and k.startswith(prefix + "/") else k
                    mod = rel.split("/")[0]
                    ext = k.rsplit(".", 1)[-1].lower() if "." in k else ""
                    if ext in ("png", "gif", "mp4"):
                        out[mod][ext] += 1
            return out
        except Exception:
            pass
    out_root = PROJECT_ROOT / "data" / "output"
    if out_root.exists():
        for mdir in out_root.iterdir():
            if not mdir.is_dir():
                continue
            for ext in ("png", "gif", "mp4"):
                out[mdir.name][ext] = sum(1 for _ in mdir.rglob(f"*.{ext}"))
    return out


def main() -> None:
    settings_cfg = _load_yaml(PROJECT_ROOT / "config" / "settings.yaml")
    models_cfg = _load_yaml(PROJECT_ROOT / "config" / "models.yaml").get("models") or {}
    state_path = Path(os.environ.get("STATE_FILE") or (PROJECT_ROOT / "data" / "state" / "scheduler_state.json"))
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    q_len, w_total, w_busy = _redis_stats(settings_cfg)
    scounts = _storage_counts(settings_cfg)

    print(f"Queue: backend={os.environ.get('QUEUE_BACKEND', (settings_cfg.get('queue') or {}).get('backend', 'local'))} queued={q_len} workers={w_total} (busy={w_busy})")
    csv_rows: List[List[str]] = []

    for mod in ("gfs", "hrrr", "hafsa", "hafsb"):
        mcfg = models_cfg.get(mod) or {}
        active = list(mcfg.get("active_layers") or [])
        mstate = (state.get("models") or {}).get(mod) or {}
        cycles = sorted(k for k, v in mstate.items() if isinstance(v, dict))
        latest_cyc = cycles[-1] if cycles else "none"
        hrs_done = 0
        hrs_total = 0
        rendered_l: Dict[str, int] = Counter()
        skipped_l: Dict[str, str] = {}
        failed_l: Dict[str, str] = {}

        if latest_cyc != "none":
            cdict = mstate[latest_cyc]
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
                    csv_rows.append([mod, latest_cyc, lid, str(h_str), st, err])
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
            f"\n[{mod.upper()}] cycle={latest_cyc} hours={hrs_done}/{hrs_total} "
            f"PNG={mc['png']} GIF={mc['gif']} MP4={mc['mp4']}"
        )
        print(f"  rendered_layers ({len(rendered_l)}): {sorted(rendered_l.keys())[:10]}{'...' if len(rendered_l) > 10 else ''}")
        print(f"  skipped_layers ({len(skipped_l)}): {dict(list(skipped_l.items())[:10])}")
        print(f"  failed_layers ({len(failed_l)}): {dict(list(failed_l.items())[:10])}")

    rep_path = PROJECT_ROOT / "data" / "review" / "run_report.csv"
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    with rep_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "cycle", "layer", "hour", "status", "reason"])
        w.writerows(csv_rows)
    print(f"\nWrote {rep_path} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
