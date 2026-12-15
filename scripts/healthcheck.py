#!/usr/bin/env python3
"""Container healthcheck: exits 1 if scheduler heartbeat is missing or older than 3 * poll_interval_min."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def check_heartbeat(heartbeat_path: Path, max_age_min: float, now_dt: datetime | None = None) -> tuple[bool, str]:
    if not heartbeat_path.exists():
        return False, f"STALE: heartbeat missing ({heartbeat_path})"
    try:
        data = json.loads(heartbeat_path.read_text(encoding="utf-8"))
        ts = datetime.strptime(data["ts"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except Exception as exc:
        return False, f"STALE: invalid heartbeat ({exc})"
    now = now_dt or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    age_min = (now - ts).total_seconds() / 60.0
    if age_min > max_age_min:
        return False, f"STALE: age={age_min:.1f}m > max={max_age_min:.1f}m"
    return True, f"OK: age={age_min:.1f}m <= max={max_age_min:.1f}m"


def main() -> None:
    # FUTURE: Trigger CloudWatch / SNS / Slack alarms on stale heartbeat, missed cycles, or repeated download/render failures.
    # FUTURE: Expose a web monitoring dashboard reading events.jsonl and heartbeat.json.
    ap = argparse.ArgumentParser()
    ap.add_argument("--heartbeat", type=Path, default=None)
    args = ap.parse_args()

    settings = yaml.safe_load((PROJECT_ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")) or {}
    scfg = settings.get("scheduler", {})
    hb_path = args.heartbeat or Path(scfg.get("heartbeat_file", "./data/state/heartbeat.json"))
    if not hb_path.is_absolute():
        hb_path = PROJECT_ROOT / hb_path
    max_age = 3.0 * float(scfg.get("poll_interval_min", 10))
    ok, msg = check_heartbeat(hb_path, max_age)
    print(msg)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
