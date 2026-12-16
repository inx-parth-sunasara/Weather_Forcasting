#!/usr/bin/env bash
set -euo pipefail

# Production Compose + MinIO smoke test (safe: uses temp SCRATCH_DIR and isolated project/volumes).
# Uses the real production Celery path with the per-lane layout of docker-compose.prod.yml:
#   one-shot "scheduler" tools container (SchedulerRunner lane="hrrr") enqueues ->
#   download-worker (queue download) and worker-fast (queues render_fast + loop_fast) execute.
# Only the HRRR fast lane is exercised; render-bulk / loop-bulk and the per-model scheduler services are not started.
# Needs ~6 GB Docker RAM (redis 384m + download 1024m + worker-fast 3072m + tools 1024m + MinIO).
# worker-fast is capped at 0.9 vCPU, so timings are not comparable with runs before the lane split.
# Never touches existing ./data/ or existing Docker volumes.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROJECT_NAME="wx_smoke_$(date +%s)_$$"
SCRATCH_TMP="$(mktemp -d /tmp/spartan_prod_smoke.XXXXXX)"
STATS_LOG="$SCRATCH_TMP/docker_stats.log"
DISK_LOG="$SCRATCH_TMP/scratch_disk.log"
TIMING_JSON="$SCRATCH_TMP/timing.json"
MONITOR_PID=""
FAILED=0

dump_service_logs() {
  echo ""
  echo "==================== SERVICE LOGS (last 100 lines) ===================="
  for svc in minio; do
    echo "--- $svc (docker-compose.yml) ---"
    docker compose -p "$PROJECT_NAME" -f docker-compose.yml logs --tail=100 "$svc" 2>&1 || true
  done
  for svc in redis download-worker worker-fast; do
    echo "--- $svc (docker-compose.prod.yml) ---"
    docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml logs --tail=100 "$svc" 2>&1 || true
  done
  echo "======================================================================="
}

cleanup() {
  local rc=$?
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
  if [[ $rc -ne 0 || $FAILED -ne 0 ]]; then
    dump_service_logs
  fi
  echo "[smoke] Tearing down isolated project $PROJECT_NAME and test volumes..."
  SCRATCH_DIR="$SCRATCH_TMP" docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml down -v --remove-orphans >/dev/null 2>&1 || true
  docker compose -p "$PROJECT_NAME" -f docker-compose.yml down -v --remove-orphans >/dev/null 2>&1 || true
  rm -rf "$SCRATCH_TMP"
}
trap cleanup EXIT

export SCRATCH_DIR="$SCRATCH_TMP"
export STORAGE_BACKEND="s3"
export QUEUE_BACKEND="celery"
export S3_BUCKET="weather-local"
export S3_PREFIX="smoke-test"
export AWS_REGION="us-east-1"
export AWS_ENDPOINT_URL="http://minio:9000"
export AWS_ACCESS_KEY_ID="minioadmin"
export AWS_SECRET_ACCESS_KEY="minioadmin"
export S3_EXPIRE_MODE="tag"
export RAW_MAX_AGE_HOURS="48"
export MIN_FREE_DISK_GB="1.0"

echo "[smoke] Project: $PROJECT_NAME | Temp SCRATCH_DIR: $SCRATCH_TMP"
echo "[smoke] Starting MinIO (docker-compose.yml) and prod Redis/workers (docker-compose.prod.yml)..."

docker compose -p "$PROJECT_NAME" -f docker-compose.yml up -d minio minio-init
# HRRR runs on the fast lane (render_fast + loop_fast); bulk lanes are not needed for this smoke test.
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml up -d redis download-worker worker-fast

echo "[smoke] Running scripts/check_config.py..."
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm -T --entrypoint python scheduler scripts/check_config.py

# Background sampler for docker stats + peak scratch disk
EARLY_LATEST_FLAG="$SCRATCH_TMP/early_latest.flag"
(
  while true; do
    docker stats --no-stream --format "{{.Name}} {{.MemUsage}}" 2>/dev/null \
      | grep "^${PROJECT_NAME}" >> "$STATS_LOG" || true
    du -sk "$SCRATCH_TMP" 2>/dev/null | awk '{print $1}' >> "$DISK_LOG" || true
    # Check that latest.json does NOT appear on S3 before finalize_dispatched is set in Redis
    fin_set=$(docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml exec -T redis redis-cli KEYS "finalize_dispatched:*" 2>/dev/null | tr -d '\r\n' || true)
    if [[ -z "$fin_set" ]]; then
      has_latest=$(docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm -T --no-deps --entrypoint python scheduler -c '
from pathlib import Path
from weather_pipeline.core.config import load_yaml
from weather_pipeline.storage.s3_storage import build_s3_backend_from_settings
b = build_s3_backend_from_settings(load_yaml(Path("/app/config/settings.yaml")))
print("1" if any(k.endswith("latest.json") for k in b.list_keys("hrrr")) else "")
' 2>/dev/null || true)
      if [[ "$has_latest" == "1" ]]; then
        # The S3 listing above starts a container (~3 s); finalize itself takes ~0.2 s. Re-read the
        # Redis key AFTER the listing: tasks.py sets finalize_dispatched:* (SET NX) before it enqueues
        # finalize, so latest.json is early only if the key is still absent now.
        fin_after=$(docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml exec -T redis redis-cli KEYS "finalize_dispatched:*" 2>/dev/null | tr -d '\r\n' || true)
        if [[ -z "$fin_after" ]]; then
          echo "1 $(date -u +%H:%M:%S) latest.json on S3 with no finalize_dispatched key" > "$EARLY_LATEST_FLAG"
        fi
      fi
    fi
    sleep 3
  done
) &
MONITOR_PID=$!

echo "[smoke] Enqueuing HRRR (layers: temperature_2m [13], precip_1h [12]; hours: f000-f012 = 25 PNGs) via Celery..."
T_START=$(python3 -c 'import time; print(time.time())')

docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm -T \
  -e SMOKE_TIMING_PATH="/app/scratch/timing.json" \
  --entrypoint python scheduler - <<'PY'
import json
import os
import signal
import time
from pathlib import Path
from weather_pipeline.scheduler.runner import SchedulerRunner

def _timeout_handler(signum, frame):
    raise TimeoutError("Smoke test exceeded 30-minute (1800s) timeout")

signal.signal(signal.SIGALRM, _timeout_handler)
signal.alarm(1800)

runner = SchedulerRunner(project_root=Path("/app"), lane="hrrr")  # SCHEDULER_PER_MODEL_STATE=1 in prod compose
hrrr_cfg = runner.models_cfg["hrrr"]
hrrr_cfg["active_layers"] = ["temperature_2m", "precip_1h"]
hrrr_cfg["forecast_hours"] = {"start": 0, "end": 12, "step": 1}
hrrr_cfg.pop("hours_by_cycle", None)

# Find the newest HRRR cycle where ALL f000-f012 .idx files are available on AWS S3 / NOMADS
from datetime import datetime, timezone
from weather_pipeline.scheduler.runner import enumerate_candidate_cycles

run_id = None
for cand_cyc, _ in enumerate_candidate_cycles(hrrr_cfg, datetime.now(timezone.utc), lookback_cycles=6):
    if all(runner._default_idx_available("hrrr", cand_cyc, h) for h in range(0, 13)):
        run_id = cand_cyc
        break
if not run_id:
    raise RuntimeError("No HRRR cycle with complete f000-f012 .idx files found in last 6 cycles")
print(f"Resolved latest complete HRRR cycle (all f000-f012 .idx ready): {run_id}")

t0 = time.perf_counter()
summary = runner.run_once(
    models=["hrrr"], profile="full", mode="full",
    cycles_override={"hrrr": [run_id]}, dry_run=False,
)
total_s = time.perf_counter() - t0
signal.alarm(0)

# Estimate render+loop phase duration from JSONL / summary
timing_out = {
    "total_s": round(total_s, 3),
    "summary": summary,
}
Path(os.environ["SMOKE_TIMING_PATH"]).write_text(json.dumps(timing_out, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
PY

T_END=$(python3 -c 'import time; print(time.time())')

kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
MONITOR_PID=""

echo ""
echo "==================== PROD SMOKE TEST SUMMARY ===================="
SUMMARY_RC=0
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm -T --entrypoint python scheduler - <<'PY' || SUMMARY_RC=$?
import json
import os
import sys
from pathlib import Path
from weather_pipeline.core.config import load_yaml
from weather_pipeline.storage.s3_storage import build_s3_backend_from_settings

cfg_dir = Path(os.environ.get("CONFIG_DIR") or "/app/config")
cfg = load_yaml(cfg_dir / "settings.yaml")
b = build_s3_backend_from_settings(cfg)
client = b._get_client()
keys = b.list_keys("hrrr")

png_sizes = []
gif_sizes = []
mp4_sizes = []
other_keys = []
total_bytes = 0
verify_ok = True

for k in keys:
    try:
        h = client.head_object(Bucket=b.bucket_name, Key=k)
        sz = int(h.get("ContentLength", 0))
    except Exception as exc:
        print(f"VERIFY FAIL on {k}: {exc}")
        verify_ok = False
        sz = 0
    total_bytes += sz
    if k.endswith(".png"):
        png_sizes.append(sz)
    elif k.endswith(".gif"):
        gif_sizes.append(sz)
    elif k.endswith(".mp4"):
        mp4_sizes.append(sz)
    else:
        other_keys.append(k)

expected_pngs = 25
timing_path = Path("/app/scratch/timing.json")
timing_data = json.loads(timing_path.read_text()) if timing_path.exists() else {}
total_s = float(timing_data.get("total_s", 0.0))

def _avg_kb(sizes):
    return (sum(sizes) / len(sizes) / 1024.0) if sizes else 0.0

print(f"PNG expected        : {expected_pngs}")
print(f"PNG uploaded (S3)   : {len(png_sizes)}")
print(f"GIF / MP4 uploaded  : {len(gif_sizes)} GIF / {len(mp4_sizes)} MP4")
print(f"Total S3 objects    : {len(keys)} (total_bytes={total_bytes}, {total_bytes / (1024*1024):.2f} MiB)")
print(f"S3 head_object check: {'PASS' if verify_ok else 'FAIL'}")
print(f"Avg PNG / GIF / MP4 : {_avg_kb(png_sizes):.1f} KiB / {_avg_kb(gif_sizes):.1f} KiB / {_avg_kb(mp4_sizes):.1f} KiB")
if total_s > 0 and png_sizes:
    print(f"Render+loop time    : {total_s:.2f}s ({len(png_sizes) / total_s:.2f} PNG/s end-to-end)")

if len(png_sizes) != expected_pngs or len(gif_sizes) != 2 or len(mp4_sizes) != 2 or not verify_ok:
    print(
        f"FAIL: expected {expected_pngs} PNGs, 2 GIFs, 2 MP4s on S3; "
        f"found {len(png_sizes)} PNGs, {len(gif_sizes)} GIFs, {len(mp4_sizes)} MP4s, verify_ok={verify_ok}"
    )
    sys.exit(1)
PY

RAW_LEFT=$(find "$SCRATCH_TMP/raw" -type f 2>/dev/null | wc -l | tr -d ' ')
OUT_LEFT=$(find "$SCRATCH_TMP/output" -type f ! -path "$SCRATCH_TMP/output/reports/*" 2>/dev/null | wc -l | tr -d ' ')
echo "Local files left    : raw=$RAW_LEFT output=$OUT_LEFT (expect 0; excludes reports/events.jsonl)"

PEAK_KB=$(sort -n "$DISK_LOG" 2>/dev/null | tail -n 1 || echo "0")
python3 - <<PY
t0 = float("$T_START")
t1 = float("$T_END")
dt = max(0.01, t1 - t0)
peak_mb = float("${PEAK_KB:-0}") / 1024.0
print(f"Peak scratch disk   : {peak_mb:.2f} MiB")
print(f"Total wall time     : {dt:.2f}s")
PY

echo "Peak container memory (docker stats) & OOM/SIGKILL check (docker inspect):"
OOM_FOUND=0
for cid in $(docker ps -a -q --filter "name=^/${PROJECT_NAME}"); do
  cname=$(docker inspect -f '{{.Name}}' "$cid" | sed 's#^/##')
  oom=$(docker inspect -f '{{.State.OOMKilled}}' "$cid")
  ec=$(docker inspect -f '{{.State.ExitCode}}' "$cid")
  echo "  inspect $cname: OOMKilled=$oom ExitCode=$ec"
  if [[ "$oom" == "true" || "$ec" == "137" ]]; then
    OOM_FOUND=1
  fi
done

python3 - <<PY
from collections import defaultdict
import re
peaks = defaultdict(float)
try:
    with open("$STATS_LOG") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            name, mem = parts[0], parts[1]
            m = re.match(r"([0-9.]+)([KMG]i?B)", mem)
            if not m:
                continue
            val, unit = float(m.group(1)), m.group(2)
            mult = {"KiB": 1/1024, "KB": 1/1024, "MiB": 1.0, "MB": 1.0, "GiB": 1024.0, "GB": 1024.0}.get(unit, 1.0)
            peaks[name] = max(peaks[name], val * mult)
except FileNotFoundError:
    pass
for k in sorted(peaks):
    print(f"  peak mem {k}: {peaks[k]:.1f} MiB")
PY
echo "================================================================="

EARLY_LATEST=0
if [[ -f "$EARLY_LATEST_FLAG" ]]; then
  EARLY_LATEST=1
  echo "FAIL: latest.json appeared on S3 BEFORE finalize ran! ($(cat "$EARLY_LATEST_FLAG"))"
fi

if [[ $SUMMARY_RC -ne 0 || "$RAW_LEFT" -ne 0 || "$OUT_LEFT" -ne 0 || $OOM_FOUND -ne 0 || $EARLY_LATEST -ne 0 ]]; then
  FAILED=1
  echo "SMOKE TEST RESULT: FAIL"
  exit 1
fi
echo "SMOKE TEST RESULT: PASS"
