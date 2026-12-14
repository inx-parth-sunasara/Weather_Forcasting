#!/usr/bin/env bash
set -euo pipefail

# Production Compose + MinIO smoke test (safe: uses temp SCRATCH_DIR and isolated project/volumes).
# Never touches existing ./data/ or existing Docker volumes.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PROJECT_NAME="wx_smoke_$(date +%s)_$$"
SCRATCH_TMP="$(mktemp -d /tmp/spartan_prod_smoke.XXXXXX)"
STATS_LOG="$SCRATCH_TMP/docker_stats.log"
DISK_LOG="$SCRATCH_TMP/scratch_disk.log"
MONITOR_PID=""

cleanup() {
  if [[ -n "$MONITOR_PID" ]]; then
    kill "$MONITOR_PID" 2>/dev/null || true
    wait "$MONITOR_PID" 2>/dev/null || true
  fi
  echo "[smoke] Tearing down isolated project $PROJECT_NAME and test volumes..."
  SCRATCH_DIR="$SCRATCH_TMP" docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml down -v --remove-orphans >/dev/null 2>&1 || true
  docker compose -p "$PROJECT_NAME" -f docker-compose.yml down -v --remove-orphans >/dev/null 2>&1 || true
  rm -rf "$SCRATCH_TMP"
}
trap cleanup EXIT

export SCRATCH_DIR="$SCRATCH_TMP"
export STORAGE_BACKEND="s3"
export S3_BUCKET="weather-local"
export S3_PREFIX="smoke-test"
export AWS_REGION="us-east-1"
export AWS_ENDPOINT_URL="http://minio:9000"
export AWS_ACCESS_KEY_ID="minioadmin"
export AWS_SECRET_ACCESS_KEY="minioadmin"
export S3_EXPIRE_MODE="tag"
export S3_KEEP_RUNS="12"
export RAW_MAX_AGE_HOURS="48"
export MIN_FREE_DISK_GB="1.0"
export CELERY_CONCURRENCY="3"

echo "[smoke] Project: $PROJECT_NAME | Temp SCRATCH_DIR: $SCRATCH_TMP"
echo "[smoke] Starting MinIO (from docker-compose.yml) and prod Redis/workers (from docker-compose.prod.yml)..."

docker compose -p "$PROJECT_NAME" -f docker-compose.yml up -d minio minio-init
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml up -d redis download-worker render-worker

echo "[smoke] Running scripts/check_config.py..."
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm --entrypoint python scheduler scripts/check_config.py

# Background sampler for docker stats + peak scratch disk
(
  while true; do
    docker stats --no-stream --format "{{.Name}} {{.MemUsage}}" 2>/dev/null \
      | grep "^${PROJECT_NAME}" >> "$STATS_LOG" || true
    du -sk "$SCRATCH_TMP" 2>/dev/null | awk '{print $1}' >> "$DISK_LOG" || true
    sleep 2
  done
) &
MONITOR_PID=$!

echo "[smoke] Running small HRRR run (2 layers x 3 hours = 6 PNGs + GIF/MP4)..."
T_START=$(python3 -c 'import time; print(time.time())')
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm \
  --entrypoint python scheduler scripts/run_latest.py \
  --models hrrr \
  --layers temp_2m,precip_mslp \
  --hours 0,1,2 \
  --mode full \
  --profile full \
  --workers 3
T_END=$(python3 -c 'import time; print(time.time())')

kill "$MONITOR_PID" 2>/dev/null || true
wait "$MONITOR_PID" 2>/dev/null || true
MONITOR_PID=""

echo ""
echo "==================== PROD SMOKE TEST SUMMARY ===================="
docker compose -p "$PROJECT_NAME" -f docker-compose.prod.yml run --rm --entrypoint python scheduler - <<'PY'
import os, json
from weather_pipeline.core.config import load_yaml
from weather_pipeline.storage.s3_storage import build_s3_backend_from_settings

cfg = load_yaml(os.environ.get("CONFIG_DIR") and __import__("pathlib").Path(os.environ["CONFIG_DIR"]) or __import__("pathlib").Path("/app/config/settings.yaml"))
b = build_s3_backend_from_settings(cfg)
client = b._get_client()
keys = b.list_keys("hrrr")
total_bytes = 0
for k in keys:
    h = client.head_object(Bucket=b.bucket_name, Key=k)
    total_bytes += int(h.get("ContentLength", 0))
png_keys = [k for k in keys if k.endswith(".png")]
print(f"S3 objects uploaded : {len(keys)} (PNGs={len(png_keys)})")
print(f"S3 total bytes      : {total_bytes} ({total_bytes / (1024*1024):.2f} MiB)")
PY

RAW_LEFT=$(find "$SCRATCH_TMP/raw" -type f 2>/dev/null | wc -l | tr -d ' ')
OUT_LEFT=$(find "$SCRATCH_TMP/output" -type f 2>/dev/null | wc -l | tr -d ' ')
echo "Local files left    : raw=$RAW_LEFT output=$OUT_LEFT (expect 0)"

PEAK_KB=$(sort -n "$DISK_LOG" 2>/dev/null | tail -n 1 || echo "0")
python3 - <<PY
t0 = float("$T_START")
t1 = float("$T_END")
dt = max(0.01, t1 - t0)
peak_mb = float("${PEAK_KB:-0}") / 1024.0
print(f"Peak scratch disk   : {peak_mb:.2f} MiB")
print(f"Elapsed / PNG/s     : {dt:.2f}s | {6.0 / dt:.2f} PNG/s (6 PNGs)")
PY

echo "Peak container memory (from docker stats):"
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
    print(f"  {k}: {peaks[k]:.1f} MiB")
PY
echo "================================================================="
