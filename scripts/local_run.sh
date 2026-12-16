#!/usr/bin/env bash
set -euo pipefail

# Local Docker runner using docker-compose.prod.yml with STORAGE_BACKEND=local
# Usage: ./scripts/local_run.sh {start|status|report|stop}
# Starts the full per-lane stack: 4 schedulers (hrrr, gfs, rrfs, hafs) + download-worker, worker-fast,
# render-bulk, loop-bulk. Container limits total 3.5 vCPU / 13 GiB, so Docker needs >= 14 GB RAM
# (not possible on an 8 GB Mac: benchmark on the m5a.xlarge server instead).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

COMPOSE_FILE="docker-compose.prod.yml"
REPORTS_DIR="$REPO_ROOT/data/output/reports"
STATS_LOG="$REPORTS_DIR/docker_stats.log"
DISK_LOG="$REPORTS_DIR/disk_usage.log"
SAMPLER_PID_FILE="$REPO_ROOT/data/state/stats_sampler.pid"
CAFFEINATE_PID_FILE="$REPO_ROOT/data/state/caffeinate.pid"

export STORAGE_BACKEND="local"
export QUEUE_BACKEND="celery"
export SCRATCH_DIR="$REPO_ROOT/data"
# Worker concurrency/CPU/memory come from the per-lane values in docker-compose.prod.yml (.env overrides).
export MIN_FREE_DISK_GB="8.0"
export RAW_MAX_AGE_HOURS="48"
export S3_BUCKET="unused-local"
export S3_PREFIX="weather-output"
export AWS_REGION="us-east-1"
export AWS_ENDPOINT_URL=""
export AWS_ACCESS_KEY_ID=""
export AWS_SECRET_ACCESS_KEY=""
export PUBLIC_BASE_URL=""
export S3_EXPIRE_MODE="none"
export TZ="UTC"
export LOG_LEVEL="INFO"

cmd="${1:-}"
if [[ -z "$cmd" ]]; then
  echo "Usage: $0 {start|status|report|stop}"
  exit 2
fi

_dc() {
  docker compose -f "$COMPOSE_FILE" "$@"
}

_start_samplers() {
  mkdir -p "$REPORTS_DIR" "$REPO_ROOT/data/state"
  if [[ -f "$SAMPLER_PID_FILE" ]] && kill -0 "$(cat "$SAMPLER_PID_FILE")" 2>/dev/null; then
    return 0
  fi
  (
    while true; do
      ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
      docker stats --no-stream --format "${ts} {{.Name}} {{.CPUPerc}} {{.MemUsage}}" 2>/dev/null \
        | grep "weather-forecasting-pipeline" >> "$STATS_LOG" || true
      avail_kb=$(df -k "$REPO_ROOT" | awk 'NR==2 {print $4}')
      used_data_kb=$(du -sk "$REPO_ROOT/data" 2>/dev/null | awk '{print $1}' || echo "0")
      echo "${ts} avail_kb=${avail_kb:-0} data_kb=${used_data_kb:-0}" >> "$DISK_LOG" || true
      sleep 10
    done
  ) >/dev/null 2>&1 &
  echo $! > "$SAMPLER_PID_FILE"

  if command -v caffeinate >/dev/null 2>&1; then
    if [[ ! -f "$CAFFEINATE_PID_FILE" ]] || ! kill -0 "$(cat "$CAFFEINATE_PID_FILE")" 2>/dev/null; then
      caffeinate -dimsu >/dev/null 2>&1 &
      echo $! > "$CAFFEINATE_PID_FILE"
    fi
  fi
}

_stop_samplers() {
  for pf in "$SAMPLER_PID_FILE" "$CAFFEINATE_PID_FILE"; do
    if [[ -f "$pf" ]]; then
      pid=$(cat "$pf" 2>/dev/null || true)
      if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
      fi
      rm -f "$pf"
    fi
  done
}

case "$cmd" in
  start)
    echo "[local_run] Building containers ($COMPOSE_FILE)..."
    _dc build
    echo "[local_run] Starting redis and clearing old queue + scheduler state..."
    _dc up -d redis
    sleep 2
    _dc exec -T redis redis-cli FLUSHDB >/dev/null || true
    mkdir -p "$REPO_ROOT/data/state" "$REPO_ROOT/data/raw" "$REPO_ROOT/data/output" "$REPO_ROOT/data/archive" "$REPORTS_DIR"
    rm -f "$REPO_ROOT"/data/state/scheduler_state*.json "$REPO_ROOT"/data/state/heartbeat*.json
    echo "[local_run] Starting workers (download, worker-fast, render-bulk, loop-bulk) and per-model schedulers..."
    _dc up -d download-worker worker-fast render-bulk loop-bulk scheduler-hrrr scheduler-gfs scheduler-rrfs scheduler-hafs
    _start_samplers
    echo "[local_run] Started. Run '$0 status' to monitor, '$0 report' for metrics, '$0 stop' to stop."
    ;;

  status)
    echo "==================== LOCAL RUN STATUS ===================="
    df -h "$REPO_ROOT" | awk 'NR==1 || NR==2 {print}'
    echo "--- Redis Queues ---"
    for q in download render_fast loop_fast render_bulk loop_bulk; do
      qlen=$(_dc exec -T redis redis-cli LLEN "$q" 2>/dev/null | tr -d '\r' || echo "?")
      echo "  queue[$q]: $qlen"
    done
    echo "--- Per-Model Cycle Progress ---"
    python3 - <<'PY'
import json
from pathlib import Path

def _load_state(state_dir):
    """Merge legacy scheduler_state.json and per-lane scheduler_state.<lane>.json files."""
    merged = {}
    for sp in sorted(state_dir.glob("scheduler_state*.json")):
        try:
            part = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for key, val in part.items():
            if isinstance(val, dict):
                merged.setdefault(key, {}).update(val)
    return merged

root = Path(".")
out_root = root / "data" / "output"
data = _load_state(root / "data" / "state")
if not data:
    print("  (no scheduler_state*.json yet)")
else:
    for model, cycles in sorted((data.get("models") or {}).items()):
        if not isinstance(cycles, dict):
            continue
        for cid, hours_map in sorted(cycles.items()):
            if not isinstance(hours_map, dict):
                continue
            total = 0
            pub = 0
            fail = 0
            pend = 0
            for hkey, lmap in hours_map.items():
                if not isinstance(lmap, dict):
                    continue
                for lid, ent in lmap.items():
                    total += 1
                    st = ent.get("status")
                    if st == "published":
                        pub += 1
                    elif st == "failed":
                        fail += 1
                    elif st != "skipped":
                        pend += 1
            pngs = len(list((out_root / model).glob(f"*/*/single/{cid}/*.png")))
            gifs = len(list((out_root / model).glob(f"*/*/gif/{cid}/*.gif")))
            mp4s = len(list((out_root / model).glob(f"*/*/video/{cid}/*.mp4")))
            print(f"  {model:12s} {cid}: tasks={pub}/{total} (failed={fail}, pending={pend}) | files: PNG={pngs} GIF={gifs} MP4={mp4s}")
PY
    echo "=========================================================="
    ;;

  report)
    mkdir -p "$REPORTS_DIR"
    TS_TAG=$(date -u +"%Y%m%d_%H%M%SZ")
    OUT_TXT="$REPORTS_DIR/report_${TS_TAG}.txt"
    python3 - <<PY | tee "$OUT_TXT"
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path

root = Path(".")
out_root = root / "data" / "output"
raw_root = root / "data" / "raw"
stats_log = Path("$STATS_LOG")
disk_log = Path("$DISK_LOG")

print("==================== LOCAL RUN REPORT ====================")
# 1. Per model & cycle file sizes + timings from scheduler_state & manifests
def _load_state(state_dir):
    merged = {}
    for sp in sorted(state_dir.glob("scheduler_state*.json")):
        try:
            part = json.loads(sp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for key, val in part.items():
            if isinstance(val, dict):
                merged.setdefault(key, {}).update(val)
    return merged

state = _load_state(root / "data" / "state")
for model, cycles in sorted((state.get("models") or {}).items()):
    if not isinstance(cycles, dict):
        continue
    for cid, hours_map in sorted(cycles.items()):
        if not isinstance(hours_map, dict):
            continue
        times = []
        for hkey, lmap in hours_map.items():
            if not isinstance(lmap, dict):
                continue
            for lid, ent in lmap.items():
                if ent.get("updated_at"):
                    times.append(ent["updated_at"])
        t_start = min(times) if times else "n/a"
        t_end = max(times) if times else "n/a"
        pngs = list((out_root / model).glob(f"*/*/single/{cid}/*.png"))
        gifs = list((out_root / model).glob(f"*/*/gif/{cid}/*.gif"))
        mp4s = list((out_root / model).glob(f"*/*/video/{cid}/*.mp4"))
        date_s, cyc_z = (cid.split("_", 1) + [""])[:2]
        hh_s = cyc_z.rstrip("zZ").zfill(2)
        raw_dir = raw_root / model / date_s / hh_s
        raw_files = list(raw_dir.rglob("*")) if raw_dir.is_dir() else []
        mb = lambda files: sum(f.stat().st_size for f in files if f.is_file()) / (1024 * 1024)
        # Aggregate manifest timings if present
        dl_s = ren_s = gif_s = 0.0
        for mpath in (out_root / model).glob(f"*/*/single/{cid}/manifest.json"):
            try:
                m = json.loads(mpath.read_text(encoding="utf-8"))
                t = (m.get("summary") or m).get("timing") or {}
                dl_s += float(t.get("dl_s", 0.0))
                ren_s += float(t.get("render_s", 0.0))
                gif_s += float(t.get("gif_s", 0.0))
            except Exception:
                pass
        png_rate = (len(pngs) / ren_s) if ren_s > 0 else 0.0
        print(
            f"[{model} {cid}] start={t_start} end={t_end} | "
            f"PNG={len(pngs)} ({mb(pngs):.1f} MB) GIF={len(gifs)} ({mb(gifs):.1f} MB) "
            f"MP4={len(mp4s)} ({mb(mp4s):.1f} MB) raw={mb(raw_files):.1f} MB | "
            f"dl={dl_s:.1f}s render={ren_s:.1f}s gif={gif_s:.1f}s ({png_rate:.2f} PNG/s)"
        )

# 2. Peak memory, peak CPU, and OOM kills per container
peak_mem = defaultdict(float)
peak_cpu = defaultdict(float)
if stats_log.exists():
    for line in stats_log.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        name, cpu_s, mem_s = parts[1], parts[2].rstrip("%"), parts[3]
        try:
            peak_cpu[name] = max(peak_cpu[name], float(cpu_s))
        except ValueError:
            pass
        m = re.match(r"([0-9.]+)([KMG]i?B)", mem_s)
        if m:
            val, unit = float(m.group(1)), m.group(2)
            mult = {"KiB": 1/1024, "KB": 1/1024, "MiB": 1.0, "MB": 1.0, "GiB": 1024.0, "GB": 1024.0}.get(unit, 1.0)
            peak_mem[name] = max(peak_mem[name], val * mult)

print("--- Container Peaks & OOM Check ---")
cids = subprocess.check_output(["docker", "ps", "-a", "-q", "--filter", "name=weather-forecasting-pipeline"], text=True).split()
for cid in cids:
    info = subprocess.check_output(["docker", "inspect", "-f", "{{.Name}} {{.State.OOMKilled}} {{.State.ExitCode}}", cid], text=True).strip()
    cname = info.split()[0].lstrip("/")
    print(f"  {info} | peak_mem={peak_mem.get(cname, 0.0):.1f} MiB | peak_cpu={peak_cpu.get(cname, 0.0):.1f}%")

if disk_log.exists():
    max_data_kb = 0
    for line in disk_log.read_text(encoding="utf-8").splitlines():
        m = re.search(r"data_kb=(\d+)", line)
        if m:
            max_data_kb = max(max_data_kb, int(m.group(1)))
    print(f"Peak ./data disk usage: {max_data_kb / 1024.0:.1f} MiB")

# 3. Append-only events.jsonl summary + worker kill / task retry counts from logs
import sys as _sys
if str(root / "src") not in _sys.path:
    _sys.path.insert(0, str(root / "src"))
from weather_pipeline.scheduler.events import format_events_report, summarize_events_and_logs

reports_dir = out_root / "reports"
events_path = reports_dir / "events.jsonl"
log_files = sorted(reports_dir.glob("*.log")) + sorted((root / "logs").glob("*.log"))
# Also include live docker compose logs if containers are present
live_log = reports_dir / "_live_compose_snapshot.log"
try:
    raw_logs = subprocess.check_output(
        ["docker", "compose", "-f", "$COMPOSE_FILE", "logs", "--no-color"],
        text=True, stderr=subprocess.STDOUT, timeout=15,
    )
    live_log.write_text(raw_logs, encoding="utf-8")
    log_files.append(live_log)
except Exception:
    pass
ev_summary = summarize_events_and_logs(events_path, log_files)
print(format_events_report(ev_summary))
if live_log.exists():
    live_log.unlink(missing_ok=True)
print("==========================================================")
PY
    echo "[local_run] Saved report to $OUT_TXT"
    ;;

  stop)
    echo "[local_run] Saving full service logs to $REPORTS_DIR..."
    mkdir -p "$REPORTS_DIR"
    TS_TAG=$(date -u +"%Y%m%d_%H%M%SZ")
    SERVICE_LOG="$REPORTS_DIR/service_logs_${TS_TAG}.log"
    _dc logs --no-color > "$SERVICE_LOG" 2>&1 || true
    echo "[local_run] Saved service logs to $SERVICE_LOG"
    echo "[local_run] Stopping services (never down -v, never deleting data)..."
    _stop_samplers
    _dc stop
    echo "[local_run] Stopped."
    ;;

  *)
    echo "Unknown command: $cmd (expected: start|status|report|stop)"
    exit 2
    ;;
esac
