# Weather Forecasting Pipeline — Project Architecture & Session Handoff Context

**Branch:** `phase2/rrfs`  
**Remote:** `origin` (`git@github-scm:inx-parth-sunasara/Weather_Forcasting.git`)  
**Last Updated:** 2026-12-14  

> This document captures the complete codebase architecture, end-to-end execution flow, server/AWS sizing guidance, and all engineering changes + test results completed in this session so another developer or AI coding agent (e.g., Claude Code on another machine) can pick up with full context.

---

## 1. Project Overview & End-to-End Flow

`weather-forecasting-pipeline` is a modular, production-oriented weather data ingestion, GRIB2 processing, map rendering, animation encoding, and publishing pipeline.

### High-Level Data Flow

```text
NOAA AWS S3 Open Data (primary) / NOAA NOMADS (fallback)
   │  (HTTP byte-range requests via .idx sidecar files -> ~1 MB slices)
   ▼
[1. Scheduler]  scripts/run_scheduler.py  -->  src/weather_pipeline/scheduler/runner.py
   │  Polls every poll_interval_min (10 min), checks .idx availability,
   │  tracks state in data/state/scheduler_state.json, emits data_available events,
   │  handles cycle superseding, and enqueues prioritized jobs into Redis/Celery.
   ▼
[2. Download Queue (-Q download)]  src/weather_pipeline/queue/tasks.py :: execute_download_hour_job
   │  Downloads required GRIB2 byte-range slices per (model, cycle, hour) into SCRATCH_DIR/raw/.
   │  Checks MIN_FREE_DISK_GB before downloading; records raw_mb + download_s to events.jsonl.
   ▼
[3. Render Queue (-Q render)]  src/weather_pipeline/queue/tasks.py :: execute_hour_batch_job
   │  Decodes GRIB2 once per hour and renders all active layers via latest_runner.run_latest(...)
   │  (Cartopy + Matplotlib + Pillow) -> single/{cycle}/f{hour:03d}.png.
   │  Uploads PNGs to S3 (when STORAGE_BACKEND=s3).
   │  Atomically decrements Redis loop counter (loop_rem:{model}:{cycle}:{layer}) and
   │  finalize counter (finalize_rem:{model}:{cycle}).
   ▼
[4. Loop Queue (-Q loop)]  src/weather_pipeline/queue/tasks.py :: execute_loop_job
   │  Triggered once all hours for a layer finish; builds animated GIF & MP4 (ffmpeg),
   │  writes manifest.json, and uploads to S3.
   ▼
[5. Cycle Finalize (-Q loop)]  src/weather_pipeline/queue/tasks.py :: execute_finalize_cycle_job
   │  Triggered once ALL frames + loops for (model, cycle) finish.
   │  Verifies all expected PNG/GIF/MP4/manifest objects (and S3 sizes),
   │  updates runs.json / runs_index.json (keep_runs=12), updates latest.json LAST,
   │  marks cycle complete in scheduler_state.json, and cleans up local raw GRIBs.
```

---

## 2. Configured Weather Models (`config/models.yaml` & `config/settings.yaml`)

`scheduler.models` in `config/settings.yaml` defines 5 models:

| Model ID | Name | Resolution | Active Layers | Forecast Hours | Cycles/Day |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `gfs` | GFS 0.25° | `0.25deg` | 51 | `0–384` (step 3h) | 4 (`00, 06, 12, 18Z`) |
| `hrrr` | HRRR 3km | `3km` | 28 | `0–18` (step 1h; extended `00/06/12/18Z` up to `f048`) | 24 (hourly) |
| `rrfs` | RRFS 3km | `3km` | 33 | `0–18` (step 1h) | 8 (every 3h) |
| `hafsa` | HAFS-A 0.02° | `0.02deg` | 9 | `0–126` (step 3h) | 4 (per active storm) |
| `hafsb` | HAFS-B 0.02° | `0.02deg` | 9 | `0–126` (step 3h) | 4 (per active storm) |

---

## 3. Repository Structure & Key Files

- **`config/`**: Declarative YAML configuration (`models.yaml`, `settings.yaml`, `layers.yaml`, `colortables.yaml`, `regions.yaml`, `branding.yaml`, `layer_catalog.yaml`, `palette_sources.yaml`).
- **`src/weather_pipeline/`**:
  - `core/`: Config loading (`config.py`), logging, constants.
  - `sources/`: `aws_s3.py`, `noaa_nomads.py`, `fallback.py`, `hafs_adapter.py`.
  - `ingestion/`: `download_manager.py`, `.idx` sidecar parsers.
  - `processing/`: GRIB2 readers (`cfgrib` / `pygrib` / `libeccodes`), unit conversion, derived fields.
  - `visualization/`: Cartopy projections, `fast_renderer.py`, `map_renderer.py`, `contour_overlay.py`, per-layer renderers.
  - `pipeline/`: `latest_runner.py` (core render/GIF/MP4/manifest orchestrator — **do not break its behaviour**).
  - `queue/`:
    - `celery_app.py`: Celery app, queues (`download`, `render`, `loop`), Redis priority broker options, retry/time-limit settings (`worker_max_tasks_per_child=50`, `worker_prefetch_multiplier=1`).
    - `job_queue.py`: `JobSpec`, `model_queue_priority()`, `LocalJobQueue` (priority heap + Thread/Process pool), `RedisRQQueue`, `CeleryQueue`.
    - `tasks.py`: Picklable job functions (`execute_download_hour_job`, `execute_hour_batch_job`, `execute_frame_job`, `execute_loop_job`, `execute_finalize_cycle_job`), atomic loop/finalize counters, superseded-cycle guards, append-only event emission.
  - `scheduler/`:
    - `runner.py`: `SchedulerRunner` (`run_once`, `run_loop`, `_run_once_via_queue`), cycle enumeration, safe superseding logic.
    - `state.py`: `SchedulerStateStore` (atomic JSON state in `data/state/scheduler_state.json`), `write_heartbeat`, `JsonLineLogger`.
    - `events.py`: Append-only `events.jsonl` writer (`flock`-guarded) and log crash/retry scanner (`SIGKILL`, `WorkerLostError`, Celery retries).
  - `storage/`: `local_storage.py`, `s3_storage.py`, `archive.py`.
- **`scripts/`**:
  - `run_scheduler.py`: Autonomous scheduler entrypoint (`--once` / `--loop`).
  - `run_latest.py`: Direct pipeline CLI.
  - `local_run.sh`: Local Docker Compose runner (`start | status | report | stop`) using `docker-compose.prod.yml` with `STORAGE_BACKEND=local`.
  - `check_config.py`, `healthcheck.py`, `build_report.py`, `demo_report.py`, `run_status.py`, `run_cleanup.py`, `apply_s3_lifecycle.py`.
- **`docker-compose.prod.yml`**: Production stack (`redis`, `scheduler`, `download-worker`, `render-worker`).
- **`docker-compose.yml`**: Local dev stack (includes MinIO, nginx viewer, flower).
- **`Dockerfile`**: Python 3.11-slim + `libeccodes-dev`, `libgeos-dev`, `libproj-dev`, `ffmpeg`, baked Natural Earth Cartopy shapefiles.

---

## 4. Server Configuration & Cloud Architecture Discussion Summary

### Workload Characteristics
- **No GPU required.** Workload is pure **CPU + RAM + local NVMe Disk I/O + Network**.
- Each `render-worker` child process decoding 3 km GRIB2 + Cartopy/Matplotlib + `ffmpeg` peaks at ~700 MB–1.2 GB RAM.
- Heavy cycle overlap occurs at `00Z`, `06Z`, `12Z`, `18Z` when GFS (51 layers, 384h), hourly HRRR, RRFS, and HAFS arrive together.

### Sizing Tiers (All 4+ Models + Scheduler)
- **Minimum:** **4 vCPU / 8 GB RAM / 60–80 GB NVMe SSD / 1 Gbps** (`CELERY_CONCURRENCY=2–3`). Matches baseline comment in `docker-compose.prod.yml`; will queue during `00Z`/`12Z` bursts.
  - Note: An EC2 `t3a.large` (2 vCPU, burstable) is **far too small** for this workload.
- **Recommended:** **8 vCPU / 16 GB RAM / 120–150 GB NVMe SSD / 1–2.5 Gbps** (`download`: 3–4, `render`: 5–6, `RENDER_WORKER_MEM_LIMIT=10240m`). Smooth production operation across all models.
- **Best:** **16 vCPU / 32 GB RAM / 250+ GB NVMe SSD / 2.5–10 Gbps** (`download`: 4–6, `render`: 10–12 or split `render` and `loop` across dedicated workers/nodes).

### IONOS vs. AWS EC2
- The same Docker Compose setup (`docker-compose.prod.yml`) runs on both IONOS and AWS EC2.
- **IONOS** is currently the client's choice for expected lower cost — verify whether vCPUs are dedicated vs. shared and which data center, and benchmark for a few days.
- **AWS EC2** (`c7i.2xlarge` or `c7id.2xlarge` with built-in NVMe in **`us-east-1`**) + **Amazon S3** + **Amazon CloudFront** is the recommended AWS option because NOAA Open Data S3 buckets are in `us-east-1` (low latency, no cross-region transfer fees, IAM role auth instead of static keys).
- **Avoid AWS Lambda** (15-min timeout, `/tmp`/RAM limits for 3 km GRIB2 + Cartopy + `ffmpeg`, and `scheduler` is a stateful loop).

---

## 5. Work Completed in This Session (`phase2/rrfs`)

Two local commits were created on `phase2/rrfs` (and pushed to `origin/phase2/rrfs`):

1. **`b937c96` — `feat(queue): real priority scheduling for HRRR over GFS in Celery/Redis and LocalJobQueue`**
   - Added `model_queue_priority()` (`hrrr=0`, `rrfs/hafsa/hafsb=3`, `gfs=9`, default `6`) and `JobSpec.priority` in `src/weather_pipeline/queue/job_queue.py`.
   - Configured `celery_app.conf` in `src/weather_pipeline/queue/celery_app.py` with `broker_transport_options={"priority_steps": [0, 3, 6, 9], "queue_order_strategy": "priority"}` and `task_default_priority=5`.
   - Updated `CeleryQueue.enqueue()` to forward `priority` to `send_task(...)` (guarded for minimal test mocks) and correctly route `download` / `batch` task names.
   - Updated `LocalJobQueue` to dispatch pending jobs via a `threading.RLock()`-guarded min-heap `(priority, seq, ...)` so an `hrrr` job added while `gfs` jobs are queued runs next as soon as an active worker finishes.

2. **`f523c0d` — `feat(scheduler,report): safe cycle superseding, append-only events.jsonl, and log kill/retry counts`**
   - **Safe Superseding (`state.py`, `runner.py`, `tasks.py`):**
     - Added `SchedulerStateStore.is_cycle_actively_progressing()`, `mark_cycle_superseded()`, and `is_cycle_superseded()`.
     - `SchedulerRunner` no longer drops an older cycle that is actively progressing (default `supersede_stale_minutes=60.0`, automatically `>= 120.0` min for extended `>18h` cycles like HRRR `f048`).
     - When an unstarted/stalled cycle *is* superseded, `runner.py` sets `superseded:{model}:{cycle}` in Redis (24h TTL) and `scheduler_state.json`.
     - `execute_download_hour_job`, `execute_hour_batch_job`, `execute_frame_job`, `execute_loop_job`, `execute_finalize_cycle_job`, and `_tick_cycle_finalize` all check `_is_cycle_superseded()` and exit cleanly (`status="SUPERSEDED"`) without downloading, rendering, updating `latest.json`, or breaking finalize.
   - **Append-Only Event Reporting (`events.py`, `runner.py`, `tasks.py`):**
     - Added `src/weather_pipeline/scheduler/events.py` with `fcntl.flock`-protected `append_event()` writing to `<scratch_dir>/output/reports/events.jsonl` (`data/output/reports/events.jsonl`).
     - Records `data_available`, `job_start`, `job_end` (`download_s`, `decode_s`, `draw_s`, `encode_s`, `raw_mb`, `png_count`/`png_mb`, `gif_count`/`gif_mb`, `mp4_count`/`mp4_mb`), and `failure` events as they happen so post-cycle raw/local cleanup cannot erase metrics.
   - **Crash/Retry Log Counting & `local_run.sh stop` Logs (`events.py`, `scripts/local_run.sh`):**
     - Added `scan_logs_for_kills_and_retries()` counting `SIGKILL` / signal 9 / exitcode 137, `WorkerLostError` / premature exit, and Celery task retries across log files.
     - Updated `scripts/local_run.sh report` to print the append-only event summary and worker kill/retry counts.
     - Updated `scripts/local_run.sh stop` to save full `docker compose logs --no-color` to `data/output/reports/service_logs_<timestamp>.log` before stopping containers.
   - **Unit Tests (`tests/unit/test_priority_supersede_report.py`):**
     - 5 new unit tests covering real priority (`LocalJobQueue` + `CeleryQueue`/config), HRRR `f048` active-progress protection, superseded Redis job/finalize safety, and append-only event + log kill/retry reporting.

---

## 6. Test Status & What Is NOT PROVEN Yet

### Observed Test Results
- `PYTHONPATH=.venv/lib/python3.9/site-packages:src python3 -m pytest tests/unit/test_priority_supersede_report.py -v`: **5 passed**.
- `PYTHONPATH=.venv/lib/python3.9/site-packages:src python3 -m pytest tests/ -q --tb=short`: **134 passed, 2 failed, 0 skipped**.
  - The 2 failures (`test_parity_and_windows.py::test_verify_projection_and_overlays_passes` and `test_separate_pools.py::test_separate_pools_scheduling_no_dupes_and_failure_isolation`) both failed with `PermissionError: [Errno 1] Operation not permitted: '/Users/inx-user2/.local/share/cartopy/shapefiles/natural_earth/physical/ne_10m_lakes.shp'` due to the execution sandbox blocking `~/.local/share/cartopy` on that machine.
- `bash -n scripts/local_run.sh`: **passed**.

### NOT PROVEN Yet (Must Verify on Target Machine / Docker)
1. **Live Celery + Redis Priority Popping:** `celery`, `kombu`, and `redis` were not installed in the host Python environment and no Docker workers were started. Verify with real Redis + Celery workers that `hrrr` (`priority=0`) jumps ahead of queued `gfs` (`priority=9`) tasks in Redis.
2. **Live `local_run.sh stop` / `report` Docker Execution:** `scripts/local_run.sh` needs a live `./scripts/local_run.sh start` -> `./scripts/local_run.sh report` -> `./scripts/local_run.sh stop` smoke check to confirm `service_logs_*.log` and `events.jsonl` populate end-to-end inside Docker.
3. **Cartopy Overlay Tests Outside Sandbox:** Re-run `pytest` on your laptop/server without sandbox restrictions to confirm all 136 tests pass.

---

## 7. Quick Start on Your Laptop (for Next Developer / Agent)

```bash
git checkout phase2/rrfs
git pull origin phase2/rrfs

# Run full unit test suite
python -m pytest tests/ -q

# Optional: verify Docker stack locally
./scripts/local_run.sh start
./scripts/local_run.sh status
./scripts/local_run.sh report
./scripts/local_run.sh stop
```
