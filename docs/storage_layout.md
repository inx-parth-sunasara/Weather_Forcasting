# Storage Layout & Retention Policy

## Local Directories
- `data/raw/` — Downloaded GRIB2 slices and `.idx` caches (`<model>/<YYYYMMDD>/<HHz>/`). Ignored in git. Cleaned automatically based on `retention.raw_grib_keep_hours` (`6h` in `config/models.yaml`).
- `data/output/` — Published production artifacts (`--mode full`). Ignored in git. The relative path under `data/output/` mirrors the S3 object key layout 1:1.
- `data/review/` — Scratch verification renders (`--mode verify`). Ignored in git. Never published to S3 or `latest.json`.

## Published Key Layout (`data/output/` == S3 `<prefix>/`)
```text
<model>/<layer>/<region>/single/<run_id>/fNNN.png
<model>/<layer>/<region>/single/<run_id>/manifest.json
<model>/<layer>/<region>/single/latest.json
<model>/<layer>/<region>/single/runs.json
<model>/<layer>/<region>/gif/<run_id>/animation.gif   (when GIFs enabled)
<model>/<layer>/<region>/gif/latest.json
<model>/<layer>/<region>/gif/runs.json
```

## S3 Publish Order & Cache-Control
1. **Frames & animations** (`*.png`, `*.gif`, `*.mp4`) — uploaded first (`Cache-Control: public, max-age=31536000, immutable`).
2. **Run manifest** (`manifest.json`) — uploaded after all frames succeed (`Cache-Control: public, max-age=31536000, immutable`).
3. **Pointers & indices** (`latest.json`, `runs.json`) — uploaded last (`Cache-Control: public, max-age=60`).

## Optional Raw GRIB Pre-Stage
When `storage.raw_stage.enabled` is `true`, downloaded GRIB2 slices are staged to:
```text
s3://<bucket>/<raw_stage.prefix>/<model>/<run_id>/<filename>.grib2
```

## Scheduler Flow & S3 Lifecycle Rule
- **Scheduler (`scripts/run_scheduler.py`):** Polls every `poll_interval_min` (`10m`), checks `cycles_lookback` (`2`) cycles from `config/models.yaml` after `availability_offset_min` (`GFS 210m`, `HRRR 45m`, `HAFS 210m`), downloads/renders each newly arrived hour via `latest_runner`, builds GIF/MP4 loops once a cycle is complete, and advances `latest.json` only on complete cycles.
- **Local retention:** `prune_local_cycles` keeps `scheduler.retention_cycles` (`4`) local cycles per model and never deletes the cycle referenced by `latest.json`.
- **S3 retention (`deploy/s3_lifecycle.json` via `scripts/apply_s3_lifecycle.py`):**
  - `archive/`: transition to `STANDARD_IA` at 30 days and `GLACIER_IR` at 90 days with **no expiry** (client decides).
  - `raw/`: expire after 2 days (`48h`).
  - Incomplete multipart uploads: abort after 1 day.
