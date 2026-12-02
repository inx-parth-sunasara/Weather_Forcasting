# Storage Layout & Retention Policy

## Local Directories
- `data/raw/` — Downloaded GRIB2 slices and `.idx` caches (`<model>/<YYYYMMDD>/<HHz>/`). Ignored in git. Cleaned automatically based on `retention.raw_grib_keep_hours` (`6h` in `config/models.yaml`) and `storage.raw_retention_hours` (`48h` in `config/settings.yaml`).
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
