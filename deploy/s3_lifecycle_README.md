# S3 Lifecycle Policy Notes (`deploy/s3_lifecycle.json`)

## How 12-Run Retention Works on S3
S3 lifecycle rules only expire objects by age (days) or object tags, not by "newest 12 runs per model".
Because GFS (4x/day -> 12 runs = 3 days), HRRR (24x/day -> 12 runs = 12 hours), and RRFS (8x/day -> 12 runs = 1.5 days) have different cadences, the pipeline manages run-count retention in `runs_index.json`:

1. **`runs_index.json` (count-based, newest 12):**
   - Maintained per model (and per HAFS storm, e.g. `hafsa/05s/runs_index.json`).
   - Keeps the newest `S3_KEEP_RUNS` (default `12`) complete cycles sorted newest-first.
   - The cycle referenced by `latest.json` is **always** protected and never dropped or tagged.

2. **`S3_EXPIRE_MODE` (`none` vs `tag`):**
   - `S3_EXPIRE_MODE=none` (default): Older runs (> 12) are dropped from `runs_index.json` only. Nothing is tagged or deleted on S3.
   - `S3_EXPIRE_MODE=tag`: Older runs (> 12, excluding `latest.json`'s run) have all their S3 objects tagged `expired=true`. The application **never** calls `DeleteObject` on published runs.

3. **DevOps Lifecycle Rule (`expire-tagged-old-runs`):**
   - `deploy/s3_lifecycle.json` includes `Filter: {"Tag": {"Key": "expired", "Value": "true"}}` with `Expiration: {"Days": 1}`.
   - Once DevOps applies this policy to the production S3 bucket (and confirms whether bucket versioning is enabled so noncurrent versions are also expired if needed), set `S3_EXPIRE_MODE=tag` in `.env`.

## Applying Manually (DevOps Only)
```bash
aws s3api put-bucket-lifecycle-configuration \
  --bucket <YOUR_PROD_BUCKET> \
  --lifecycle-configuration file://deploy/s3_lifecycle.json
```
