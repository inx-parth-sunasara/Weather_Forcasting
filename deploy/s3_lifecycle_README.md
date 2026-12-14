# S3 Lifecycle Policy Notes (`deploy/s3_lifecycle.json`)

> **WARNING FOR DEVOPS:** `aws s3api put-bucket-lifecycle-configuration` **REPLACES ALL** existing lifecycle rules on the S3 bucket!
> Do **NOT** run `put-bucket-lifecycle-configuration --lifecycle-configuration file://deploy/s3_lifecycle.json` blindly on an existing bucket.
> Instead, fetch existing rules first (`aws s3api get-bucket-lifecycle-configuration --bucket <YOUR_PROD_BUCKET>`), **merge** the rules below into your existing configuration, and then apply the merged JSON.

## Rules in `deploy/s3_lifecycle.json`
1. **`expire-tagged-old-runs`** (`Status: Enabled`)
   - **Filter:** `{"Tag": {"Key": "expired", "Value": "true"}}`
   - **Action:** `Expiration: {"Days": 1}`
   - **Safety:** Only objects explicitly tagged `expired=true` by `manage_s3_runs_index()` (when `S3_EXPIRE_MODE=tag`) are affected. `latest.json`, `runs_index.json`, `runs.json`, and all objects belonging to the newest `S3_KEEP_RUNS` (12) runs are **never** tagged `expired=true`, so this rule can never expire them.
2. **`archive-tiering-no-expiry`** (`Status: Enabled`)
   - **Filter:** `{"Prefix": "archive/"}`
   - **Action:** Transitions to `STANDARD_IA` after 30 days and `GLACIER_IR` after 90 days (no expiration).
   - **Safety:** Only touches the `archive/` prefix and never expires anything.
3. **`raw-grib-expire-2d`** (`Status: Enabled`)
   - **Filter:** `{"Prefix": "raw/"}`
   - **Action:** `Expiration: {"Days": 2}`
   - **Safety:** Only touches optional pre-staged raw GRIBs under `raw/` (not used for published outputs); cannot expire `latest.json`, `runs_index.json`, or any published PNG/GIF/MP4 under `weather-output/`.
4. **`abort-incomplete-multipart-1d`** (`Status: Enabled`)
   - **Filter:** `{"Prefix": ""}`
   - **Action:** `AbortIncompleteMultipartUpload: {"DaysAfterInitiation": 1}`
   - **Safety:** Only aborts unfinished multipart uploads; never touches completed objects (`latest.json`, `runs_index.json`, or any of the newest 12 runs).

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
   - Enable `S3_EXPIRE_MODE=tag` in `.env` only after DevOps confirms the merged `expire-tagged-old-runs` rule is active (and confirms bucket versioning behavior so noncurrent versions are also handled if versioning is enabled).
