# AWS Trial Server Setup & Benchmark Checklist

Audience: DevOps. Goal: stand up the trial server, then run the real full-load benchmark
(per-lane workers from `docker-compose.prod.yml`, HRRR then GFS then all models) to size the production instance.

## 1. Infrastructure

| Item | Value |
|---|---|
| Region | `us-east-1` (co-located with NOAA Open Data) |
| Instance | **m5a.xlarge (4 vCPU / 16 GB RAM)**, the dev-phase server. 8 GB is not viable: container limits total about 13.3 GB. Resizable later if the benchmark needs it. |
| OS / disk | Ubuntu LTS, 100-300 GB SSD (gp3) |
| IMDS | IMDSv2 required, **hop limit = 2** (so Docker containers can read the role credentials) |
| Security group | No inbound except SSH from a known IP. Outbound open (NOAA S3, NOMADS, S3). |
| Software | Docker + Compose v2, git |

`docker-compose.prod.yml` is sized for this box: CPU ceilings total 3.5 vCPU and memory limits total 13 GiB,
leaving 3 GiB for the host. The benchmark decides whether the size holds.

## 2. S3 bucket and lifecycle

1. Create a private bucket in `us-east-1` (block all public access, default encryption on).
2. **Merge** `deploy/s3_lifecycle.json` into the bucket's existing lifecycle rules.
   `scripts/apply_s3_lifecycle.py` calls `put_bucket_lifecycle_configuration`, which **replaces all existing rules**.
   Do not run it on a bucket that already has rules. Add the four rules by hand or merge the JSON first.
3. The rules are:
   - delete objects tagged `expired=true` after 1 day (this is how "keep the last 12 runs" works),
   - tier `archive/` to STANDARD_IA at 30 days and GLACIER_IR at 90 days (no expiry),
   - expire `raw/` after 2 days (unused while `raw_stage` is disabled),
   - abort incomplete multipart uploads after 1 day.
4. Confirm the rules are active before setting `S3_EXPIRE_MODE=tag` (step 4).

## 3. IAM instance role (no static keys)

Attach an instance profile to the EC2 instance with, scoped to the bucket:
- `s3:PutObject`, `s3:GetObject`, `s3:ListBucket`, `s3:PutObjectTagging`
- `s3:DeleteObject` on `_healthcheck/*` only (used by `check_config.py`)

Leave `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and `AWS_ENDPOINT_URL` **empty** in `.env`.
Never commit `.env` or any keys.

## 4. Deploy

```bash
git clone <repo> && cd weather-forecasting-pipeline      # branch: the release branch Parth names
cp .env.example .env && chmod 600 .env
```

Set in `.env`:

| Variable | Value |
|---|---|
| `STORAGE_BACKEND` | `s3` |
| `S3_BUCKET` | the bucket name |
| `S3_PREFIX` | `weather-output` |
| `AWS_REGION` | `us-east-1` |
| `S3_KEEP_RUNS` | `12` |
| `S3_EXPIRE_MODE` | `none` for the first run, `tag` once the lifecycle rules are confirmed active |
| Models | chosen by which `scheduler-<lane>` services you start (see step 5), not by `PIPELINE_MODELS` |
| Worker lanes / caps | keep the defaults in `.env.example` (total 3.5 vCPU / 13 GiB) for the first run |
| `SCRATCH_DIR` | e.g. `/var/lib/spartan-weather/data` (on the SSD) |
| `MIN_FREE_DISK_GB` | `8.0` |

Then:

```bash
docker compose -f docker-compose.prod.yml build
docker compose -f docker-compose.prod.yml up -d redis
docker compose -f docker-compose.prod.yml run --rm scheduler python scripts/check_config.py
```

`check_config.py` must PASS for disk, Redis and S3 (write, read, tag, delete). Do not continue if any check fails.
Test the IAM role here: if S3 fails with no credentials, recheck the IMDSv2 hop limit.

## 5. Smoke test, then benchmark

1. Run `scripts/prod_smoke_test.sh` once. It was written against MinIO, so check how it points at the bucket before using it against real S3. Alternatively, let the first scheduler cycle serve as the smoke test.
2. Start the sampler **before** the stack, so peak memory is captured:
   ```bash
   while true; do date -u +%FT%TZ; docker stats --no-stream; df -k "$SCRATCH_DIR" | tail -1; sleep 10; done >> bench_stats.log &
   ```
3. Start in stages:
   - HRRR only: `docker compose -f docker-compose.prod.yml up -d redis download-worker worker-fast scheduler-hrrr`
   - Add GFS: `docker compose -f docker-compose.prod.yml up -d render-bulk loop-bulk scheduler-gfs`
   - Add RRFS and HAFS: `docker compose -f docker-compose.prod.yml up -d scheduler-rrfs scheduler-hafs`
4. Let one full GFS cycle and the HRRR cycles that fall inside that window finish.
5. Do not use `scripts/local_run.sh`: it forces `STORAGE_BACKEND=local` and its report reads local output that S3 mode deletes.

## 6. What to measure

| Metric | Source | Target |
|---|---|---|
| GFS cycle wall time (first job to `latest.json`) | `output/reports/events.jsonl` or scheduler logs | **under 2 hours**, about 6,600 PNGs, so about 0.9 PNG/s |
| PNG/s per model | PNG count from S3 divided by render time | record for GFS, HRRR |
| Peak RAM per container | `docker stats` log | render worker well under 10 GB. Report the number. |
| OOM kills and exit codes | `docker inspect` (`OOMKilled`, `ExitCode`) | none |
| Task kills and retries | `events.jsonl` (`scan_logs_for_kills_and_retries()` in `scheduler/events.py`) | record counts |
| Peak scratch disk | `df` log | stays well above `MIN_FREE_DISK_GB` |
| S3 result | list the bucket | all assets present, `latest.json` last, raw and local files gone |
| Retention | after 13 or more HRRR runs | older runs tagged `expired=true`, then deleted by lifecycle |

## 7. Also record

- GFS hours that fall back from AWS S3 to NOMADS.
- Any `FINALIZED_PARTIAL` cycles and which layers failed. Partial cycles currently leave raw and local files for the 48-hour sweep.
- CPU utilization of the instance during the run (CloudWatch or `docker stats`), to judge whether 8 vCPU is the right size.

## 8. Report back

Return `bench_stats.log`, `events.jsonl`, the S3 object counts and sizes, and the numbers from section 6.
Sizing decision: if GFS finishes under 2 hours with comfortable RAM headroom, keep this size or downsize. If not, raise the bulk-lane caps (`BULK_CPUS`, `LOOP_BULK_CPUS`, concurrency) or the instance size and rerun.
