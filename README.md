# Weather Forecasting Pipeline

A modular, production-oriented Weather Data Processing and Map Generation Pipeline designed to scale to 45+ numerical and AI weather models.

## Architecture Overview

```
weather-forecasting-pipeline/
├── config/                  # Declarative configurations (models, regions, layers, settings)
├── src/
│   └── weather_pipeline/
│       ├── core/           # Configuration loaders, logging, exceptions, constants
│       ├── models/         # Model adapters (GFS, HRRR, future 45+ models)
│       ├── sources/        # Data providers (AWS Open Data S3, NOAA NOMADS fallback)
│       ├── ingestion/      # Byte-range downloader, .idx parsers, verification
│       ├── processing/     # GRIB2 readers, variable extraction, unit conversions
│       ├── visualization/  # Cartopy/Matplotlib rendering, layer styling
│       ├── outputs/        # PNG stills, looping GIFs, comparisons
│       ├── storage/        # Pluggable storage (Local disk -> AWS S3)
│       └── orchestration/  # Pipeline runner, task scheduling, manifests
├── scripts/                # Production CLI entrypoints (see below)
├── tools/                  # Developer diagnostic, palette, and parity tools
├── deploy/                 # Nginx viewer and S3 lifecycle configs
├── tests/                  # Unit and integration test suites
├── data/                   # Local raw GRIB cache, outputs, state, and review (gitignored)
└── docs/                   # Architectural guides, data source docs, new model onboarding
```

## Production Scripts (`scripts/`)

- `scripts/run_latest.py`: Main pipeline CLI to download, render PNGs, build GIF/MP4 loops, and publish latest/archive outputs.
- `scripts/run_scheduler.py`: Continuous/one-shot cycle scheduler dispatching frame & loop jobs via local, RQ, or Celery queues.
- `scripts/run_status.py`: Inspect live queue/storage/scheduler state and write `data/review/run_report.csv`.
- `scripts/run_cleanup.py`: Apply 3-day retention, verified archiving, and raw GRIB cache pruning.
- `scripts/build_report.py`: Generate the QA report page (`data/review/demo.html` + `thumbs/`) using `scripts/demo_report.py`.
- `scripts/healthcheck.py`: Container healthcheck validating scheduler heartbeat freshness.
- `scripts/apply_s3_lifecycle.py`: Apply `deploy/s3_lifecycle.json` rules to an S3/MinIO bucket.

## Supported Models (Initial Implementation)

1. **GFS (Global Forecast System)**
   - Coverage: Global (0.25°)
   - Primary Source: AWS Open Data (`s3://noaa-gfs-bdp-pds`)
   - Fallback Source: NOAA NOMADS
   - Cycles: 00Z, 06Z, 12Z, 18Z

2. **HRRR (High-Resolution Rapid Refresh)**
   - Coverage: CONUS (3 km high-resolution)
   - Primary Source: AWS Open Data (`s3://noaa-hrrr-bdp-pds`)
   - Fallback Source: NOAA NOMADS
   - Cycles: Hourly

## Core Design Principles

1. **Model vs. Provider Decoupling**: Models (GFS, HRRR) are separated from Data Providers (AWS S3, NOMADS).
2. **AWS-First with Fallback**: Always attempt high-throughput AWS S3 Open Data first; automatically failover to NOAA NOMADS upon failure or unavailability.
3. **HTTP Byte-Range Extraction**: Utilizing `.idx` sidecar indexes to fetch only the required GRIB2 slices (~1 MB) instead of entire multi-hundred-megabyte files.
4. **Declarative Configuration**: All model cycles, variable mappings, map extents, and color scales reside in clean YAML definitions in `config/`.
5. **Storage Abstraction**: Seamless transition between local disk execution and production AWS S3 buckets.

## Getting Started

```bash
cd weather-forecasting-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run GFS / HRRR smoke pipeline
python scripts/run_latest.py --model gfs --profile smoke --mode verify
python scripts/run_latest.py --model hrrr --profile smoke --mode verify
```
