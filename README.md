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
├── scripts/                # Entrypoint CLI scripts (run_gfs.py, run_hrrr.py, run_pipeline.py)
├── tests/                  # Unit and integration test suites
├── data/                   # Raw subsets, processed data, generated output artifacts
└── docs/                   # Architectural guides, data source docs, new model onboarding
```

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

# Run GFS pipeline
python scripts/run_gfs.py --forecast-hours 0,6,12 --region CONUS

# Run HRRR pipeline
python scripts/run_hrrr.py --forecast-hours 0,1,2 --region CONUS
```
