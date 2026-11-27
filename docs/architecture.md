# System Architecture

## Design Philosophy

The Weather Forecasting Pipeline is designed around five core decoupled tiers:

```
[ Data Ingestion ] ──> [ Data Processing ] ──> [ Visualization ] ──> [ Output Generation ] ──> [ Storage ]
   (AWS / NOMADS)         (pygrib / cfgrib)       (Cartopy / Matplotlib)      (PNG / GIF)          (Local / S3)
```

### 1. Ingestion Layer
- Decouples **what** is requested (e.g. GFS 2026-11-21 00Z f012 TMP) from **where** it is retrieved.
- Tries AWS S3 Open Data bucket first.
- On failure (network timeout, missing key), falls back to NOAA NOMADS with exponential backoff.
- Utilizes HTTP Range headers via `.idx` sidecar files to pull only targeted GRIB2 messages (~1 MB instead of ~500 MB).

### 2. Processing Layer
- Standardizes raw meteorological values into consistent units:
  - Temperature: Kelvin -> Fahrenheit / Celsius
  - Precipitation: Millimeters / Meters -> Inches
  - Wind components: U/V (m/s) -> Magnitude (knots)
  - Pressure: Pascals -> Hectopascals (hPa) / Millibars (mb)

### 3. Visualization Layer
- High-quality Cartopy projections (e.g., Lambert Conformal for CONUS).
- Standardized color bars (Pivotal Weather / WeatherModels matching color stops).
- Crisp typography, contour labeling, and geographic boundary overlays.

### 4. Output Generation Layer
- Generates single timestamp PNG maps.
- Compiles sequential forecast hour maps into optimized looping GIFs.
- Emits execution metadata manifests (`manifest.json`) for downstream ingestion.

### 5. Storage Layer
- Pluggable backend interface (`StorageBackend`).
- Local filesystem storage for development and testing.
- S3 storage backend for production cloud deployment.
