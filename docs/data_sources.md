# Data Sources Reference

## 1. GFS (Global Forecast System)
- **Primary Source**: AWS Open Data S3 Registry
  - Bucket: `noaa-gfs-bdp-pds`
  - URL Base: `https://noaa-gfs-bdp-pds.s3.amazonaws.com`
  - Access: Anonymous / Public
  - File Key Template: `gfs.{YYYYMMDD}/{CYCLE}/atmos/gfs.t{CYCLE}z.pgrb2.0p25.f{HHH}`
- **Fallback Source**: NOAA NOMADS
  - URL Base: `https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod`
  - File Key Template: `gfs.{YYYYMMDD}/{CYCLE}/atmos/gfs.t{CYCLE}z.pgrb2.0p25.f{HHH}`

## 2. HRRR (High-Resolution Rapid Refresh)
- **Primary Source**: AWS Open Data S3 Registry
  - Bucket: `noaa-hrrr-bdp-pds`
  - URL Base: `https://noaa-hrrr-bdp-pds.s3.amazonaws.com`
  - Access: Anonymous / Public
  - File Key Template: `hrrr.{YYYYMMDD}/conus/hrrr.t{CYCLE}z.wrfsfcf{HH}.grib2`
- **Fallback Source**: NOAA NOMADS
  - URL Base: `https://nomads.ncep.noaa.gov/pub/data/nccf/com/hrrr/prod`
  - File Key Template: `hrrr.{YYYYMMDD}/conus/hrrr.t{CYCLE}z.wrfsfcf{HH}.grib2`
