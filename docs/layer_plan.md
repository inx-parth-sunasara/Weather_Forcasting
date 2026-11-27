# Comprehensive Model Layer Implementation Plan (Contract §2.13)

This document outlines the technical architecture, extraction methodology, build sequence, and dependency blockers for all 193 layer instances across the 8 primary deterministic and numerical weather prediction models specified in Contract §2.13.

---

## 1. Executive Summary

| Model | Total Layers in §2.13 | Direct / Single Level | Pressure Level | Accum / Delta | Derived / Composite | Anomaly (Blocked) | External / Specialized (Blocked) |
|---|---|---|---|---|---|---|---|
| **GFS** | 62 | 8 | 15 | 6 | 18 | 13 | 2 |
| **HRRR** | 30 | 9 | 8 | 3 | 6 | 0 | 4 |
| **HAFS-A/B** | 10 | 0 | 0 | 0 | 8 | 0 | 2 |
| **NAM** | 22 | 8 | 5 | 3 | 6 | 0 | 0 |
| **UKMET** | 12 | 2 | 5 | 3 | 0 | 2 | 0 |
| **HIRESW** | 18 | 8 | 3 | 2 | 4 | 0 | 1 |
| **ICON** | 18 | 5 | 5 | 3 | 2 | 3 | 0 |
| **CMC** | 21 | 1 | 6 | 2 | 5 | 7 | 0 |
| **Total** | **193** | **41** | **47** | **22** | **49** | **25** | **9** |

---

## 2. Layer Extraction Methodology Grouping

| Extraction Category | Extraction Pipeline & Mathematical Method | Example Layers | Key Dependencies & Tools |
|---|---|---|---|
| **Direct 2D Single-Level** | Single byte-range read from `.idx` file; direct unit conversion (e.g. K to °F, m/s to kts). | 2m Temp, 2m Dewpoint, 10m Winds, MSLP, TCDC (Cloud Cover), PWAT, CAPE, CIN, Snow Depth, Visibility. | `pygrib`, `GribReader`, `UnitConverter`. Zero computation overhead. |
| **Pressure-Level Upper Air** | Single byte-range read filtering by specific isobaric surface (925, 850, 700, 500, 300, 250, 200 mb). | 850mb Temp, 500mb Height, 850/700/500/250mb Winds (U/V), 850/700/500mb Relative Humidity. | Standard isobaric GRIB messages. Direct contouring. |
| **Accumulation & Stepped Deltas** | Reading sequential forecast slices ($t$ and $t - \Delta t$) and computing difference grids: $\Delta P = P(t) - P(t - \Delta t)$. | 1h/3h/6h/24h/48h/120h QPF, 24hr Snowfall, 24hr MSLP Change. | Requires sequential frame cache in memory or disk. |
| **Derived Diagnostics & Composites** | Combining multiple variables and/or spatial derivatives ($\nabla$, $\text{curl}$) across vertical layers. | 1000-500mb Thickness, Relative Vorticity ($\zeta = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$), Deep Layer Shear, Temp Advection ($- \vec{V} \cdot \nabla T$), Helicity, Supercell Composite, Heat Index, Precip Type + MSLP. | `scipy.ndimage`, `metpy` or custom vectorized finite-difference stencils. |
| **Climatological Anomalies** | Subtracting 30-year daily reanalysis mean ($\mu_{\text{clim}}$) and dividing by standard deviation ($\sigma_{\text{clim}}$): $z = \frac{x - \mu}{\sigma}$. | 500mb Height Anomaly, 500mb Z Norm Anomaly, 2m Temp Anomaly (instantaneous, 1d, 5d, 7d avg), PWAT Anomaly, Precip % of Normal. | **BLOCKED:** Requires offline 30-year reanalysis baseline database (CFSR or ERA5 daily means). |
| **External & Specialized Feeds** | Data not provided in standard NOAA pgrb2/wrfprs distributions or requiring moving-grid coordinates. | Simulated IR Satellite, Simulated Water Vapor, Lightning Flash Density, HRRR Smoke, HAFS Storm-Centered Cross-Sections, 250mb Hemisphere (THREDDS). | **BLOCKED:** Requires external feeds, ATCF hurricane tracking coordinates, or specialized UPP post-processing tables. |

---

## 3. Proposed Staged Build Order

To maximize throughput and deliver working visual products immediately, development is prioritized from simple direct reads to complex derived calculations, with anomaly and external feeds scheduled last.

```mermaid
flowchart TD
    S1["Stage 1: Direct Single & Pressure Levels<br>(Dew Point, MSLP, Winds, RH, Upper Temps, CAPE)"] --> S2["Stage 2: Accumulation & Delta Products<br>(Total Precip, 1h/6h/24h QPF, Snowfall, 24h MSLP Change)"]
    S2 --> S3["Stage 3: Derived Atmospheric Diagnostics<br>(Thickness, Vorticity, Wind Shear, Temp Advection, Severe Indices, Composites)"]
    S3 --> S4["Stage 4: Climatological Anomalies<br>(Temp, Height, Precip, PWAT Anomalies)"]
    S3 --> S5["Stage 5: External & Specialized Feeds<br>(Satellite IR/WV, Lightning, Smoke, Storm X-Sections)"]
```

### Stage 1: Immediate Priority (Direct GRIB Reads)
* **GFS 2m Temperature** (*Built & Verified*)
* **2m Dew Point:** (`DPT:2 m above ground`) — uses temperature colortable.
* **Mean Sea Level Pressure (MSLP):** (`PRMSL:mean sea level` / `MSLMA`) — isobaric contour lines every 4 hPa.
* **10m Winds & 10m Wind Gusts:** (`UGRD/VGRD:10 m`, `GUST:surface`) — isotach fill + wind barbs.
* **Upper Air Standard Levels:** 850, 700, 500, 300, 250, 200 mb Wind and Temperature.
* **Relative Humidity:** 850, 700, 500 mb (`RH`).
* **Convective Indices:** Surface `CAPE` and `CIN`.
* **Precipitable Water (`PWAT`).**

### Stage 2: Accumulation & De-accumulation
* **Total Precipitation:** (`APCP:surface`) continuous accumulation from f000.
* **Stepped QPF (1h, 3h, 6h, 24h):** de-accumulated interval rainfall.
* **Snowfall & Snow Depth:** Total snowfall via Kuchera / 10:1 WEASD conversion and direct `SNOD`.
* **24-hour MSLP Change:** Pressure tendency calculation ($P_t - P_{t-24}$).

### Stage 3: Dynamic Derivations & Composites
* **1000–500 mb & 850–700 mb Thickness:** Geopotential height difference ($\Delta Z = Z_{500} - Z_{1000}$) in decameters (dam).
* **Relative Vorticity (850, 700, 500 mb):** $\zeta = \frac{\partial v}{\partial x} - \frac{\partial u}{\partial y}$.
* **Deep Layer Wind Shear:** Vector difference between 10m/surface wind and 6km/500mb wind.
* **Thermal Advection:** $- (u \frac{\partial T}{\partial x} + v \frac{\partial T}{\partial y})$ on 850 and 700 mb surfaces.
* **Severe Weather Indices:** Storm-Relative Helicity (`HLCY`), Supercell Composite Parameter (`SCP`), Lifted Index (`LFTX`), Lapse Rates (700–500 mb).
* **Multi-Parameter Composites:**
  * Precip Type & MSLP (CRAIN, CSNOW, CFRZR, CICEP overlaid with MSLP contours).
  * Radar & MSLP (Simulated composite reflectivity `REFC` overlaid with MSLP).
  * 850mb / 700mb Multi-Variable (Temp contours + wind barbs + MSLP).
* **Biometeorology:** Heat Index (Rothfusz equation) and Wind Chill (NWS formula).

### Stage 4: Climatological Anomalies (Requires Climatology Database)
* 2m Temperature Anomaly (Instantaneous, 1-day average, 5-day average, 7-day average in °C and °F).
* 500 mb Geopotential Height Anomaly & Normalized Height Anomaly ($Z$-score).
* Precip Anomaly & Precip % of Normal.
* Precipitable Water Anomaly & % of Normal.

### Stage 5: External & Specialized Feeds (Requires Non-Standard Sources)
* Simulated IR Satellite & Simulated Water Vapor.
* Lightning Flash Density (HRRR / HIRESW).
* Vertically Integrated Smoke (HRRR-Smoke).
* HAFS Storm-Centered Vertical Cross-Sections.
* 250 mb Hemisphere (THREDDS domain).

---

## 4. Comprehensive Blocked Layers Registry

The following layers cannot be rendered from standard `.pgrb2` GRIB slices alone and require specific external data or architectural decisions:

### Group A: Blocked by Missing 30-Year Climatology Baseline
Calculating meteorological anomalies requires daily historical baseline grids ($\mu$ and $\sigma$ for each day of year):
1. `500mb height anom` (GFS, UKMET, CMC)
2. `500 mb Z Norm anom` (GFS)
3. `2mT anom` / `2m temp anomaly` (GFS, UKMET, ICON, CMC)
4. `1davg 2mt anom C` & `1davg 2mt anom F` (GFS)
5. `5d 2mt anom C` & `5d 2mt anom F` (GFS)
6. `7d avg 2mt anom C` & `7d 2mt anom F` (GFS)
7. `precip % of normal` (GFS)
8. `total precip anom` (GFS)
9. `pwat anom` & `pwat % anom` (GFS, CMC)
10. `850hPa temp anomaly` & `500hPa temp anomaly` (ICON, CMC)
11. `MSLP Anomaly` & `MSLP Anomaly 5 day avg` (CMC)
* **Required Resolution:** Ingest a 30-year gridded climatology dataset (CFSR or ERA5 reanalysis daily 1991–2020 normals) into local storage/S3.

### Group B: Blocked by Non-GRIB / Specialized Source Requirements
1. **`Lightning` (HRRR, HIRESW):**
   * *Issue:* Lightning flash density (`LTNG`) is not published in standard hourly pressure files (`wrfprs`). It is located only in sub-hourly or native native-level files (`wrfnat` / `wrfsubh`).
2. **`Smoke` (HRRR):**
   * *Issue:* Vertically integrated smoke mass density is generated exclusively by the specialized HRRR-Smoke model feed (`wrfsfc_smoke` bucket), not standard HRRR weather files.
3. **`sim IR sat` & `Water Vapor` (GFS, HRRR, HAFS):**
   * *Issue:* Operational GFS does not bundle synthetic satellite GOES brightness temperatures in standard AWS `pgrb2.0p25`. It requires running the Unified Post Processor (UPP) synthetic satellite module, or ingesting real-time NOAA GOES-16/18 ABI Level-2 feeds directly.
4. **`Storm-Centered X-Sections` (HAFS-A / HAFS-B):**
   * *Issue:* Vertical cross-sections require the dynamic vortex tracker center coordinates (from Automated Tropical Cyclone Forecasting / ATCF a-deck/b-deck files) to project a radial distance-vs-height grid.
5. **`250mb hemisphere (thredds)` (GFS):**
   * *Issue:* Client explicitly designated this as a THREDDS server product covering the full Northern Hemisphere polar stereographic domain, rather than AWS CONUS GRIB slices.

### Group C: Naming & Formulation Discrepancies Across Models
* **MSLP Variable Names:**
  * GFS, NAM, CMC: `PRMSL` (Pressure reduced to MSL)
  * HRRR: `MSLMA` (MAPS System MSL Pressure)
  * ICON: `PMSL`
* **Temperature & Dewpoint:**
  * GFS, HRRR, NAM, CMC: `TMP`, `DPT`
  * ICON: `T_2M`, `T`, `TD_2M`
* **Total Precipitation:**
  * GFS, HRRR, NAM: `APCP`
  * ICON: `TOT_PREC`
* **Vorticity:**
  * GFS, NAM, CMC: Absolute Vorticity (`ABSV`) requiring planetary vorticity ($f$) subtraction to yield relative vorticity ($\zeta = \eta - f$).
  * ICON: Direct Relative Vorticity (`VORT`).

---

## 5. Animation & Video Loop Segmentation Configuration

To maintain browser responsiveness and comply with contract limits (preventing 129-frame GIF files that exceed memory limits), GFS forecasts ($f000..f384$) are segmented into ~24-frame chapters in `config/models.yaml`:

```yaml
    forecast_schedule:
      step_hours: 3
      max_forecast_hour: 384
      animation_segments:
        - name: "f000-f069"   # Days 0 to 3 (Hours 0-69, 24 frames)
          start_hour: 0
          end_hour: 69
          step: 3
          target_frames: 24
        - name: "f072-f141"   # Days 3 to 6 (Hours 72-141, 24 frames)
          start_hour: 72
          end_hour: 141
          step: 3
          target_frames: 24
        - name: "f144-f213"   # Days 6 to 9 (Hours 144-213, 24 frames)
          start_hour: 144
          end_hour: 213
          step: 3
          target_frames: 24
        - name: "f216-f285"   # Days 9 to 12 (Hours 216-285, 24 frames)
          start_hour: 216
          end_hour: 285
          step: 3
          target_frames: 24
        - name: "f288-f384"   # Days 12 to 16 (Hours 288-384, 33 frames)
          start_hour: 288
          end_hour: 384
          step: 3
          target_frames: 33
```

---

## 6. Inventory of Layers Requiring Pivotal Weather Colour Bars

The following unique visual palettes must be configured with exact hex stops matching Pivotal Weather's color bars:

1. **Temperature & Thermal Surfaces (181 stops - *Already Configured*):**
   * Used by: 2m Temp, 2m Dewpoint, Heat Index, Wind Chill, 925mb, 850mb, 700mb, 500mb Temps.
2. **Precipitation Accumulation & QPF Palette:**
   * Used by: Total Precip, 1h, 3h, 6h, 24h, 48h, 120h QPF.
   * Characteristic: Multi-tier green $\to$ blue $\to$ yellow $\to$ red $\to$ purple $\to$ white.
3. **Snowfall & Snow Depth Palette:**
   * Used by: Total Snowfall, 24hr Snowfall, Snow Depth.
   * Characteristic: Blue $\to$ deep purple $\to$ magenta $\to$ pink $\to$ white (10:1 ratio scale).
4. **Radar Composite Reflectivity Palette:**
   * Used by: Reflectivity, Radar & MSLP.
   * Characteristic: Standard NWS dBZ rainbow (-10 to 75 dBZ).
5. **Wind Isotach (Speed) Palette:**
   * Used by: 10m Winds, 10m Gusts, 850mb, 700mb, 500mb, 300mb, 250mb, 200mb Winds, Deep Layer Shear.
   * Characteristic: Cyan $\to$ green $\to$ yellow $\to$ orange $\to$ red $\to$ violet ($0–160\text{ kts}$).
6. **Relative Humidity (RH) Palette:**
   * Used by: 850mb, 700mb, 500mb, 700-300mb RH.
   * Characteristic: Brown/tan (dry $<30\%$) $\to$ gray $\to$ light green $\to$ dark green ($>90\%$).
7. **Precipitable Water (PWAT) Palette:**
   * Used by: PWAT, MSLP & PWAT.
   * Characteristic: Light olive $\to$ turquoise $\to$ royal blue $\to$ magenta ($0.25\text{ to }3.0\text{ inches}$).
8. **Instability & Severe Convective (CAPE & Helicity) Palette:**
   * Used by: CAPE, MU CAPE, Helicity, Supercell Composite, Surface Hail.
   * Characteristic: Pale yellow $\to$ bright orange $\to$ red $\to$ magenta ($0–5000\text{ J/kg}$).
9. **Relative / Absolute Vorticity Palette:**
   * Used by: 850mb, 700mb, 500mb Vorticity.
   * Characteristic: Yellow $\to$ orange $\to$ red $\to$ dark violet ($10^{-5}\text{ s}^{-1}$).
10. **Thermal Advection Palette:**
    * Used by: 850mb, 700mb Temp Advection.
    * Characteristic: Divergent blue (cold advection) $\to$ white $\to$ red (warm advection).
11. **Climatological Anomaly Divergent Palette:**
    * Used by: Temp anomalies, Height anomalies, PWAT anomalies, MSLP anomalies.
    * Characteristic: Centered zero-divergent deep blue (negative anomaly) $\to$ white $\to$ deep red (positive anomaly).
12. **Synthetic Satellite Infrared / Water Vapor Palette:**
    * Used by: Simulated IR Sat, Water Vapor.
    * Characteristic: Inverted grayscale cloud tops with rainbow colored convective cores.
13. **Precipitation Type Discrete Key:**
    * Used by: Precip Type, Precip Type & MSLP.
    * Characteristic: Discrete categorical keys: Rain (Green), Snow (Blue), Freezing Rain (Red), Ice Pellets/Sleet (Purple).
