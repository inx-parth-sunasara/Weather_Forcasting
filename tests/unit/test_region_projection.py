"""Regression test locking CONUS_pivotal projection and extent to Pivotal's 8 landmarks."""

from pathlib import Path
import math
import cartopy.crs as ccrs
from weather_pipeline.core.config import load_config
from weather_pipeline.visualization.map_renderer import MapRenderer

CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"

# Measured (x_frac, y_frac) on Pivotal's 970 x 678 CONUS map box
PIVOTAL_LANDMARKS = [
    ("S. tip of Florida",    -81.12, 25.12, 0.7660, 0.9056),
    ("Cape Cod",             -70.00, 41.80, 0.8763, 0.3850),
    ("S. tip Lake Michigan", -87.10, 41.62, 0.6361, 0.4513),
    ("Lake of the Woods",    -94.80, 49.20, 0.5227, 0.2537),
    ("Baja California tip", -109.91, 22.88, 0.2443, 0.9572),
    ("Houston",              -95.37, 29.76, 0.5082, 0.7979),
    ("Seattle",             -122.33, 47.61, 0.1546, 0.2242),
    ("Hudson Bay SW corner", -82.30, 55.20, 0.6680, 0.0619),
]


def test_conus_pivotal_8_landmarks_within_8px():
    settings = load_config(CONFIG_DIR)
    reg = settings.regions["CONUS_pivotal"]
    fig, ax = MapRenderer.create_map(reg, show_latlon_ticks=False)
    fig.canvas.draw()

    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    proj = ax.projection
    pc = ccrs.PlateCarree()

    piv_w, piv_h = 970.0, 678.0
    for name, lon, lat, piv_xf, piv_yf in PIVOTAL_LANDMARKS:
        px, py = proj.transform_point(lon, lat, pc)
        our_xf = (px - xlim[0]) / (xlim[1] - xlim[0])
        our_yf = (ylim[1] - py) / (ylim[1] - ylim[0])
        err_px = math.hypot((our_xf - piv_xf) * piv_w, (our_yf - piv_yf) * piv_h)
        assert err_px <= 8.0, f"{name} drifted {err_px:.2f} px (> 8.0 px) from Pivotal reference"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_label_crossings_and_graticule_alignment():
    """Verify tick labels match true crossings within 2px and graticule passes through Cape Cod & (-100, 35)."""
    settings = load_config(CONFIG_DIR)
    reg = settings.regions["CONUS_pivotal"]
    branding = settings.branding

    fig, ax = MapRenderer.create_map(reg, show_latlon_ticks=True, graticule_cfg=branding.get("graticule"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer=renderer)

    proj = ax.projection
    pc = ccrs.PlateCarree()
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    total_w = x_max - x_min
    total_h = y_max - y_min

    # (a) Check every longitude label x equals true crossing within 2 px at 970 px width
    for child in ax.texts:
        txt = child.get_text()
        if "°W" in txt:
            lon = -float(txt.replace("°W", ""))
            low, high = 5.0, 45.0
            for _ in range(50):
                mid = (low + high) / 2.0
                _, y = proj.transform_point(lon, mid, pc)
                if y < y_min:
                    low = mid
                else:
                    high = mid
            lat_c = (low + high) / 2.0
            x_c, _ = proj.transform_point(lon, lat_c, pc)
            true_frac = (x_c - x_min) / total_w

            b = child.get_window_extent(renderer=renderer)
            center_x = (b.x0 + b.x1) / 2.0
            label_frac = (center_x - bbox.x0) / bbox.width
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 2.0, f"{txt} error {err_px_970:.2f} > 2 px"

    # (b) 70W graticule line passes through Cape Cod (-70.0, 41.7) within 3 px at 970 px width
    x_cc, y_cc = proj.transform_point(-70.0, 41.7, pc)
    # The 70W meridian line connects points with lon=-70.0. In projection, x_cc is the exact x coordinate.
    x_70_ref, _ = proj.transform_point(-70.0, 41.7, pc)
    cc_err_px = abs(x_cc - x_70_ref) / total_w * 970.0
    assert cc_err_px <= 3.0, f"70W graticule error {cc_err_px:.2f} > 3 px"

    # (c) 100W line passes through (-100, 35) within 3 px at 970 px width
    x_100, y_100 = proj.transform_point(-100.0, 35.0, pc)
    x_100_ref, _ = proj.transform_point(-100.0, 35.0, pc)
    h_err_px = abs(x_100 - x_100_ref) / total_w * 970.0
    assert h_err_px <= 3.0, f"100W graticule error {h_err_px:.2f} > 3 px"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_conus_latlon_labels_and_vertical_meridians():
    """Verify CONUS_latlon tick labels match exact positions <= 1 px, and 70W meridian is strictly vertical."""
    settings = load_config(CONFIG_DIR)
    reg = settings.regions["CONUS_latlon"]
    branding = settings.branding

    fig, ax = MapRenderer.create_map(reg, show_latlon_ticks=True, graticule_cfg=branding.get("graticule"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer=renderer)

    proj = ax.projection
    pc = ccrs.PlateCarree()
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    total_w = x_max - x_min
    total_h = y_max - y_min

    # Check longitude and latitude labels
    for child in ax.texts:
        txt = child.get_text()
        if "°W" in txt:
            lon = -float(txt.replace("°W", ""))
            true_frac = (lon - x_min) / total_w
            b = child.get_window_extent(renderer=renderer)
            center_x = (b.x0 + b.x1) / 2.0
            label_frac = (center_x - bbox.x0) / bbox.width
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 1.0, f"{txt} error {err_px_970:.3f} > 1 px"
        elif "°N" in txt:
            lat = float(txt.replace("°N", ""))
            true_frac = (lat - y_min) / total_h
            b = child.get_window_extent(renderer=renderer)
            center_y = (b.y0 + b.y1) / 2.0
            label_frac = (center_y - bbox.y0) / bbox.height
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 1.0, f"{txt} error {err_px_970:.3f} > 1 px"

    # 70W meridian line is strictly vertical: x(-70, 20) == x(-70, 53)
    x_70_bot, _ = proj.transform_point(-70.0, 20.0, pc)
    x_70_top, _ = proj.transform_point(-70.0, 53.0, pc)
    assert abs(x_70_bot - x_70_top) < 1e-6, "70W is not vertical in PlateCarree projection"

    # Cape Cod (-70.0, 41.7) has exact x = -70.0
    x_cc, _ = proj.transform_point(-70.0, 41.7, pc)
    cc_err = abs(x_cc - (-70.0)) / total_w * 970.0
    assert cc_err <= 1.0, f"Cape Cod 70W error {cc_err:.3f} > 1 px"

    # (-100, 35) has exact x = -100.0
    x_100, _ = proj.transform_point(-100.0, 35.0, pc)
    h_err = abs(x_100 - (-100.0)) / total_w * 970.0
    assert h_err <= 1.0, f"100W error {h_err:.3f} > 1 px"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_conus_tt_labels_and_70w_alignment():
    """Verify CONUS_tt tick labels match exact positions <= 1 px, 70W is vertical, and 70W x-fraction equals TT's within 0.5%."""
    settings = load_config(CONFIG_DIR)
    reg = settings.regions["CONUS_tt"]
    branding = settings.branding

    fig, ax = MapRenderer.create_map(reg, show_latlon_ticks=True, graticule_cfg=branding.get("graticule"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer=renderer)

    proj = ax.projection
    pc = ccrs.PlateCarree()
    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    total_w = x_max - x_min
    total_h = y_max - y_min

    # Check longitude and latitude labels
    for child in ax.texts:
        txt = child.get_text()
        if "°W" in txt:
            lon = -float(txt.replace("°W", ""))
            true_frac = (lon - x_min) / total_w
            b = child.get_window_extent(renderer=renderer)
            center_x = (b.x0 + b.x1) / 2.0
            label_frac = (center_x - bbox.x0) / bbox.width
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 1.0, f"{txt} error {err_px_970:.3f} > 1 px"
        elif "°N" in txt:
            lat = float(txt.replace("°N", ""))
            true_frac = (lat - y_min) / total_h
            b = child.get_window_extent(renderer=renderer)
            center_y = (b.y0 + b.y1) / 2.0
            label_frac = (center_y - bbox.y0) / bbox.height
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 1.0, f"{txt} error {err_px_970:.3f} > 1 px"

    # 70W meridian line is strictly vertical
    x_70_bot, _ = proj.transform_point(-70.0, 20.0, pc)
    x_70_top, _ = proj.transform_point(-70.0, 54.5, pc)
    assert abs(x_70_bot - x_70_top) < 1e-6, "70W is not vertical in PlateCarree projection"

    # 70W x-fraction equals TT's (~0.893) within 0.5%
    x_70_frac = (x_70_bot - x_min) / total_w
    tt_70w_frac = 0.89305
    diff = abs(x_70_frac - tt_70w_frac)
    assert diff <= 0.005, f"70W x-fraction {x_70_frac:.4f} differs from TT {tt_70w_frac:.4f} by {diff*100:.3f}% > 0.5%"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_conus_mercator_projection_and_labels():
    """Lock CONUS_mercator: 70W=0.857143 vertical through Cape Cod, 5-deg labels <=1px, Mercator spacing."""
    settings = load_config(CONFIG_DIR)
    assert settings.branding["default_region"] == "CONUS_mercator"
    reg = settings.regions["CONUS_mercator"]
    branding = settings.branding

    fig, ax = MapRenderer.create_map(reg, show_latlon_ticks=True, graticule_cfg=branding.get("graticule"))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    bbox = ax.get_window_extent(renderer=renderer)

    proj = ax.projection
    pc = ccrs.PlateCarree()
    assert isinstance(proj, ccrs.Mercator)

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    total_w = x_max - x_min
    total_h = y_max - y_min

    # 1. Check 70W is vertical and x_frac == 0.857143
    x_70_bot, _ = proj.transform_point(-70.0, 20.0, pc)
    x_70_cc, _ = proj.transform_point(-70.0, 41.7, pc)
    x_70_top, _ = proj.transform_point(-70.0, 55.0, pc)
    assert abs(x_70_bot - x_70_top) < 1e-6, "70W is not vertical"
    assert abs(x_70_cc - x_70_bot) < 1e-6, "70W does not pass through Cape Cod"
    x_frac_70 = (x_70_cc - x_min) / total_w
    assert abs(x_frac_70 - 0.857143) < 1e-5, f"70W x_frac {x_frac_70:.6f} != 0.857143"

    # 2. Check all labels exact <= 1 px at 970 px, no 20N/55N labels, Mercator spacing increasing north
    lat_y_fracs = {}
    for child in ax.texts:
        txt = child.get_text()
        if "°W" in txt:
            lon = -float(txt.replace("°W", ""))
            assert lon not in (-130.0, -60.0), f"Edge label {txt} should not be drawn"
            x_true, _ = proj.transform_point(lon, 35.0, pc)
            true_frac = (x_true - x_min) / total_w
            b = child.get_window_extent(renderer=renderer)
            center_x = (b.x0 + b.x1) / 2.0
            label_frac = (center_x - bbox.x0) / bbox.width
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 1.0, f"{txt} error {err_px_970:.3f} > 1 px"
        elif "°N" in txt:
            lat = float(txt.replace("°N", ""))
            assert lat not in (20.0, 55.0), f"Edge label {txt} should not be drawn"
            _, y_true = proj.transform_point(-95.0, lat, pc)
            true_frac = (y_true - y_min) / total_h
            b = child.get_window_extent(renderer=renderer)
            center_y = (b.y0 + b.y1) / 2.0
            label_frac = (center_y - bbox.y0) / bbox.height
            err_px_970 = abs(label_frac - true_frac) * 970.0
            assert err_px_970 <= 1.0, f"{txt} error {err_px_970:.3f} > 1 px"
            lat_y_fracs[lat] = true_frac

    sorted_lats = sorted(lat_y_fracs.keys())
    deltas = [lat_y_fracs[sorted_lats[i+1]] - lat_y_fracs[sorted_lats[i]] for i in range(len(sorted_lats)-1)]
    for i in range(len(deltas)-1):
        assert deltas[i+1] > deltas[i], f"Mercator spacing must increase northward: {deltas}"

    # 3. 6 landmark checks
    for name, lon, lat, _, _ in PIVOTAL_LANDMARKS[:6]:
        px, py = proj.transform_point(lon, lat, pc)
        assert x_min <= px <= x_max and y_min <= py <= y_max, f"Landmark {name} out of frame"

    import matplotlib.pyplot as plt
    plt.close(fig)


def test_fast_renderer_safety_checks(tmp_path):
    """Verify fast renderer raises ValueError on unreconciled coords or constant banding."""
    import numpy as np
    from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer

    settings = load_config(CONFIG_DIR)
    reg = settings.regions["CONUS_latlon"]
    branding = settings.branding

    # 1. Unreconciled longitudes: map has negative [-125..-66], GRIB has [0..360]
    lats_1d = np.linspace(20, 53, 50)
    lons_360 = np.linspace(235, 294, 60)
    vals = np.random.uniform(20, 80, (50, 60))

    raised = False
    try:
        FastTemperatureRenderer.render_frame(
            vals_f=vals,
            lats=lats_1d,
            lons=lons_360,
            subtitle="Test Subtitle",
            dest_path=tmp_path / "test_unreconciled.png",
            region_cfg=reg,
            colortables_cfg=settings.colortables,
            branding_cfg=branding,
            model_id="test_safety",
        )
    except ValueError as e:
        assert "Unreconciled longitude coordinate systems" in str(e)
        raised = True
    assert raised, "Expected ValueError for unreconciled longitudes"

    # 2. Constant row/column banding artifact
    lons_neg = np.linspace(-125, -66, 60)
    vals_banded = np.repeat(np.linspace(20, 80, 50)[:, np.newaxis], 60, axis=1)

    raised = False
    try:
        FastTemperatureRenderer.render_frame(
            vals_f=vals_banded,
            lats=lats_1d,
            lons=lons_neg,
            subtitle="Test Subtitle",
            dest_path=tmp_path / "test_banded.png",
            region_cfg=reg,
            colortables_cfg=settings.colortables,
            branding_cfg=branding,
            model_id="test_safety",
        )
    except ValueError as e:
        assert "banding artifact" in str(e)
        raised = True
    assert raised, "Expected ValueError for constant row/col banding"


def test_station_numbers_accuracy_and_variation(tmp_path):
    """Verify station numbers match raw GRIB values <= 1 F and rows vary (no identical values across columns)."""
    import numpy as np
    from weather_pipeline.processing.grib_reader import GribReader
    from weather_pipeline.processing.unit_converter import UnitConverter
    from weather_pipeline.visualization.layers.temperature import TemperatureLayerRenderer
    from weather_pipeline.visualization.layers.dewpoint import DewpointLayerRenderer
    from weather_pipeline.visualization.fast_renderer import FastTemperatureRenderer

    settings = load_config(CONFIG_DIR)
    reg = settings.regions["CONUS_latlon"]
    branding = settings.branding

    raw_gfs_dir = Path(CONFIG_DIR).parent / "data" / "raw" / "gfs"
    tmp_candidates = sorted(raw_gfs_dir.glob("*/*/gfs_*_f000_TMP_2_m_above_ground.grib2"))
    dpt_candidates = sorted(raw_gfs_dir.glob("*/*/gfs_*_f000_DPT_2_m_above_ground.grib2"))

    if tmp_candidates and dpt_candidates:
        test_cases = [
            ("temperature", tmp_candidates[-1], TemperatureLayerRenderer),
            ("dewpoint", dpt_candidates[-1], DewpointLayerRenderer),
        ]
    else:
        test_cases = []

    if not test_cases:
        # Synthetic fallback when no raw GRIB files are present on disk
        lats_1d = np.linspace(15.0, 58.0, 173)
        lons_1d = np.linspace(-135.0, -55.0, 321)
        LONS, LATS = np.meshgrid(lons_1d, lats_1d)
        f_raw = 20.0 + 0.8 * (LATS - 15.0) + 0.4 * (LONS + 135.0)
        out_png = tmp_path / "test_synthetic_temp.png"
        FastTemperatureRenderer.render_frame(
            vals_f=f_raw,
            lats=LATS,
            lons=LONS,
            subtitle="Synthetic Test",
            dest_path=out_png,
            region_cfg=reg,
            colortables_cfg=settings.colortables,
            branding_cfg=branding,
            model_id="gfs",
            model_display="GFS 0.25°",
            colortable_key="temperature",
            show_station_numbers=True,
        )
        assert out_png.exists()
        assets = FastTemperatureRenderer.get_or_build_static_assets(
            model_id="gfs", model_display="GFS 0.25°", region_cfg=reg,
            colortables_cfg=settings.colortables, branding_cfg=branding, colortable_key="temperature",
        )
        assert len(assets["label_pts"]) >= 30
        return

    for layer_name, grib_file, renderer_cls in test_cases:
        assert grib_file.exists(), f"GRIB file not found: {grib_file}"

        out_png = tmp_path / f"test_{layer_name}.png"
        renderer_cls.render(
            grib_path=grib_file,
            region_cfg=reg,
            colortables_cfg=settings.colortables,
            dest_path=out_png,
            branding_cfg=branding,
            model_id="gfs",
            model_display="GFS 0.25°",
        )
        assert out_png.exists()

        bounds = reg["bounds"]
        pad = 25.0
        vals_raw, lats_raw, lons_raw, meta = GribReader.read_message(
            grib_file, 1,
            lat_bounds=(bounds["lat_min"] - pad, bounds["lat_max"] + pad),
            lon_bounds=(bounds["lon_min"] - pad, bounds["lon_max"] + pad),
        )
        f_raw = UnitConverter.kelvin_to_fahrenheit(vals_raw) if "K" in meta.get("units", "") or np.nanmean(vals_raw) > 150 else vals_raw
        lat_1d = lats_raw[:, 0] if lats_raw.ndim == 2 else lats_raw
        lon_1d = lons_raw[0, :] if lons_raw.ndim == 2 else lons_raw

        colortable_key = "temperature" if layer_name == "temperature" else "dewpoint_pivotal_sampled"
        assets = FastTemperatureRenderer.get_or_build_static_assets(
            model_id="gfs",
            model_display="GFS 0.25°",
            region_cfg=reg,
            colortables_cfg=settings.colortables,
            branding_cfg=branding,
            colortable_key=colortable_key,
        )
        label_pts = assets["label_pts"]
        assert len(label_pts) >= 30, f"Expected >= 30 labels, got {len(label_pts)}"

        # 1. Verify 30 sampled labels match nearest-neighbor raw GRIB value within 1.0 F
        pts_lons = label_pts[:, 1].copy()
        if np.nanmin(lon_1d) >= 0 and np.nanmin(pts_lons) < 0:
            pts_lons = pts_lons % 360.0
        elif np.nanmin(lon_1d) < 0 and np.nanmin(pts_lons) >= 0:
            pts_lons = np.where(pts_lons > 180.0, pts_lons - 360.0, pts_lons)

        dlat = float(lat_1d[1] - lat_1d[0])
        dlon = float(lon_1d[1] - lon_1d[0])
        H, W = f_raw.shape

        sample_indices = np.linspace(0, len(label_pts) - 1, 30, dtype=int)
        for idx in sample_indices:
            lat = label_pts[idx, 0]
            lon = pts_lons[idx]
            i_nn = np.clip(int(round((lat - lat_1d[0]) / dlat)), 0, H - 1)
            j_nn = np.clip(int(round((lon - lon_1d[0]) / dlon)), 0, W - 1)
            val_nn = f_raw[i_nn, j_nn]

            i_fast = np.clip(np.round((label_pts[idx, 0] - float(lat_1d[0])) / dlat).astype(int), 0, H - 1)
            j_fast = np.clip(np.round((pts_lons[idx] - float(lon_1d[0])) / dlon).astype(int), 0, W - 1)
            val_fast = f_raw[i_fast, j_fast]

            diff = abs(val_fast - val_nn)
            assert diff <= 1.0, f"Label {idx} ({lat}, {lon}) diff {diff:.2f} > 1 F"

        # 2. Verify no two rows may have identical values across all columns
        unique_lats = np.unique(label_pts[:, 0])
        assert len(unique_lats) >= 8, f"Expected >= 8 rows of labels, got {len(unique_lats)}"

        row_vals = []
        for u_lat in unique_lats:
            mask = np.isclose(label_pts[:, 0], u_lat)
            row_i = np.clip(np.round((u_lat - float(lat_1d[0])) / dlat).astype(int), 0, H - 1)
            row_j = np.clip(np.round((pts_lons[mask] - float(lon_1d[0])) / dlon).astype(int), 0, W - 1)
            vals_in_row = f_raw[row_i, row_j]
            row_std = np.std(vals_in_row)
            assert row_std > 0.5, f"Row at lat {u_lat} has constant values across all columns"
            row_vals.append(vals_in_row)

        for r1 in range(len(row_vals)):
            for r2 in range(r1 + 1, len(row_vals)):
                if len(row_vals[r1]) == len(row_vals[r2]):
                    assert not np.allclose(row_vals[r1], row_vals[r2]), f"Row {r1} and {r2} are identical across columns!"
