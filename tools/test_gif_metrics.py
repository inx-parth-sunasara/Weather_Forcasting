from PIL import Image
from pathlib import Path
import numpy as np

ROOT = Path("/Users/inx-user2/Projects/weather-forecasting-pipeline")
frames_dir = ROOT / "data" / "output" / "gfs" / "temperature_2m" / "CONUS" / "single" / "20261124_06z"
frame_files = sorted(list(frames_dir.glob("f*.png")))

gif_path = Path("/tmp/test_colortable_gif.gif")
gif = Image.open(gif_path)

pts = {
    "Purple": (200, 400),
    "Teal": (580, 850),
    "Red": (850, 950)
}

results = []
for idx, png_path in enumerate(frame_files):
    gif.seek(idx)
    gif_frame = gif.convert("RGB")

    png = Image.open(png_path).convert("RGB")
    target_w = gif_frame.width
    target_h = gif_frame.height
    png_res = png.resize((target_w, target_h), Image.Resampling.BOX)

    g_arr = np.array(gif_frame).astype(float)
    p_arr = np.array(png_res).astype(float)
    diff = np.linalg.norm(g_arr - p_arr, axis=-1)

    mean_dist = float(diff.mean())
    p99_dist = float(np.percentile(diff, 99))

    cb_start = int(target_h * 0.94)
    cb_end = int(target_h * 0.975)
    cb_diff = float(diff[cb_start:cb_end, :].mean())

    spot_diffs = {}
    for name, (y, x) in pts.items():
        spot_diffs[name] = float(np.linalg.norm(g_arr[y, x] - p_arr[y, x]))

    results.append({
        "frame": png_path.stem,
        "mean": mean_dist,
        "p99": p99_dist,
        "cb_diff": cb_diff,
        "spots": spot_diffs
    })

hdr = "{:<6} | {:<9} | {:<8} | {:<8} | {:<11} | {:<9} | {:<8} | {}".format(
    "Frame", "Mean Dist", "P99 Dist", "ColorBar", "Purple Spot", "Teal Spot", "Red Spot", "Pass"
)
print(hdr)
print("-" * len(hdr))
all_pass = True
for r in results:
    passed = r["mean"] < 4.0 and r["cb_diff"] < 6.0
    if not passed:
        all_pass = False
    p_str = "PASS" if passed else "FAIL"
    sp = r["spots"]
    row = "{:<6} | {:9.2f} | {:8.2f} | {:8.2f} | {:11.2f} | {:9.2f} | {:8.2f} | {}".format(
        r["frame"], r["mean"], r["p99"], r["cb_diff"], sp["Purple"], sp["Teal"], sp["Red"], p_str
    )
    print(row)

print("\nOverall Validation:", "ALL PASSED" if all_pass else "FAILED")
