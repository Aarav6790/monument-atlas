"""Collect the four Taj runs into results/comparison.md and a 2x2 rising-orbit video results/comparison_ascend.mp4.

  rows: NeRF / 3DGS     columns: tourist photos only / + drone frames
"""
import json, os
import numpy as np
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

R = "results"
RUNS = [("nerf_tourist_only", "NeRF", "tourist photos only"), ("nerf_with_drone", "NeRF", "+ drone frames"),
        ("gs_tourist_only", "3DGS", "tourist photos only"), ("gs_with_drone", "3DGS", "+ drone frames")]


def load(run):
    p = os.path.join(R, run, "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


rows = ["# Taj Mahal: does adding drone frames help? (laptop A, CUDA)", "",
        "Held-out scores, same protocol as the rest of the project (colour fit on left half, PSNR/SSIM on right half).",
        "Tourist test = the same 42 held-out tourist photos as every Taj run. Aerial test = 22 held-out drone frames, never trained on.", "",
        "| Method | Training data | Tourist PSNR | Tourist SSIM | Aerial PSNR | Aerial SSIM | Drone frames trained | Train time (min) |",
        "|---|---|---|---|---|---|---|---|"]
for run, meth, data in RUNS:
    m = load(run)
    if not m:
        rows.append(f"| {meth} | {data} | missing | | | | | |"); continue
    t = m.get("train_minutes", m.get("minutes"))
    rows.append(f"| {meth} | {data} | {m['psnr']:.2f} | {m['ssim']:.3f} | {m.get('psnr_aerial', float('nan')):.2f} | "
                f"{m.get('ssim_aerial', float('nan')):.3f} | {m.get('n_train_drone', 0)} | {t:.1f} |")
rows += ["", "3DGS train time is laptop A's train_gs.py `minutes` (training + eval); NeRF is training only."]
open(os.path.join(R, "comparison.md"), "w").write("\n".join(rows) + "\n")
print("\n".join(rows))

# 2x2 rising-orbit video
vids = [os.path.join(R, run, "orbit_ascend.mp4") for run, _, _ in RUNS]
if all(os.path.exists(v) for v in vids):
    readers = [imageio.get_reader(v) for v in vids]
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    w = imageio.get_writer(os.path.join(R, "comparison_ascend.mp4"), fps=30, codec="libx264", quality=8, macro_block_size=1)
    for frames in zip(*readers):
        tiles = []
        for img, (_, meth, data) in zip(frames, RUNS):
            t = Image.fromarray(img).resize((800, 450), Image.LANCZOS)
            d = ImageDraw.Draw(t); d.rectangle([0, 0, 800, 40], fill=(0, 0, 0)); d.text((12, 6), f"{meth}: {data}", fill=(255, 255, 255), font=font)
            tiles.append(np.asarray(t))
        w.append_data(np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    w.close()
    print("wrote results/comparison_ascend.mp4")
else:
    print("comparison video skipped, missing:", [v for v in vids if not os.path.exists(v)])
