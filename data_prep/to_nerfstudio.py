"""Convert a prepared dataset (dataset.json) into nerfstudio transforms.json.

The dataset produced by prepare_dataset.py is already undistorted to a pinhole
camera and carries per-image intrinsics, so this is a pure format conversion
plus the coordinate-system flip.

Coordinate systems: COLMAP stores world-to-camera with +X right, +Y down,
+Z forward. nerfstudio wants camera-to-world with +X right, +Y UP, +Z BACK.
So we invert the pose and negate the second and third columns. Getting this
wrong yields a model that trains to a plausible loss and renders nonsense, so
it is worth checking one frame by eye before launching a long run.

Person masks are carried across: nerfstudio treats a nonzero mask pixel as
"use this pixel", which matches how make_masks.py writes them (255 = keep).
"""
import argparse
import json
import os

import numpy as np


def qvec2rotmat(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir with dataset.json")
    ap.add_argument("--out", default=None, help="defaults to <data>/transforms.json")
    ap.add_argument("--no-masks", action="store_true")
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data, "dataset.json"), encoding="utf-8"))
    mask_dir = os.path.join(a.data, "masks")
    use_masks = (not a.no_masks) and os.path.isdir(mask_dir)

    frames = []
    for f in meta["frames"]:
        R = qvec2rotmat(f["qvec"])
        t = np.array(f["tvec"], dtype=np.float64)
        c2w = np.eye(4)
        c2w[:3, :3] = R.T
        c2w[:3, 3] = -R.T @ t
        # COLMAP (+Y down, +Z forward) -> nerfstudio (+Y up, +Z back)
        c2w[:3, 1] *= -1.0
        c2w[:3, 2] *= -1.0

        rec = {
            "file_path": "images/" + f["file"],
            "transform_matrix": [[float(v) for v in row] for row in c2w],
            "fl_x": float(f["fx"]), "fl_y": float(f["fy"]),
            "cx": float(f["cx"]), "cy": float(f["cy"]),
            "w": int(f["w"]), "h": int(f["h"]),
            "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
        }
        if use_masks:
            mp = os.path.join(mask_dir, f["file"].replace(".jpg", ".png"))
            if os.path.exists(mp):
                rec["mask_path"] = "masks/" + f["file"].replace(".jpg", ".png")
        frames.append(rec)

    out = {
        "camera_model": "OPENCV",
        "orientation_override": "none",
        "frames": frames,
        # carried through so the camera-path tool can rebuild the same orbit
        "cvp_meta": {
            "scene_id": meta.get("scene_id"),
            "label": meta.get("label"),
            "up": meta.get("up"),
            "center": meta.get("center"),
            "e1": meta.get("e1"), "e2": meta.get("e2"),
            "median_radius": meta.get("median_radius"),
            "arc_start": meta.get("arc_start"),
            "arc_deg": meta.get("arc_deg"),
        },
    }
    path = a.out or os.path.join(a.data, "transforms.json")
    json.dump(out, open(path, "w"), indent=1)
    print("wrote %s: %d frames, masks=%s" % (path, len(frames), use_masks))


if __name__ == "__main__":
    main()
