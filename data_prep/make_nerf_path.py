"""Build a nerfstudio camera-path JSON matching our coverage-fitted orbit.

Rendering NeRF along the same path as the splat is what makes the two
comparable, so this reuses the exact orbit logic from render_orbit.py rather
than reimplementing it: same focus point, same radius, same arc, and the same
rule that an arc under 350 degrees sweeps out and back instead of circling
through a side with no photographs.

The one subtlety is nerfstudio's dataparser transform. After training,
outputs/<run>/dataparser_transforms.json holds a 3x4 "transform" and a
"scale" that nerfstudio applied to the poses it was given. A camera path must
live in that same transformed space, so pass that file with --dataparser.
Its transform already contains the COLMAP axis convention - do not also apply
the y/z flip to it, or the path comes out mirrored.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
import numpy as np

ro = paths.numpy_only_render_orbit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir (dataset.json)")
    ap.add_argument("--out", required=True, help="camera path json to write")
    ap.add_argument("--dataparser", default=None,
                    help="outputs/<run>/dataparser_transforms.json")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--mode", choices=["orbit", "ascend"], default="orbit")
    ap.add_argument("--radius-scale", type=float, default=1.0)
    ap.add_argument("--obj-quantile", type=float, default=0.45)
    ap.add_argument("--crop-radius-frac", type=float, default=2.0)
    ap.add_argument("--orbit-clearance", type=float, default=1.35)
    ap.add_argument("--target-lift", type=float, default=0.12)
    ap.add_argument("--fov-margin", type=float, default=1.25)
    ap.add_argument("--elev", type=float, default=None)
    ap.add_argument("--elev-extrap", type=float, default=18.0)
    a = ap.parse_args()

    meta = json.load(open(os.path.join(a.data, "dataset.json"), encoding="utf-8"))
    pts = np.load(os.path.join(a.data, "points.npz"))
    xyz = pts["xyz"].astype(np.float64)

    center = np.array(meta["center"], dtype=np.float64)
    fp = ro.focus_point(meta["frames"], center)
    if np.all(np.isfinite(fp)):
        center = fp
    meta = dict(meta)
    meta["center"] = [float(v) for v in center]

    d = np.linalg.norm(xyz - center, axis=1)
    obj_radius = float(np.quantile(d, a.obj_quantile))

    elevs = np.array([f["elev"] for f in meta["frames"]], dtype=np.float64)
    elev_base = a.elev if a.elev is not None else float(np.median(elevs))
    elev_base = float(np.clip(elev_base, -5.0, 45.0))
    elev_top = min(float(np.percentile(elevs, 95)) + a.elev_extrap, 35.0)
    elev_top = max(elev_top, elev_base)

    eff_scale = a.radius_scale
    if a.crop_radius_frac > 0:
        want = a.crop_radius_frac * obj_radius * a.orbit_clearance
        base = float(meta["median_radius"]) * a.radius_scale
        if want > base:
            eff_scale = want / max(float(meta["median_radius"]), 1e-9)

    viewmats, az, elev, target = ro.build_path(
        meta, a.frames, a.mode, eff_scale, elev_base, elev_top,
        a.target_lift, obj_radius)

    T = np.eye(4)
    scale = 1.0
    if a.dataparser and os.path.exists(a.dataparser):
        dp = json.load(open(a.dataparser, encoding="utf-8"))
        T[:3, :4] = np.array(dp["transform"], dtype=np.float64)
        scale = float(dp.get("scale", 1.0))
        print("applied dataparser transform, scale %.5f" % scale)
    else:
        print("WARNING: no dataparser_transforms.json given; the path will be "
              "in raw COLMAP space and will not line up with a trained model.")

    cam0 = -viewmats[0][:3, :3].T @ viewmats[0][:3, 3]
    dist0 = float(np.linalg.norm(cam0 - target))
    fy = (a.height / 2.0) / max(obj_radius * a.fov_margin / max(dist0, 1e-6), 1e-6)
    fy = min(fy, 4.0 * a.height)
    vfov = 2.0 * math.degrees(math.atan((a.height / 2.0) / fy))

    path = []
    for vm in viewmats:
        c2w = np.eye(4)
        c2w[:3, :3] = vm[:3, :3].T
        c2w[:3, 3] = -vm[:3, :3].T @ vm[:3, 3]
        # COLMAP -> nerfstudio axis convention
        c2w[:3, 1] *= -1.0
        c2w[:3, 2] *= -1.0
        # into the space nerfstudio actually trained in
        c2w = T @ c2w
        c2w[:3, 3] *= scale
        path.append({
            "camera_to_world": [float(v) for v in c2w.reshape(-1)],
            "fov": float(vfov),
            "aspect": float(a.width) / float(a.height),
        })

    out = {
        "camera_type": "perspective",
        "render_height": a.height,
        "render_width": a.width,
        "fps": a.fps,
        "seconds": float(a.frames) / float(a.fps),
        "is_cycle": bool(float(meta.get("arc_deg", 0)) >= 350.0),
        "smoothness_value": 0.0,
        "camera_path": path,
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote %s: %d frames, vfov %.1f deg, arc %.0f deg (%s)"
          % (a.out, len(path), vfov, meta.get("arc_deg", -1), a.mode))


if __name__ == "__main__":
    main()
