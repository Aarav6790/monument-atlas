"""All 20 splat models (models/gs/<name>.ply) -> website/public/<name>.splat.wasm + <name>.json.

Record format: origin at the photographers' focus point,
+Y = gravity up, monument radius (q45 of SfM point distances) = 1, crop and size filters, top-N by opacity x size.
Coverage frame per monument:
  sites with a training dataset on disk -> data/sites/<name>/dataset.json + points.npz
  otherwise -> rebuilt from public MegaScenes poses with the same selection code (data/coverage_meta/<name>.json,
  written by meta_from_poses.py)
"""
import json, os, sys, types
import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402
focus_point = paths.numpy_only_render_orbit().focus_point

CAP = int(os.environ.get("SPLAT_CAP", 300000))
MIN_OP = float(os.environ.get("MIN_OP", 0.12))
SKY_SIZE = float(os.environ.get("SKY_SIZE", 0.006))  # 0 disables the sky filter
OUT = str(paths.WEB); os.makedirs(OUT, exist_ok=True)


def load_meta(name):
    site = paths.SITES / name
    if (site / "dataset.json").exists():
        meta = json.load(open(site / "dataset.json", encoding="utf-8"))
        pts = np.load(site / "points.npz")["xyz"]
    else:
        meta = json.load(open(paths.COVERAGE_META / (name + ".json")))
        pts = np.load(paths.COVERAGE_META / (name + "_points.npz"))["xyz"]
    return meta, pts.astype(np.float64)


def qrot(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def convert(name):
    meta, pts = load_meta(name)
    c = focus_point(meta["frames"], np.array(meta["center"], float))
    if not np.all(np.isfinite(c)):
        c = np.array(meta["center"], float)
    obj_r = float(np.quantile(np.linalg.norm(pts - c, axis=1), 0.45))
    up = np.array(meta["up"], float); up /= np.linalg.norm(up)
    e1 = np.array(meta["e1"], float); e1 -= up * (e1 @ up); e1 /= np.linalg.norm(e1)
    A = np.stack([e1, up, np.cross(e1, up)])
    s = 1.0 / obj_r
    r_pts = np.linalg.norm(pts - c, axis=1) / obj_r
    CROP = float(np.clip(np.quantile(r_pts, 0.9) * 1.1, 1.4, 2.0))

    v = PlyData.read(paths.GS_MODELS / (name + ".ply"))["vertex"].data
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    p = (xyz - c) @ A.T * s
    scl = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)) * s
    op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
    keep = (np.linalg.norm(p, axis=1) <= CROP) & (op > MIN_OP) & (scl.max(1) < 0.12)
    # sky blobs: large, pale, bluish-or-grey splats. Marble surfaces are bright too but made of small splats.
    dc_all = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1).astype(np.float64)
    col = np.clip(0.5 + 0.28209479 * dc_all, 0, 1)
    mx_, mn_ = col.max(1), col.min(1); sat = (mx_ - mn_) / np.maximum(mx_, 1e-6)
    pale = (mx_ > 0.55) & (sat < 0.35) & (col[:, 2] >= col[:, 0] - 0.03)
    blue = (col[:, 2] > col[:, 0] + 0.08) & (col[:, 2] >= col[:, 1])
    sky = (scl.max(1) > SKY_SIZE) & (pale | blue)
    if SKY_SIZE > 0:
        keep &= ~sky
    imp = op * np.exp(np.log(scl + 1e-12).sum(1))
    idx = np.where(keep)[0]; idx = idx[np.argsort(-imp[idx])][:CAP]; n = len(idx)
    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)[idx].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    qn = (Rotation.from_matrix(A) * Rotation.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
    qn *= np.sign(qn[:, :1] + 1e-12)
    dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)[idx]
    rgb = np.clip(0.5 + 0.28209479 * dc, 0, 1)
    rec = np.zeros(n, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
    rec["p"] = p[idx]; rec["s"] = scl[idx]
    rec["c"][:, :3] = np.round(rgb * 255); rec["c"][:, 3] = np.round(op[idx] * 255)
    rec["q"] = np.clip(np.round(qn * 128 + 128), 0, 255)
    rec.tofile(os.path.join(OUT, name + ".splat.wasm"))  # raw records; .wasm so the artifact host serves it as binary

    th = []
    for f in meta["frames"]:
        R = qrot(np.array(f["qvec"], float)); C = -R.T @ np.array(f["tvec"], float); d = A @ (C - c)
        th.append(round(float(np.degrees(np.arctan2(d[0], d[2]))), 1))
    elev = float(np.clip(np.median([f["elev"] for f in meta["frames"]]), -5, 45))
    # frame the monument's real height: target at mid-height, distance so the whole height fits a 50 deg view
    pv = (pts - c) @ A.T * s
    core = np.linalg.norm(pv[:, [0, 2]], axis=1) <= 1.0
    ylo, yhi = (np.quantile(pv[core, 1], [0.02, 0.995]) if core.sum() > 50 else (-0.5, 0.5))
    target_y = float(np.clip((ylo + yhi) / 2, -0.3, 2.5))
    half = max((yhi - ylo) / 2, 1.0) * 1.15
    dist = float(max(2.7, CROP * 1.7, half / np.tan(np.radians(25))))
    info = {"n": n, "target_y": round(target_y, 3), "arc_deg": float(meta["arc_deg"]), "photo_theta": th, "start_elev": elev,
            "start_dist": round(dist, 2), "crop": round(CROP, 2), "near_margin": round(max(1.15, CROP * 0.85), 2),
            "n_photos": len(meta["frames"])}
    json.dump(info, open(os.path.join(OUT, name + ".json"), "w"))
    print(f"{name:36s} {len(xyz):8d} -> {n:7d} splats {n*32/1e6:5.1f} MB  arc {meta['arc_deg']:.0f}  crop {CROP:.2f}", flush=True)


if __name__ == "__main__":
    names = sys.argv[1:] or sorted(m["key"] for m in paths.monuments())
    for nm in names:
        if os.path.exists(os.path.join(OUT, nm + ".splat.wasm")) and len(sys.argv) == 1:
            continue
        convert(nm)
