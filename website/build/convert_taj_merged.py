"""The merged Taj model (tourist + drone, its own SfM frame; models/gs/Taj_Mahal_Merged.ply)
-> website/public/Taj_Mahal.splat.wasm + Taj_Mahal.json.

The merged model is not in the MegaScenes frame, so the viewer frame is built from the model itself:
ground plane -> +Y up (ground at y=0), origin under the main dome, scale so the dome top is DOME_H units high.
Crops: complex radius, a height cap over the mausoleum footprint, a lower cap elsewhere (removes the cloud blobs).
The far bank of the Yamuna (z > 4.5, behind the mausoleum) is cropped.
"""
import json, os, sys
import numpy as np, open3d as o3d
from plyfile import PlyData
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402
SRC = str(paths.GS_MODELS / "Taj_Mahal_Merged.ply")
OUT = str(paths.WEB)
DOME_H = 2.0          # viewer units for the dome top
R_COMPLEX = 11.0      # keep splats within this horizontal radius
FOOT = 2.3            # mausoleum + minarets footprint radius
CAP_IN, CAP_OUT = 2.6, 1.15
CAP = int(os.environ.get("SPLAT_CAP", 450000))
MIN_OP = 0.12

v = PlyData.read(SRC)["vertex"].data
xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
op = 1 / (1 + np.exp(-v["opacity"].astype(np.float64)))
lsc = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], 1).astype(np.float64)

# 1. ground plane on solid splats
pc = o3d.geometry.PointCloud(); pc.points = o3d.utility.Vector3dVector(xyz[op > 0.5])
pc = pc.voxel_down_sample(0.05)
(a_, b_, c_, d_), _ = pc.segment_plane(0.05, 3, 5000)
n = np.array([a_, b_, c_]); nn = np.linalg.norm(n); n /= nn; d_ /= nn
h = xyz @ n + d_
if np.quantile(h[op > 0.5], 0.995) < -np.quantile(h[op > 0.5], 0.005):  # monument should rise on the +side
    n, d_, h = -n, -d_, -h
up = n
e1 = np.cross(up, [0, 0, 1.0]); e1 /= np.linalg.norm(e1); e3 = np.cross(e1, up)
A = np.stack([e1, up, e3])
Y = xyz @ A.T; Y[:, 1] = h

# 2. main dome: the horizontal cell with the most solid splats in the upper band (floaters are sparse)
solid = (op > 0.5) & (np.exp(lsc).max(1) < 0.08) & (h < 2.2) & (h > -0.5)  # below the cloud layer (~2-2.6 in model units)
band = solid & (h > 0.8)
cell = 0.4
ij = np.floor(Y[band][:, [0, 2]] / cell).astype(int)
keys, cnt = np.unique(ij, axis=0, return_counts=True)
k = int(np.argmax(cnt)); dome_xz = (keys[k] + 0.5) * cell
print("top band cells (count, xz):", [(int(c), tuple(np.round((kk + 0.5) * cell, 1))) for c, kk in sorted(zip(cnt, keys), key=lambda z: -z[0])[:5]])
near = solid & (np.hypot(Y[:, 0] - dome_xz[0], Y[:, 2] - dome_xz[1]) < 0.8)
dome_top = float(np.quantile(Y[near, 1], 0.995))
hi = near & (Y[:, 1] > 0.6 * dome_top)
ctr = np.array([np.median(Y[hi, 0]), np.median(Y[hi, 2])])
s = DOME_H / dome_top
print(f"plane n={np.round(n,3)}  dome at {np.round(ctr,2)} top {dome_top:.2f} -> scale {s:.3f}")

p = Y.copy(); p[:, 0] -= ctr[0]; p[:, 2] -= ctr[1]; p *= s
scl = np.exp(lsc) * s
rxz = np.hypot(p[:, 0], p[:, 2])
cap = np.where(rxz < FOOT, CAP_IN, CAP_OUT)
keep = (rxz < R_COMPLEX) & (p[:, 2] < 4.5) & (p[:, 1] > -0.35) & (p[:, 1] < cap) & (op > MIN_OP) & (scl.max(1) < 0.25)
dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1).astype(np.float64)
col = np.clip(0.5 + 0.28209479 * dc, 0, 1)
mx_, mn_ = col.max(1), col.min(1); sat = (mx_ - mn_) / np.maximum(mx_, 1e-6)
pale = (mx_ > 0.55) & (sat < 0.35) & (col[:, 2] >= col[:, 0] - 0.03)
blue = (col[:, 2] > col[:, 0] + 0.08) & (col[:, 2] >= col[:, 1])
sky = (scl.max(1) > 0.03) & (pale | blue) & ((rxz > FOOT) | (p[:, 1] > DOME_H * 1.02)) & (p[:, 1] > 0.5)
keep &= ~sky
imp = op * np.exp(np.log(scl + 1e-12).sum(1)) ** (1 / 3)
idx = np.where(keep)[0]; idx = idx[np.argsort(-imp[idx])][:CAP]; N = len(idx)

q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], 1)[idx].astype(np.float64)
q /= np.linalg.norm(q, axis=1, keepdims=True)
Rm = A.copy()
if np.linalg.det(Rm) < 0: raise SystemExit("left-handed frame")
qn = (Rotation.from_matrix(Rm) * Rotation.from_quat(q[:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]]
qn *= np.sign(qn[:, :1] + 1e-12)
rec = np.zeros(N, dtype=[("p", "<f4", 3), ("s", "<f4", 3), ("c", "u1", 4), ("q", "u1", 4)])
rec["p"] = p[idx]; rec["s"] = scl[idx]
rec["c"][:, :3] = np.round(col[idx] * 255); rec["c"][:, 3] = np.round(op[idx] * 255)
rec["q"] = np.clip(np.round(qn * 128 + 128), 0, 255)
rec.tofile(os.path.join(OUT, "Taj_Mahal.splat.wasm"))
info = {"n": N, "target_y": 0.8, "arc_deg": 360.0, "photo_theta": [], "aerial": True,
        "start_theta": 180, "start_elev": 28.0, "start_dist": 5.5, "min_dist": 1.2, "max_dist": 18.0,
        "crop": R_COMPLEX, "near_margin": 60.0, "n_photos": None,
        "source": "laptop A merged tourist + drone model"}
json.dump(info, open(os.path.join(OUT, "Taj_Mahal.json"), "w"))
print(f"{len(xyz)} -> {N} splats, {N*32/1e6:.1f} MB; kept {keep.sum()} before cap; sky removed {int((sky & (rxz < R_COMPLEX)).sum())}")
np.save(str(paths.OUTPUTS / "Taj_Mahal_Merged_preview.npy"), np.c_[p[idx], col[idx]].astype(np.float32))
