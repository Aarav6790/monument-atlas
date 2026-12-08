"""Geometry + viewpoint-coverage analysis for a cached MegaScenes model.

The point of this module is to answer, from the COLMAP poses alone, whether a
scene can support a full 360 degree orbit: it estimates a gravity-up axis and a
robust monument centre, then measures how the registered cameras are spread in
azimuth around that centre.
"""
import json
import numpy as np


def load_scene(npz_path):
    d = np.load(npz_path, allow_pickle=True)
    out = {k: d[k] for k in d.files if k != "allow_pickle"}
    out["cameras"] = json.loads(str(out["cameras_json"]))
    return out


def qvec2rotmat_batch(q):
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * y * y - 2 * z * z
    R[:, 0, 1] = 2 * x * y - 2 * z * w
    R[:, 0, 2] = 2 * x * z + 2 * y * w
    R[:, 1, 0] = 2 * x * y + 2 * z * w
    R[:, 1, 1] = 1 - 2 * x * x - 2 * z * z
    R[:, 1, 2] = 2 * y * z - 2 * x * w
    R[:, 2, 0] = 2 * x * z - 2 * y * w
    R[:, 2, 1] = 2 * y * z + 2 * x * w
    R[:, 2, 2] = 1 - 2 * x * x - 2 * y * y
    return R


def camera_frame(scene):
    """Camera centres, viewing directions and local up axes in world coords."""
    R = qvec2rotmat_batch(scene["qvec"])
    t = scene["tvec"]
    centers = -np.einsum("nij,nj->ni", np.transpose(R, (0, 2, 1)), t)
    # COLMAP camera looks down +Z, with +Y pointing down in the image
    fwd = R[:, 2, :]
    up = -R[:, 1, :]
    return centers, fwd, up, R


def estimate_up(cam_up):
    """Gravity-up from the consensus of per-camera up axes (tourists hold level)."""
    u = cam_up / np.linalg.norm(cam_up, axis=1, keepdims=True)
    mean = u.mean(axis=0)
    mean /= np.linalg.norm(mean)
    # one re-weighting pass to shake off tilted/rolled outliers
    w = np.clip(u @ mean, 0, None) ** 2
    mean = (u * w[:, None]).sum(axis=0)
    mean /= np.linalg.norm(mean)
    consistency = float(np.mean(u @ mean))
    return mean, consistency


def robust_center(xyz, track_len, min_track=4, keep=0.70):
    """Monument centre: median of well-observed points, trimmed of outliers."""
    m = track_len >= min_track
    p = xyz[m] if m.sum() > 500 else xyz
    c = np.median(p, axis=0)
    d = np.linalg.norm(p - c, axis=1)
    thr = np.quantile(d, keep)
    inner = p[d <= thr]
    return inner.mean(axis=0), inner, float(np.quantile(d, 0.5))


def plane_basis(up):
    a = np.array([1.0, 0, 0])
    if abs(np.dot(a, up)) > 0.9:
        a = np.array([0.0, 1.0, 0])
    e1 = a - np.dot(a, up) * up
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    return e1, e2


def analyse(scene, min_pts3d=30, nbins=36):
    centers, fwd, cam_up, R = camera_frame(scene)
    up, up_consist = estimate_up(cam_up)
    center, inner, med_r = robust_center(
        scene["pts_xyz"].astype(np.float64), scene["pts_tracklen"])
    e1, e2 = plane_basis(up)

    rel = centers - center
    h = rel @ up
    x = rel @ e1
    y = rel @ e2
    radius = np.hypot(x, y)
    az = np.degrees(np.arctan2(y, x)) % 360.0
    elev = np.degrees(np.arctan2(h, np.maximum(radius, 1e-9)))

    # does the camera actually look toward the monument?
    to_c = -rel / np.maximum(np.linalg.norm(rel, axis=1, keepdims=True), 1e-9)
    look = np.einsum("ni,ni->n", fwd, to_c)

    n3d = scene["n_points3D"]
    usable = (n3d >= min_pts3d) & (look > 0.3) & np.isfinite(az)

    bins = np.floor(az / (360.0 / nbins)).astype(int) % nbins
    hist = np.bincount(bins[usable], minlength=nbins)

    occ1 = int((hist >= 1).sum())
    occ3 = int((hist >= 3).sum())
    occ5 = int((hist >= 5).sum())
    p = hist / max(hist.sum(), 1)
    nz = p[p > 0]
    entropy = float(-(nz * np.log(nz)).sum() / np.log(nbins)) if len(nz) else 0.0

    # largest contiguous angular gap with no usable image
    step = 360.0 / nbins
    if occ1 == 0:
        max_gap = 360.0
    elif occ1 == nbins:
        max_gap = 0.0
    else:
        occ = hist >= 1
        doubled = np.concatenate([occ, occ])
        gap, best = 0, 0
        for v in doubled:
            gap = 0 if v else gap + 1
            best = max(best, gap)
        max_gap = min(best, nbins) * step

    return {
        "n_images": int(len(centers)),
        "n_usable": int(usable.sum()),
        "up": up, "up_consistency": up_consist,
        "center": center, "median_point_radius": med_r,
        "e1": e1, "e2": e2,
        "az": az, "elev": elev, "radius": radius, "height": h,
        "look": look, "usable": usable, "hist": hist, "nbins": nbins,
        "bins_occupied": occ1, "bins_ge3": occ3, "bins_ge5": occ5,
        "az_entropy": entropy, "max_gap_deg": float(max_gap),
        "centers": centers, "fwd": fwd,
        "coverage_score": round(100.0 * (0.5 * occ3 / nbins + 0.3 * entropy
                                         + 0.2 * (1 - max_gap / 360.0)), 1),
    }
