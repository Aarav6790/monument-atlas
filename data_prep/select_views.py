"""Azimuth x elevation balanced view selection for a MegaScenes scene.

Selecting images by raw track count silently favours whichever side of a
monument tourists photograph most, and it also throws away the rare aerial
shots. The result reconstructs one facade well and nothing else, which is
exactly the failure we are fixing.

This module instead:
  1. scores every registered image on how well it frames the monument,
  2. buckets images by azimuth around the monument's own gravity-up axis and
     by elevation band (ground / raised / high / aerial),
  3. fills those buckets with a two-stage water-filling quota, so the chosen
     set is spread around the building AND keeps a reserved share of aerial
     views instead of discarding them,
  4. suppresses near-duplicate viewpoints inside each bucket,
  5. reports the widest azimuth arc the data can actually support, so the
     camera path is fitted to real coverage rather than assuming 360 degrees.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import coverage as cov

# Elevation band edges in degrees, measured at the monument centre.
# "aerial" is where drone / tower / rooftop shots land.
BAND_EDGES = [-35.0, 12.0, 30.0, 50.0, 85.0]
BAND_NAMES = ["ground", "raised", "high", "aerial"]


def rank_norm(x):
    """Rank-normalise to [0,1]; robust to the heavy tails in track counts."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return x
    order = np.argsort(np.argsort(x))
    return order / max(len(x) - 1, 1)


def project(points, R, t, cam):
    """Project world points into one image. Returns (uv, in_front_mask)."""
    Xc = points @ R.T + t
    z = Xc[:, 2]
    ok = z > 1e-6
    xy = np.zeros((len(points), 2))
    xy[ok] = Xc[ok, :2] / z[ok, None]
    model, p = cam["model"], cam["params"]
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k = p[0], p[1], p[2], p[3]
        r2 = (xy ** 2).sum(axis=1)
        s = 1.0 + k * r2
        u = f * xy[:, 0] * s + cx
        v = f * xy[:, 1] * s + cy
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = p[0], p[1], p[2], p[3], p[4]
        r2 = (xy ** 2).sum(axis=1)
        s = 1.0 + k1 * r2 + k2 * r2 * r2
        u = f * xy[:, 0] * s + cx
        v = f * xy[:, 1] * s + cy
    elif model == "SIMPLE_PINHOLE":
        f, cx, cy = p[0], p[1], p[2]
        u = f * xy[:, 0] + cx
        v = f * xy[:, 1] + cy
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        u = fx * xy[:, 0] + cx
        v = fy * xy[:, 1] + cy
    elif model in ("OPENCV", "FULL_OPENCV"):
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        k1, k2, p1, p2 = p[4], p[5], p[6], p[7]
        xx, yy = xy[:, 0], xy[:, 1]
        r2 = xx * xx + yy * yy
        s = 1.0 + k1 * r2 + k2 * r2 * r2
        xd = xx * s + 2 * p1 * xx * yy + p2 * (r2 + 2 * xx * xx)
        yd = yy * s + p1 * (r2 + 2 * yy * yy) + 2 * p2 * xx * yy
        u = fx * xd + cx
        v = fy * yd + cy
    else:
        f = p[0]
        cx = p[1] if len(p) > 1 else 0.0
        cy = p[2] if len(p) > 2 else 0.0
        u = f * xy[:, 0] + cx
        v = f * xy[:, 1] + cy
    return np.stack([u, v], axis=1), ok


def framing_stats(scene, geo, n_sample=4000, seed=0):
    """Per-image: fraction of the monument in frame, and how much it fills it."""
    rng = np.random.default_rng(seed)
    xyz = scene["pts_xyz"].astype(np.float64)
    tl = scene["pts_tracklen"]
    center = geo["center"]
    d = np.linalg.norm(xyz - center, axis=1)
    core = (tl >= 4) & (d <= np.quantile(d, 0.75))
    pts = xyz[core] if core.sum() > 200 else xyz
    if len(pts) > n_sample:
        pts = pts[rng.choice(len(pts), n_sample, replace=False)]

    R = cov.qvec2rotmat_batch(scene["qvec"])
    t = scene["tvec"]
    cams = scene["cameras"]
    cam_ids = scene["camera_id"]

    n = len(R)
    frac_in = np.zeros(n)
    fill = np.zeros(n)
    for i in range(n):
        cam = cams.get(str(int(cam_ids[i])))
        if cam is None:
            continue
        uv, ok = project(pts, R[i], t[i], cam)
        if ok.sum() < 10:
            continue
        W, H = cam["width"], cam["height"]
        u, v = uv[ok, 0], uv[ok, 1]
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        frac_in[i] = float(inside.mean())
        if inside.sum() >= 10:
            uu, vv = u[inside], v[inside]
            bw = np.percentile(uu, 97.5) - np.percentile(uu, 2.5)
            bh = np.percentile(vv, 97.5) - np.percentile(vv, 2.5)
            fill[i] = float(np.clip((bw * bh) / float(W * H), 0.0, 1.0))
    return frac_in, fill


def waterfill(counts, total):
    """Give every non-empty bin as equal a share of `total` as it can absorb."""
    counts = np.asarray(counts, dtype=np.int64)
    alloc = np.zeros_like(counts)
    remaining = int(total)
    if remaining <= 0:
        return alloc
    while remaining > 0:
        need = counts - alloc
        idx = np.where(need > 0)[0]
        if len(idx) == 0:
            break
        share = max(remaining // len(idx), 1)
        progressed = False
        for b in idx:
            give = int(min(share, counts[b] - alloc[b], remaining))
            if give <= 0:
                continue
            alloc[b] += give
            remaining -= give
            progressed = True
            if remaining <= 0:
                break
        if not progressed:
            break
    return alloc


def elevation_band(elev):
    """Map elevation (deg) to a band index, or -1 if outside all bands."""
    b = np.full(len(elev), -1, dtype=int)
    for i in range(len(BAND_EDGES) - 1):
        m = (elev >= BAND_EDGES[i]) & (elev < BAND_EDGES[i + 1])
        b[m] = i
    return b


def widest_arc(hist, min_count=1):
    """Widest contiguous azimuth arc (wrap-around) that has coverage."""
    nb = len(hist)
    occ = hist >= min_count
    if occ.all():
        return 0.0, 360.0, 360.0
    if not occ.any():
        return 0.0, 0.0, 0.0
    best_len, best_start = 0, 0
    for s in range(nb):
        if not occ[s]:
            continue
        L = 0
        while L < nb and occ[(s + L) % nb]:
            L += 1
        if L > best_len:
            best_len, best_start = L, s
    step = 360.0 / nb
    return best_start * step, ((best_start + best_len) % nb) * step, best_len * step


def _pick_from_cells(order_idx, alloc, cell_of, centers, fwd, tau_pos, cos_tau,
                     already):
    """Greedy pick per cell, rejecting near-duplicate viewpoints."""
    chosen = []
    taken = dict()
    sel = list(already)
    for i in order_idx:
        c = cell_of[i]
        if c < 0:
            continue
        if taken.get(c, 0) >= alloc[c]:
            continue
        dup = False
        for j in sel:
            if (np.linalg.norm(centers[i] - centers[j]) < tau_pos
                    and float(fwd[i] @ fwd[j]) > cos_tau):
                dup = True
                break
        if dup:
            continue
        taken[c] = taken.get(c, 0) + 1
        chosen.append(i)
        sel.append(i)
    return chosen


def select(scene, geo, target=350, nbins=36, min_pts3d=60, min_frac_in=0.20,
           dup_pos_frac=0.015, dup_dir_deg=4.0, aerial_share=0.22,
           cap_factor=2.0, weights=None):
    """Choose ~`target` images spread over azimuth, with aerial views reserved."""
    w = weights or {"track": 0.32, "frac_in": 0.26, "fill": 0.22,
                    "res": 0.12, "radius": 0.08}
    frac_in, fill = framing_stats(scene, geo)

    cams = scene["cameras"]
    cam_ids = scene["camera_id"]
    res = np.array(
        [float(cams[str(int(c))]["width"] * cams[str(int(c))]["height"])
         if str(int(c)) in cams else 0.0 for c in cam_ids])

    radius, elev, az = geo["radius"], geo["elev"], geo["az"]
    pos_r = radius[radius > 0]
    med_r = float(np.median(pos_r)) if len(pos_r) else 1.0
    radius_pen = -np.abs(np.log(np.maximum(radius, 1e-6) / max(med_r, 1e-6)))

    score = (w["track"] * rank_norm(scene["n_points3D"])
             + w["frac_in"] * rank_norm(frac_in)
             + w["fill"] * rank_norm(fill)
             + w["res"] * rank_norm(res)
             + w["radius"] * rank_norm(radius_pen))

    band = elevation_band(elev)
    eligible = (geo["usable"] & (scene["n_points3D"] >= min_pts3d)
                & (frac_in >= min_frac_in) & (band >= 0))
    if eligible.sum() < max(target // 3, 40):
        eligible = (geo["usable"] & (scene["n_points3D"] >= max(min_pts3d // 3, 15))
                    & (band >= 0))

    azbin = np.floor(az / (360.0 / nbins)).astype(int) % nbins
    is_aerial = band >= 2  # "high" and "aerial" bands

    centers, fwd = geo["centers"], geo["fwd"]
    tau_pos = dup_pos_frac * max(med_r, 1e-6)
    cos_tau = float(np.cos(np.radians(dup_dir_deg)))

    # Cap any single azimuth bin so a popular facade cannot soak up the whole
    # budget with near-duplicates. Hitting the cap means we deliberately train
    # on fewer images rather than on 90 copies of the same front view.
    n_occ = max(int(np.unique(azbin[eligible]).size), 1)
    max_per_bin = max(3, int(np.ceil(cap_factor * target / n_occ)))

    # ---- stage B first: reserve the scarce aerial views -------------------
    elig_air = eligible & is_aerial
    air_target = int(round(target * aerial_share))
    counts_air = np.minimum(
        np.array([int(((azbin == b) & elig_air).sum()) for b in range(nbins)]),
        max_per_bin)
    alloc_air = waterfill(counts_air, min(air_target, int(counts_air.sum())))
    order_air = np.where(elig_air)[0]
    order_air = order_air[np.argsort(-score[order_air])]
    cell_air = np.where(elig_air, azbin, -1)
    chosen_air = _pick_from_cells(order_air, alloc_air, cell_air, centers, fwd,
                                  tau_pos, cos_tau, [])

    # ---- stage A: spread the rest over azimuth at lower elevations --------
    elig_gnd = eligible & (~is_aerial)
    gnd_target = target - len(chosen_air)
    air_taken = np.bincount(azbin[np.array(chosen_air, dtype=int)],
                            minlength=nbins) if chosen_air else np.zeros(nbins, int)
    counts_gnd = np.minimum(
        np.array([int(((azbin == b) & elig_gnd).sum()) for b in range(nbins)]),
        np.maximum(max_per_bin - air_taken, 0))
    alloc_gnd = waterfill(counts_gnd, min(gnd_target, int(counts_gnd.sum())))
    order_gnd = np.where(elig_gnd)[0]
    order_gnd = order_gnd[np.argsort(-score[order_gnd])]
    cell_gnd = np.where(elig_gnd, azbin, -1)
    chosen_gnd = _pick_from_cells(order_gnd, alloc_gnd, cell_gnd, centers, fwd,
                                  tau_pos, cos_tau, chosen_air)

    chosen = list(chosen_air) + list(chosen_gnd)

    # ---- top-up if dedupe left us short, but never past the per-bin cap ---
    if len(chosen) < target:
        have = set(int(i) for i in chosen)
        per_bin = np.bincount(azbin[np.array(sorted(have), dtype=int)],
                              minlength=nbins) if have else np.zeros(nbins, int)
        rest = np.where(eligible)[0]
        rest = rest[np.argsort(-score[rest])]
        for i in rest:
            if len(chosen) >= target:
                break
            i = int(i)
            if i in have:
                continue
            b = azbin[i]
            if per_bin[b] >= max_per_bin:
                continue
            chosen.append(i)
            have.add(i)
            per_bin[b] += 1

    chosen = np.array(sorted(int(i) for i in chosen), dtype=int)
    sel_hist = np.bincount(azbin[chosen], minlength=nbins)
    avail_hist = np.bincount(azbin[eligible], minlength=nbins)
    a0, a1, arc = widest_arc(sel_hist, 1)

    band_counts_all = {BAND_NAMES[i]: int((band[eligible] == i).sum())
                       for i in range(len(BAND_NAMES))}
    band_counts_sel = {BAND_NAMES[i]: int((band[chosen] == i).sum())
                       for i in range(len(BAND_NAMES))}

    return {
        "indices": chosen,
        "score": score,
        "frac_in": frac_in,
        "fill": fill,
        "eligible": eligible,
        "band": band,
        "azbin": azbin,
        "avail_hist": avail_hist,
        "sel_hist": sel_hist,
        "alloc_gnd": alloc_gnd,
        "alloc_air": alloc_air,
        "n_aerial_selected": len(chosen_air),
        "band_counts_available": band_counts_all,
        "band_counts_selected": band_counts_sel,
        "arc_start": a0,
        "arc_end": a1,
        "arc_deg": arc,
        "bins_occupied_sel": int((sel_hist >= 1).sum()),
        "bins_occupied_avail": int((avail_hist >= 1).sum()),
        "nbins": nbins,
        "median_radius": med_r,
    }
