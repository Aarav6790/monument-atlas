"""Render a flythrough of a trained scene, with the path fitted to coverage.

The camera path is built in the scene's own gravity-aligned frame (the up axis
and centre estimated during coverage analysis), not from interpolating a few
real photos. That is what makes an all-round orbit possible.

Crucially the path respects measured coverage:
  * arc >= 350 deg  -> a seamless full 360 orbit,
  * otherwise       -> a smooth out-and-back sweep across the covered arc only,
                       so the video never flies through a side with no data.

With --mode ascend the camera also climbs toward the aerial band, giving a
drone-like reveal for scenes where Commons actually has aerial photographs.
"""
import argparse
import json
import math
import os

import numpy as np
import torch

from gsplat import rasterization


def qrot(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def focus_point(frames, fallback):
    """Where the photographers were actually aiming.

    The point closest to every viewing ray. A point-cloud centroid is pulled
    about by gardens, courtyards and distant background; the convergence of
    the rays is a direct statement of what the photographs are *of*.
    Iteratively reweighted so a few odd views cannot drag it.
    """
    C, D = [], []
    for f in frames:
        R = qrot(f["qvec"])
        C.append(-R.T @ np.array(f["tvec"], float))
        D.append(R[2, :])
    if len(C) < 8:
        return np.asarray(fallback, float)
    C = np.stack(C)
    D = np.stack(D)
    w = np.ones(len(C))
    p = np.asarray(fallback, float)
    for _ in range(4):
        A = np.zeros((3, 3))
        b = np.zeros(3)
        for ci, di, wi in zip(C, D, w):
            M = np.eye(3) - np.outer(di, di)
            A += wi * M
            b += wi * (M @ ci)
        try:
            p = np.linalg.solve(A + 1e-9 * np.eye(3), b)
        except np.linalg.LinAlgError:
            return np.asarray(fallback, float)
        res = np.array([np.linalg.norm((np.eye(3) - np.outer(di, di)) @ (p - ci))
                        for ci, di in zip(C, D)])
        s = np.median(res) + 1e-9
        w = 1.0 / (1.0 + (res / s) ** 2)
    return p


def look_at_viewmat(pos, target, up_world):
    """World-to-camera matrix in COLMAP convention (+X right, +Y down, +Z fwd)."""
    f = target - pos
    f = f / max(np.linalg.norm(f), 1e-12)
    r = np.cross(f, up_world)
    nr = np.linalg.norm(r)
    if nr < 1e-8:  # looking straight along up: pick any perpendicular
        tmp = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(tmp, f)) > 0.9:
            tmp = np.array([0.0, 1.0, 0.0])
        r = np.cross(f, tmp)
        nr = np.linalg.norm(r)
    r = r / nr
    d = np.cross(f, r)
    R_cw = np.stack([r, d, f], axis=1)       # columns are camera axes in world
    R_wc = R_cw.T
    vm = np.eye(4, dtype=np.float32)
    vm[:3, :3] = R_wc
    vm[:3, 3] = -R_wc @ pos
    return vm


def build_path(meta, n_frames, mode, radius_scale, elev_base, elev_top,
               target_lift, obj_radius):
    up = np.array(meta["up"], dtype=np.float64)
    up = up / np.linalg.norm(up)
    center = np.array(meta["center"], dtype=np.float64)
    e1 = np.array(meta["e1"], dtype=np.float64)
    e2 = np.array(meta["e2"], dtype=np.float64)
    arc = float(meta.get("arc_deg", 360.0))
    start = float(meta.get("arc_start", 0.0))
    R = float(meta["median_radius"]) * radius_scale

    target = center + up * (target_lift * obj_radius)
    t = np.arange(n_frames) / float(n_frames)

    full = arc >= 350.0
    if full:
        az = start + 360.0 * t
        ease = 0.5 - 0.5 * np.cos(2 * np.pi * t)
    else:
        # smooth out-and-back across the covered arc, zero velocity at the ends
        span = max(arc - 10.0, 10.0)
        ease = 0.5 - 0.5 * np.cos(2 * np.pi * t)
        az = start + 5.0 + span * ease

    if mode == "ascend":
        elev = elev_base + (elev_top - elev_base) * ease
    else:
        elev = np.full(n_frames, elev_base)

    poses = []
    for k in range(n_frames):
        aa = math.radians(az[k])
        ee = math.radians(elev[k])
        horiz = (math.cos(aa) * e1 + math.sin(aa) * e2) * (R * math.cos(ee))
        pos = center + horiz + up * (R * math.sin(ee))
        poses.append(look_at_viewmat(pos, target, up))
    return np.stack(poses), az, elev, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset dir (for dataset.json)")
    ap.add_argument("--model", required=True, help="dir holding params.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--mode", choices=["orbit", "ascend"], default="orbit")
    ap.add_argument("--radius-scale", type=float, default=1.0)
    ap.add_argument("--elev", type=float, default=None,
                    help="base elevation in deg; default = median of selected views")
    ap.add_argument("--elev-top", type=float, default=None,
                    help="peak elevation for ascend mode; default = a bounded "
                         "extrapolation above the highest training view")
    ap.add_argument("--elev-extrap", type=float, default=18.0,
                    help="how far above the training views ascend may go (deg)")
    ap.add_argument("--target-lift", type=float, default=0.12)
    ap.add_argument("--fov-margin", type=float, default=1.25)
    ap.add_argument("--obj-quantile", type=float, default=0.45,
                    help="point-distance quantile taken as the monument's "
                         "radius. Measured on Taj Mahal: the dense subject "
                         "core sits inside q45 (0.92) while q70 (1.80) also "
                         "swept in gardens and background, which rendered the "
                         "monument at half the size it should be")
    ap.add_argument("--use-focus", type=int, default=1,
                    help="aim at where the camera rays converge rather than "
                         "at the point-cloud centroid")
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--min-opacity", type=float, default=0.0,
                    help="extra render-time floater cleanup (0 = off)")
    ap.add_argument("--max-scale-frac", type=float, default=0.0,
                    help="extra render-time floater cleanup (0 = off)")
    ap.add_argument("--crop-radius-frac", type=float, default=2.0,
                    help="keep only Gaussians within this multiple of the "
                         "monument radius. Tourist foreground (bushes, people, "
                         "signage) sits out near where photographers stood, so "
                         "an orbit at that radius flies straight through it; "
                         "cropping to the monument removes that. 0 = off")
    ap.add_argument("--foreground-cull", type=float, default=1.15,
                    help="cull anything nearer than (orbit distance - this x "
                         "monument radius); 0 disables")
    ap.add_argument("--orbit-clearance", type=float, default=1.35,
                    help="how far outside the crop boundary the orbit flies")
    ap.add_argument("--near-plane-frac", type=float, default=0.15,
                    help="near plane as a fraction of the monument radius, to "
                         "cull anything right in front of the lens")
    ap.add_argument("--still-every", type=int, default=0,
                    help="also write a PNG every N frames")
    a = ap.parse_args()

    device = "cuda"
    meta = json.load(open(os.path.join(a.data, "dataset.json"), encoding="utf-8"))
    ck = torch.load(os.path.join(a.model, "params.pt"), map_location=device)
    params = {k: v.to(device) for k, v in ck.items()}

    # Optional extra floater cleanup at render time. Training already prunes,
    # but this lets thresholds be re-tuned without retraining the scene.
    if a.min_opacity > 0 or a.max_scale_frac > 0:
        cc = []
        for f in meta["frames"]:
            q = np.array(f["qvec"], dtype=np.float64)
            w, x, y, z = q / np.linalg.norm(q)
            R = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            cc.append(-R.T @ np.array(f["tvec"], dtype=np.float64))
        cc = np.stack(cc)
        sscale = float(np.linalg.norm(cc - cc.mean(axis=0), axis=1).max())
        with torch.no_grad():
            opa = torch.sigmoid(params["opacities"])
            wsc = torch.exp(params["scales"]).max(dim=1).values
            keep = torch.ones_like(opa, dtype=torch.bool)
            if a.min_opacity > 0:
                keep &= opa >= a.min_opacity
            if a.max_scale_frac > 0:
                keep &= wsc <= a.max_scale_frac * sscale
            if 0 < int(keep.sum()) < keep.numel():
                idx = torch.where(keep)[0]
                before = keep.numel()
                params = {k: v[idx] for k, v in params.items()}
                print("render-time cleanup: %d -> %d gaussians"
                      % (before, len(idx)))

    pts = np.load(os.path.join(a.data, "points.npz"))
    xyz = pts["xyz"].astype(np.float64)
    center = np.array(meta["center"], dtype=np.float64)
    if a.use_focus:
        fp = focus_point(meta["frames"], center)
        if np.all(np.isfinite(fp)):
            print("focus point shifts centre by %.2f"
                  % float(np.linalg.norm(fp - center)))
            center = fp
            meta = dict(meta)
            meta["center"] = [float(x) for x in center]
    d = np.linalg.norm(xyz - center, axis=1)
    obj_radius = float(np.quantile(d, a.obj_quantile))

    # Radial crop around the monument. The visible "floaters" in an orbit are
    # usually not bad Gaussians at all: they are real foreground (bushes,
    # people, railings) sitting out at the radius where photographers stood.
    # An orbit at that same radius flies through them, so they fill the lens.
    # Keeping only what is near the monument removes them without touching it.
    n_crop = 0
    if a.crop_radius_frac > 0:
        with torch.no_grad():
            ctr = torch.tensor(center, dtype=params["means"].dtype,
                               device=params["means"].device)
            dist = torch.linalg.norm(params["means"] - ctr, dim=1)
            keep = dist <= a.crop_radius_frac * obj_radius
            if 0 < int(keep.sum()) < keep.numel():
                idx = torch.where(keep)[0]
                n_crop = int(keep.numel() - len(idx))
                params = {k: v[idx] for k, v in params.items()}
                print("radial crop: removed %d gaussians beyond %.2f x "
                      "monument radius, %d kept"
                      % (n_crop, a.crop_radius_frac, len(idx)))

    elevs = np.array([f["elev"] for f in meta["frames"]], dtype=np.float64)
    elev_base = a.elev if a.elev is not None else float(np.median(elevs))
    elev_base = float(np.clip(elev_base, -5.0, 45.0))

    # MegaScenes registers almost no aerial photographs of these monuments, so
    # ascend mode is a bounded extrapolation above the highest training view
    # rather than a flight through observed viewpoints. Keep it modest or the
    # render degrades into floaters.
    train_top = float(np.percentile(elevs, 95))
    elev_top = (a.elev_top if a.elev_top is not None
                else min(train_top + a.elev_extrap, 35.0))
    elev_top = max(elev_top, elev_base)

    # The orbit must sit OUTSIDE whatever we kept, or the camera flies through
    # it. Qutb Minar showed this plainly: the median camera radius (3.62) is
    # inside the complex's outer ruins (radius 3.8-5.3), so an orbit at that
    # radius rendered close-up walls instead of the minaret. Push the path out
    # past the crop boundary, and widen the view to keep the subject framed.
    eff_scale = a.radius_scale
    if a.crop_radius_frac > 0:
        crop_r = a.crop_radius_frac * obj_radius
        base_r = float(meta["median_radius"]) * a.radius_scale
        want_r = crop_r * a.orbit_clearance
        if want_r > base_r:
            eff_scale = want_r / max(float(meta["median_radius"]), 1e-9)
            print("orbit pushed out: radius %.2f -> %.2f (crop at %.2f)"
                  % (base_r, want_r, crop_r))

    viewmats, az, elev, target = build_path(
        meta, a.frames, a.mode, eff_scale, elev_base, elev_top,
        a.target_lift, obj_radius)

    # frame the monument: choose focal so the object sphere fits with margin
    dist = float(np.linalg.norm(
        np.array([-viewmats[0][:3, :3].T @ viewmats[0][:3, 3]]).ravel() - target))
    half = max(obj_radius * a.fov_margin, 1e-6)
    f = (a.height / 2.0) / max(half / max(dist, 1e-6), 1e-6)
    f = min(f, 4.0 * a.height)  # avoid absurd telephoto on tiny scenes
    K = np.array([[f, 0, a.width / 2.0], [0, f, a.height / 2.0], [0, 0, 1]],
                 dtype=np.float32)
    Kt = torch.from_numpy(K).to(device)[None]

    os.makedirs(a.out, exist_ok=True)
    import imageio.v2 as imageio
    mp4 = os.path.join(a.out, "orbit_%s.mp4" % a.mode)
    writer = imageio.get_writer(mp4, fps=a.fps, codec="libx264", quality=8,
                                macro_block_size=1)

    # Foreground cull. Everything we want to see lies within obj_radius of the
    # target, so at an orbit distance D nothing useful is nearer to the lens
    # than D - obj_radius. Setting the near plane just inside that boundary
    # discards the trees, railings and people the camera would otherwise skim
    # past, without touching the monument itself.
    cam0 = -viewmats[0][:3, :3].T @ viewmats[0][:3, 3]
    dist0 = float(np.linalg.norm(cam0 - target))
    near_plane = max(a.near_plane_frac * obj_radius, 1e-3)
    if a.foreground_cull > 0:
        near_plane = max(near_plane, dist0 - obj_radius * a.foreground_cull)
    print("near plane %.3f (orbit dist %.2f, obj radius %.2f)"
          % (near_plane, dist0, obj_radius))
    colors = torch.cat([params["sh0"], params["shN"]], dim=1)
    means = params["means"]
    quats = params["quats"]
    scales = torch.exp(params["scales"])
    opac = torch.sigmoid(params["opacities"])

    with torch.no_grad():
        for i in range(a.frames):
            vm = torch.from_numpy(viewmats[i]).to(device)[None]
            render, _, _ = rasterization(
                means=means, quats=quats, scales=scales, opacities=opac,
                colors=colors, viewmats=vm, Ks=Kt,
                width=a.width, height=a.height, sh_degree=a.sh_degree,
                packed=True, near_plane=near_plane, render_mode="RGB")
            img = (render[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
            writer.append_data(img)
            if a.still_every and i % a.still_every == 0:
                imageio.imwrite(os.path.join(a.out, "still_%04d.png" % i), img)
            if i % 60 == 0:
                print("  frame %d/%d" % (i, a.frames), flush=True)
    writer.close()

    info = {
        "scene_id": meta["scene_id"], "label": meta.get("label", ""),
        "mode": a.mode, "frames": a.frames, "fps": a.fps,
        "arc_deg": meta.get("arc_deg"),
        "full_360": bool(float(meta.get("arc_deg", 0)) >= 350.0),
        "az_range": [float(az.min()), float(az.max())],
        "elev_range": [float(elev.min()), float(elev.max())],
        "train_elev_p95": train_top,
        "elev_extrapolated_deg": float(max(0.0, elev.max() - train_top)),
        "orbit_radius": float(meta["median_radius"] * eff_scale),
        "crop_radius_frac": a.crop_radius_frac,
        "gaussians_cropped": int(n_crop),
        "obj_radius": obj_radius, "focal": float(f),
        "n_gaussians": int(means.shape[0]),
        "video": os.path.basename(mp4),
    }
    # one file per mode: the orbit run's info used to be overwritten by ascend
    json.dump(info, open(os.path.join(a.out, "render_info_%s.json" % a.mode),
                         "w"), indent=1)
    print("wrote %s (%s, arc %.0f deg)" % (mp4, a.mode, info["arc_deg"] or -1))


if __name__ == "__main__":
    main()
