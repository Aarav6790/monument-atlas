"""Build a training-ready dataset for one MegaScenes scene.

Steps: coverage analysis -> azimuth/elevation balanced selection -> parallel
download of just the chosen images -> undistort SIMPLE_RADIAL to pinhole
(3D Gaussian splatting assumes a pinhole camera) -> resize -> write a single
dataset.json holding poses, pinhole intrinsics and the recommended orbit arc.
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np

import coverage as cov
import select_views as sv

BASE = "https://megascenes.s3.us-west-2.amazonaws.com"
UA = {"User-Agent": "megascenes-research-client/1.0"}


def scene_prefix(sid):
    p = "%06d" % int(sid)
    return "%s/%s" % (p[:3], p[3:])


def fetch_bytes(url, retries=3, timeout=60):
    last = None
    for _ in range(retries):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - network flakiness is expected
            last = e
    raise last


def undistort_simple_radial(img, cam, max_dim):
    """Undistort to a pinhole image and resize so max(H, W) <= max_dim.

    Returns (image, fx, fy, cx, cy). Intrinsics are for the returned image.
    """
    H, W = img.shape[:2]
    model, p = cam["model"], cam["params"]
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = p[0], p[1], p[2], p[3]
        fx = fy = f
        dist = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float64)
    elif model == "RADIAL":
        f, cx, cy, k1, k2 = p[0], p[1], p[2], p[3], p[4]
        fx = fy = f
        dist = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)
    elif model == "SIMPLE_PINHOLE":
        f, cx, cy = p[0], p[1], p[2]
        fx = fy = f
        dist = np.zeros(4)
    elif model == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        dist = np.zeros(4)
    elif model in ("OPENCV", "FULL_OPENCV"):
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        dist = np.array([p[4], p[5], p[6], p[7]], dtype=np.float64)
    else:
        return None

    # The stored camera refers to the original resolution; MegaScenes images
    # are already downsized, so rescale intrinsics to the actual pixels first.
    sx = W / float(cam["width"])
    sy = H / float(cam["height"])
    fx, fy, cx, cy = fx * sx, fy * sy, cx * sx, cy * sy

    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
    if np.abs(dist).max() > 1e-12:
        # alpha=0 keeps only valid pixels, so no black undistortion border
        newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (W, H), 0, (W, H))
        img = cv2.undistort(img, K, dist, None, newK)
        K = newK

    scale = min(1.0, float(max_dim) / max(H, W))
    if scale < 1.0:
        nw, nh = int(round(W * scale)), int(round(H * scale))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        K = K.copy()
        K[0, :] *= nw / float(W)
        K[1, :] *= nh / float(H)
    return img, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="cached scene npz")
    ap.add_argument("--scene", required=True, type=int)
    ap.add_argument("--out", required=True, help="dataset output dir")
    ap.add_argument("--label", default="")
    ap.add_argument("--target", type=int, default=350)
    ap.add_argument("--max-dim", type=int, default=1400)
    ap.add_argument("--aerial-share", type=float, default=0.22)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--jpeg-quality", type=int, default=93)
    a = ap.parse_args()

    scene = cov.load_scene(a.npz)
    geo = cov.analyse(scene)
    sel = sv.select(scene, geo, target=a.target, aerial_share=a.aerial_share)
    idx = sel["indices"]

    img_dir = os.path.join(a.out, "images")
    os.makedirs(img_dir, exist_ok=True)
    pre = "%s/images/%s" % (BASE, scene_prefix(a.scene))

    names = [str(scene["name"][i]) for i in idx]
    cams = scene["cameras"]
    cam_ids = scene["camera_id"]

    def work(j):
        i = int(idx[j])
        name = names[j]
        url = pre + "/" + urllib.parse.quote(name)
        try:
            raw = fetch_bytes(url)
        except Exception as e:  # noqa: BLE001
            return j, None, "download failed: %s" % type(e).__name__
        buf = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            return j, None, "decode failed"
        cam = cams.get(str(int(cam_ids[i])))
        if cam is None:
            return j, None, "no camera"
        res = undistort_simple_radial(img, cam, a.max_dim)
        if res is None:
            return j, None, "unsupported model %s" % cam["model"]
        out_img, fx, fy, cx, cy = res
        fn = "%05d.jpg" % j
        ok = cv2.imwrite(os.path.join(img_dir, fn), out_img,
                         [int(cv2.IMWRITE_JPEG_QUALITY), a.jpeg_quality])
        if not ok:
            return j, None, "write failed"
        return j, {
            "file": fn,
            "orig_name": name,
            "w": int(out_img.shape[1]), "h": int(out_img.shape[0]),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "qvec": [float(x) for x in scene["qvec"][i]],
            "tvec": [float(x) for x in scene["tvec"][i]],
            "az": float(geo["az"][i]), "elev": float(geo["elev"][i]),
            "radius": float(geo["radius"][i]),
            "n_points3D": int(scene["n_points3D"][i]),
            "score": float(sel["score"][i]),
            "band": sv.BAND_NAMES[int(sel["band"][i])] if sel["band"][i] >= 0 else "none",
        }, None

    frames, fails = [], []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        for j, rec, err in ex.map(work, range(len(idx))):
            if rec is None:
                fails.append((names[j], err))
            else:
                frames.append(rec)
    frames.sort(key=lambda r: r["file"])

    # Point cloud for Gaussian initialisation, trimmed to the monument.
    xyz = scene["pts_xyz"].astype(np.float64)
    rgb = scene["pts_rgb"]
    tl = scene["pts_tracklen"]
    d = np.linalg.norm(xyz - geo["center"], axis=1)
    keep = (tl >= 3) & (d <= np.quantile(d, 0.95))
    pts_xyz = xyz[keep]
    pts_rgb = rgb[keep]

    meta = {
        "scene_id": a.scene,
        "label": a.label,
        "n_frames": len(frames),
        "n_requested": int(len(idx)),
        "failures": len(fails),
        "up": [float(x) for x in geo["up"]],
        "center": [float(x) for x in geo["center"]],
        "e1": [float(x) for x in geo["e1"]],
        "e2": [float(x) for x in geo["e2"]],
        "up_consistency": float(geo["up_consistency"]),
        "median_radius": float(sel["median_radius"]),
        "arc_start": float(sel["arc_start"]),
        "arc_end": float(sel["arc_end"]),
        "arc_deg": float(sel["arc_deg"]),
        "bins_occupied_selected": int(sel["bins_occupied_sel"]),
        "bins_occupied_available": int(sel["bins_occupied_avail"]),
        "avail_hist": sel["avail_hist"].tolist(),
        "sel_hist": sel["sel_hist"].tolist(),
        "band_counts_available": sel["band_counts_available"],
        "band_counts_selected": sel["band_counts_selected"],
        "n_aerial_selected": int(sel["n_aerial_selected"]),
        "coverage_score_all": float(geo["coverage_score"]),
        "frames": frames,
    }
    with open(os.path.join(a.out, "dataset.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    np.savez_compressed(os.path.join(a.out, "points.npz"),
                        xyz=pts_xyz.astype(np.float32), rgb=pts_rgb)

    print("[%s] scene %d: %d/%d images, %d failed, arc %.0f deg, "
          "bins %d/%d, aerial %d, init pts %d"
          % (a.label or a.scene, a.scene, len(frames), len(idx), len(fails),
             sel["arc_deg"], sel["bins_occupied_sel"], sel["nbins"],
             sel["n_aerial_selected"], len(pts_xyz)))
    for n, e in fails[:5]:
        print("   fail: %s (%s)" % (n[:70], e))


if __name__ == "__main__":
    main()
