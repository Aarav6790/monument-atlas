"""Download a MegaScenes scene and prepare it for recon/ (Qutb Minar by default).

Steps (what we ran for Qutb Minar, scene 275801):
  1. download COLMAP sparse model 0 from the public MegaScenes S3 bucket
  2. find the tower axis in the point cloud and pick ~400 photos that see it,
     spread evenly around it (farthest-point sampling); drop B&W / night shots
  3. download only those photos
  4. undistort with COLMAP and write norm.json (scene centre / radius / video camera)

Usage:  python prepare_scene.py --scene 275801 --name qutub
Needs:  `colmap` on PATH (brew install colmap / apt install colmap)
"""
import argparse, collections, json, os, subprocess, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pycolmap

S3 = "https://megascenes.s3.us-west-2.amazonaws.com/"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=int, default=275801)
    ap.add_argument("--name", default="qutub")
    ap.add_argument("--model", type=int, default=0, help="which COLMAP reconstruction of the scene")
    ap.add_argument("--n_images", type=int, default=400)
    args = ap.parse_args()
    sid = f"{args.scene:06d}"; a, b = sid[:3], sid[3:]
    root = args.name
    sp = os.path.join(root, "sparse_orig"); os.makedirs(sp, exist_ok=True)
    for f in ("cameras", "images", "points3D"):
        out = os.path.join(sp, f + ".bin")
        if not os.path.exists(out):
            print("downloading", f); urllib.request.urlretrieve(f"{S3}reconstruct/{a}/{b}/colmap/{args.model}/{f}.bin", out)

    r = pycolmap.Reconstruction(sp)
    print(r.summary())
    ids = np.array(list(r.points3D.keys()))
    P = np.array([p.xyz for p in r.points3D.values()]); tl = np.array([p.track.length() for p in r.points3D.values()])
    ups = np.array([-im.cam_from_world().rotation.matrix()[1] for im in r.images.values()])
    up = ups.mean(0); up /= np.linalg.norm(up)
    med = np.median(P[tl >= 5], 0)
    h = (P - med) @ up
    hor = lambda X: X - ((X - med) @ up)[:, None] * up
    # main structure axis = horizontal median of high points (works for towers / tall monuments)
    axis = np.median(hor(P[(h > np.percentile(h, 90)) & (tl >= 5)]), 0)
    rad = np.linalg.norm(hor(P) - axis, axis=1)
    core = (rad < np.percentile(rad[tl >= 5], 40)) & (tl >= 3)
    hmin, hmax = np.percentile(h[core], 1), np.percentile(h[core], 99.5)
    center = axis + up * ((hmin + hmax) / 2); radius = (hmax - hmin) / 2 * 1.1
    core_ids = set(ids[core].tolist())

    bad = ("Black_and_white", "silhouettes", "illuminated", "at_night", "Historical", "Views_from")
    low = collections.Counter(im.name.lower() for im in r.images.values())  # case-clashes break macOS
    cand = []
    for im in r.images.values():
        if any(x in im.name for x in bad) or low[im.name.lower()] > 1: continue
        n = sum(1 for p in im.points2D if p.has_point3D() and p.point3D_id in core_ids)
        if n >= 300: cand.append((im.image_id, n, im.projection_center()))
    C = np.array([c for _, _, c in cand]); rel = C - center
    feat = np.concatenate([rel / np.linalg.norm(rel, axis=1, keepdims=True) * 3, np.log(np.linalg.norm(rel, axis=1, keepdims=True))], 1)
    sel = [int(np.argmax([n for _, n, _ in cand]))]; dmin = np.linalg.norm(feat - feat[sel[0]], axis=1)
    while len(sel) < min(args.n_images, len(cand)):
        k = int(np.argmax(dmin)); sel.append(k); dmin = np.minimum(dmin, np.linalg.norm(feat - feat[k], axis=1))
    keep = {cand[k][0] for k in sel}
    for iid, im in list(r.images.items()):
        if iid not in keep: r.deregister_frame(im.frame_id)
    clean = os.path.join(root, "sparse_clean"); os.makedirs(clean, exist_ok=True); r.write(clean)
    print("kept", r.num_reg_images(), "images")

    def get(name):
        out = os.path.join(root, "images_orig", name)
        if os.path.exists(out) and os.path.getsize(out) > 0: return 0
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try: urllib.request.urlretrieve(f"{S3}images/{a}/{b}/" + urllib.parse.quote(name), out); return 0
        except Exception as e: print("FAIL", name, e); return 1
    with ThreadPoolExecutor(16) as ex:
        print("download failures:", sum(ex.map(get, [im.name for im in r.images.values()])))

    subprocess.run(["colmap", "image_undistorter", "--image_path", os.path.join(root, "images_orig"),
                    "--input_path", clean, "--output_path", os.path.join(root, "undist"),
                    "--output_type", "COLMAP", "--max_image_size", "1200"], check=True)
    json.dump({"center": center.tolist(), "radius": float(radius), "up": up.tolist(),
               "video": {"H": 560, "W": 400, "f": 380}, "orbit_scale": 1.0},
              open(os.path.join(root, "undist", "norm.json"), "w"), indent=1)
    print("done ->", os.path.join(root, "undist"))


if __name__ == "__main__":
    main()
