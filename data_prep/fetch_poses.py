"""Download + cache a MegaScenes COLMAP model's poses and point cloud.

Streams images.bin over HTTP (they are 100-600 MB) and keeps only the per-image
pose and track statistics, writing a few-MB .npz cache per scene so all later
selection work is offline.
"""
import argparse, io, json, os, sys, urllib.request
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ms_colmap as mc

BASE = "https://megascenes.s3.us-west-2.amazonaws.com"
UA = {"User-Agent": "megascenes-research-client/1.0"}


def scene_prefix(sid):
    p = "%06d" % int(sid)
    return "%s/%s" % (p[:3], p[3:])


def open_url(url):
    req = urllib.request.Request(url, headers=UA)
    return urllib.request.urlopen(req, timeout=120)


def fetch(sid, model, out_dir):
    pre = "%s/reconstruct/%s/colmap/%d" % (BASE, scene_prefix(sid), model)
    os.makedirs(out_dir, exist_ok=True)
    out_npz = os.path.join(out_dir, "scene_%06d_m%d.npz" % (int(sid), model))
    if os.path.exists(out_npz):
        return out_npz, "cached"

    with open_url(pre + "/cameras.bin") as fh:
        cams = mc.read_cameras(fh)

    with open_url(pre + "/points3D.bin") as fh:
        pts = mc.read_points3D(fh)

    ids, names, qv, tv, cid, n2d, n3d = [], [], [], [], [], [], []
    with open_url(pre + "/images.bin") as fh:
        for im in mc.read_images(fh):
            ids.append(im["image_id"]); names.append(im["name"])
            qv.append(im["qvec"]); tv.append(im["tvec"])
            cid.append(im["camera_id"])
            n2d.append(im["n_points2D"]); n3d.append(im["n_points3D"])

    cam_json = json.dumps({str(k): v for k, v in cams.items()})
    np.savez_compressed(
        out_npz,
        image_id=np.array(ids, dtype=np.int64),
        name=np.array(names, dtype=object),
        qvec=np.array(qv), tvec=np.array(tv),
        camera_id=np.array(cid, dtype=np.int64),
        n_points2D=np.array(n2d, dtype=np.int64),
        n_points3D=np.array(n3d, dtype=np.int64),
        pts_xyz=pts["xyz"].astype(np.float32),
        pts_rgb=pts["rgb"],
        pts_err=pts["error"].astype(np.float32),
        pts_tracklen=pts["track_len"].astype(np.int32),
        cameras_json=np.array(cam_json, dtype=object),
        allow_pickle=True,
    )
    return out_npz, "fetched %d imgs, %d pts" % (len(ids), pts["n"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True)
    ap.add_argument("--model", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    path, status = fetch(a.scene, a.model, a.out)
    print("%s  %s" % (path, status))
