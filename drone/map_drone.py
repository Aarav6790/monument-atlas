"""Second pass: add the drone frames with COLMAP's incremental mapper, starting from the tourist model
(sparse_tri) with tourist poses AND tourist intrinsics held fixed. The drone lens starts at a realistic
focal (~84 deg horizontal FOV, typical drone camera) and is bounded so it cannot collapse to an extreme
wide angle, which is what broke the image_registrator pass (f = 183 px -> 154 deg FOV).
Writes data/drone/registered.json (same format as prep_drone.py)."""
import json, os, sys, types
import numpy as np
import pycolmap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
W = str(paths.DRONE)
DB, IMG = os.path.join(W, "db.db"), os.path.join(W, "images")

db = pycolmap.Database.open(DB)
ims = db.read_all_images()
drone_cam_ids = {im.camera_id for im in ims if im.name.startswith("d/")}
tour_cam_ids = sorted({im.camera_id for im in ims if im.name.startswith("t/")})
for cid in drone_cam_ids:
    cam = db.read_camera(cid)
    cam.params = [900.0, cam.width / 2, cam.height / 2, 0.0]  # SIMPLE_RADIAL f, cx, cy, k
    cam.has_prior_focal_length = True
    db.update_camera(cam)
db.close()

o = pycolmap.IncrementalPipelineOptions()
o.fix_existing_frames = True
o.constant_cameras = set(tour_cam_ids)
o.multiple_models = False
o.ba_refine_principal_point = False
o.min_focal_length_ratio = 0.35
o.max_focal_length_ratio = 1.6
o.num_threads = 6
out = os.path.join(W, "sparse_map"); os.makedirs(out, exist_ok=True)
recs = pycolmap.incremental_mapping(DB, IMG, out, o, input_path=os.path.join(W, "sparse_tri"))
R = max(recs.values(), key=lambda r: r.num_reg_images())
R.write(out)

focus_point = paths.numpy_only_render_orbit().focus_point
m = json.load(open(paths.SITES / "Taj_Mahal" / "dataset.json"))
c = focus_point(m["frames"], np.array(m["center"])); up = np.array(m["up"]); up /= np.linalg.norm(up)
frames, el, dist = [], [], []
tour_drift = []
by_file = {f["file"]: f for f in m["frames"]}
for im in R.images.values():
    T = im.cam_from_world(); C = im.projection_center()
    if im.name.startswith("t/"):
        f = by_file[im.name[2:]]; q = np.array(f["qvec"])
        Rm = pycolmap.Rotation3d(np.array([q[1], q[2], q[3], q[0]])).matrix()
        tour_drift.append(np.linalg.norm(C - (-Rm.T @ np.array(f["tvec"]))))
        continue
    cam = R.cameras[im.camera_id]; qx, qy, qz, qw = T.rotation.quat
    d = C - c; el.append(np.degrees(np.arcsin(d @ up / np.linalg.norm(d)))); dist.append(np.linalg.norm(d))
    frames.append({"name": im.name, "qvec": [qw, qx, qy, qz], "tvec": list(map(float, T.translation)),
                   "model": cam.model.name, "params": list(map(float, cam.params)), "w": cam.width, "h": cam.height,
                   "n_points3D": im.num_points3D, "elev": float(el[-1])})
json.dump({"frames": sorted(frames, key=lambda x: x["name"]), "n_drone_total": 176,
           "tourist_pose_drift_median": float(np.median(tour_drift))}, open(os.path.join(W, "registered.json"), "w"), indent=1)
el = np.array(el)
cam = R.cameras[next(iter(drone_cam_ids))] if next(iter(drone_cam_ids)) in R.cameras else None
print(f"DONE registered {len(frames)}/176 drone frames | tourist drift {np.median(tour_drift):.4f} | "
      f"drone focal {cam.params[0] if cam else 'n/a'} | elevation p10/50/90 {np.percentile(el, [10, 50, 90]).round(0) if len(el) else '-'} | "
      f"distance/tourist radius median {np.median(dist) / m['median_radius'] if dist else 0:.2f}", flush=True)
