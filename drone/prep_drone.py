"""Taj Mahal drone frames -> registered into the MegaScenes (tourist) camera frame, so they can join NeRF/3DGS training.

1. frames at 2 fps from the screen recording (skip the first 6 s of YouTube UI), crop the window chrome,
   1600 px wide; a camera mask hides the "4K Explore World" logo from feature extraction
2. SIFT features (CPU) for every other tourist photo of data/sites/Taj_Mahal (known MegaScenes poses) + the drone frames
3. exhaustive matching
4. a COLMAP model holding ONLY the tourist photos with their known poses -> point_triangulator (tourist frame stays fixed)
5. image_registrator + point_triangulator, 3 rounds, so drone frames chain off each other
6. writes data/drone/registered.json: per drone frame, pose + intrinsics in the same convention as dataset.json
Usage: python drone/prep_drone.py "<video.mov>"
"""
import glob, json, os, shutil, subprocess, sys
import numpy as np
from PIL import Image
import pycolmap

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
import imageio_ffmpeg  # noqa: E402  (ships an ffmpeg binary)
FF = imageio_ffmpeg.get_ffmpeg_exe()
W = str(paths.DRONE)
IMG = os.path.join(W, "images"); DB = os.path.join(W, "db.db")
TAJ = str(paths.SITES / "Taj_Mahal")
COMMON = ["--log_level", "1"] if False else []


def run(cmd):
    print("$", " ".join(cmd[:2]), flush=True)
    subprocess.run(cmd, check=True)


def main(video):
    os.makedirs(os.path.join(IMG, "d"), exist_ok=True); os.makedirs(os.path.join(IMG, "t"), exist_ok=True)
    # 1. drone frames
    raw = os.path.join(W, "raw"); os.makedirs(raw, exist_ok=True)
    if not os.listdir(raw):
        run([FF, "-loglevel", "error", "-ss", "6", "-i", video, "-vf", "fps=2,crop=2924:1720:8:104,scale=1600:-2", "-q:v", "2", os.path.join(raw, "d%04d.jpg")])
    import cv2
    kept = 0
    for p in sorted(glob.glob(os.path.join(raw, "*.jpg"))):
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if cv2.Laplacian(g, cv2.CV_64F).var() < 15:  # motion-blurred / hazy frames
            continue
        shutil.copy(p, os.path.join(IMG, "d", os.path.basename(p))); kept += 1
    h, w = cv2.imread(p).shape[:2]
    mask = np.full((h, w), 255, np.uint8); mask[0:int(150 * h / 941), int(1430 * w / 1600):] = 0  # logo, top right
    cv2.imwrite(os.path.join(W, "drone_mask.png"), mask)
    print("drone frames kept", kept, "of", len(os.listdir(raw)), flush=True)

    # 2. tourist photos: every other frame of the prepared Taj dataset (known poses)
    meta = json.load(open(os.path.join(TAJ, "dataset.json")))
    tour = meta["frames"][::2]
    for f in tour:
        dst = os.path.join(IMG, "t", f["file"])
        if not os.path.exists(dst):
            os.symlink(os.path.join(TAJ, "images", f["file"]), dst)
    lists = {}
    for k, names in (("t", ["t/" + f["file"] for f in tour]), ("d", ["d/" + os.path.basename(x) for x in sorted(glob.glob(os.path.join(IMG, "d", "*.jpg")))])):
        lists[k] = os.path.join(W, f"list_{k}.txt"); open(lists[k], "w").write("\n".join(names) + "\n")
    if not os.path.exists(DB):
        run(["colmap", "feature_extractor", "--database_path", DB, "--image_path", IMG, "--image_list_path", lists["t"],
             "--ImageReader.camera_model", "PINHOLE", "--ImageReader.single_camera_per_image", "1",
             "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", "6", "--SiftExtraction.max_num_features", "4096"])
        run(["colmap", "feature_extractor", "--database_path", DB, "--image_path", IMG, "--image_list_path", lists["d"],
             "--ImageReader.camera_model", "SIMPLE_RADIAL", "--ImageReader.single_camera", "1",
             "--ImageReader.camera_mask_path", os.path.join(W, "drone_mask.png"),
             "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.num_threads", "6", "--SiftExtraction.max_num_features", "4096"])
    # 3. matching (pycolmap's bundled COLMAP: the Homebrew CLI matcher segfaults on CPU)
    _db = pycolmap.Database.open(DB); done_pairs = _db.num_matched_image_pairs()
    if done_pairs < 1000:  # none, or a partial set from a crashed run
        _db.clear_matches(); _db.clear_two_view_geometries()
    _db.close()
    if done_pairs < 1000:
        mo = pycolmap.FeatureMatchingOptions(); mo.use_gpu = False; mo.num_threads = 6
        print("$ pycolmap match_exhaustive", flush=True)
        pycolmap.match_exhaustive(DB, matching_options=mo, device=pycolmap.Device.cpu)

    # 4. known-pose model of the tourist photos
    db = pycolmap.Database.open(DB)
    by_name = {im.name: im for im in db.read_all_images()}
    cams = {c.camera_id: c for c in db.read_all_cameras()}
    rec = pycolmap.Reconstruction()
    for f in tour:
        im = by_name["t/" + f["file"]]
        cam = cams[im.camera_id]
        cam.params = [f["fx"], f["fy"], f["cx"], f["cy"]]
        db.update_camera(cam)
        rec.add_camera_with_trivial_rig(cam)
        q = np.array(f["qvec"], float)  # w,x,y,z
        pose = pycolmap.Rigid3d(pycolmap.Rotation3d(np.array([q[1], q[2], q[3], q[0]])), np.array(f["tvec"], float))
        img = pycolmap.Image(name=im.name, camera_id=im.camera_id, image_id=im.image_id)
        rec.add_image_with_trivial_frame(img, pose)
    db.close()
    known = os.path.join(W, "sparse_known"); os.makedirs(known, exist_ok=True); rec.write(known)
    tri = os.path.join(W, "sparse_tri"); os.makedirs(tri, exist_ok=True)
    run(["colmap", "point_triangulator", "--database_path", DB, "--image_path", IMG, "--input_path", known, "--output_path", tri,
         "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"])
    # 5. register the drone frames, chaining over rounds
    cur = tri
    for r in range(3):
        reg = os.path.join(W, f"sparse_reg{r}"); os.makedirs(reg, exist_ok=True)
        run(["colmap", "image_registrator", "--database_path", DB, "--input_path", cur, "--output_path", reg])
        tri2 = os.path.join(W, f"sparse_reg{r}_tri"); os.makedirs(tri2, exist_ok=True)
        run(["colmap", "point_triangulator", "--database_path", DB, "--image_path", IMG, "--input_path", reg, "--output_path", tri2,
             "--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"])
        n = sum(1 for im in pycolmap.Reconstruction(tri2).images.values() if im.name.startswith("d/"))
        print(f"round {r}: drone frames registered = {n}", flush=True)
        cur = tri2

    # 6. export
    R = pycolmap.Reconstruction(cur)
    tour_err = []
    for f in tour:  # sanity: tourist poses must not have moved
        im = next(x for x in R.images.values() if x.name == "t/" + f["file"])
        C = im.projection_center(); q = np.array(f["qvec"]); Rm = pycolmap.Rotation3d(np.array([q[1], q[2], q[3], q[0]])).matrix()
        tour_err.append(np.linalg.norm(C - (-Rm.T @ np.array(f["tvec"]))))
    out = []
    for im in R.images.values():
        if not im.name.startswith("d/"):
            continue
        cam = R.cameras[im.camera_id]; T = im.cam_from_world()
        qx, qy, qz, qw = T.rotation.quat
        out.append({"name": im.name, "qvec": [qw, qx, qy, qz], "tvec": list(map(float, T.translation)),
                    "model": cam.model.name, "params": list(map(float, cam.params)), "w": cam.width, "h": cam.height,
                    "n_points3D": im.num_points3D})
    json.dump({"frames": sorted(out, key=lambda x: x["name"]), "n_drone_total": kept,
               "tourist_pose_drift_median": float(np.median(tour_err))}, open(os.path.join(W, "registered.json"), "w"), indent=1)
    print(f"DONE registered {len(out)}/{kept} drone frames; tourist pose drift (median) {np.median(tour_err):.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
