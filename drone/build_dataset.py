"""Taj Mahal tourist dataset + registered drone frames -> data/sites/Taj_Mahal_drone (same format as dataset.json).

Tourist frames are copied unchanged and keep their order, so the held-out tourist split (every 8th) is identical.
Drone frames are undistorted (SIMPLE_RADIAL -> pinhole, as prepare_dataset.py does), tagged "source": "drone",
and get a mask hiding the channel logo (top right) and the black strip at the bottom of the screen recording.
"""
import json, os, shutil, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
SRC = str(paths.SITES / "Taj_Mahal")
DST = str(paths.SITES / "Taj_Mahal_drone")
REG = json.load(open(paths.DRONE / "registered.json"))

os.makedirs(os.path.join(DST, "images"), exist_ok=True); os.makedirs(os.path.join(DST, "masks"), exist_ok=True)
meta = json.load(open(os.path.join(SRC, "dataset.json")))
for f in meta["frames"]:
    for sub, ext in (("images", ".jpg"), ("masks", ".png")):
        s = os.path.join(SRC, sub, f["file"].replace(".jpg", ext)); d = os.path.join(DST, sub, f["file"].replace(".jpg", ext))
        if os.path.exists(s) and not os.path.exists(d):
            os.symlink(os.path.abspath(s), d)
shutil.copy(os.path.join(SRC, "points.npz"), os.path.join(DST, "points.npz"))

drone = []
for k, r in enumerate(REG["frames"]):
    img = cv2.imread(str(paths.DRONE / "images" / r["name"]))
    H, W = img.shape[:2]
    f, cx, cy, k1 = r["params"]
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]); dist = np.array([k1, 0, 0, 0])
    newK, _ = cv2.getOptimalNewCameraMatrix(K, dist, (W, H), 0, (W, H))
    und = cv2.undistort(img, K, dist, None, newK)
    mask = np.full((H, W), 255, np.uint8)
    mask[: int(0.16 * H), int(0.89 * W):] = 0               # "4K Explore World" logo
    dark = img.mean(axis=(1, 2)) < 25
    for y in range(H - 1, int(0.8 * H), -1):                 # black strip below the video
        if not dark[y]: break
        mask[y] = 0
    mask[-12:] = 0
    mask = cv2.undistort(mask, K, dist, None, newK, ) if False else cv2.remap(mask, *cv2.initUndistortRectifyMap(K, dist, None, newK, (W, H), cv2.CV_32FC1), cv2.INTER_NEAREST)
    name = "drone_%04d.jpg" % k
    cv2.imwrite(os.path.join(DST, "images", name), und, [cv2.IMWRITE_JPEG_QUALITY, 93])
    cv2.imwrite(os.path.join(DST, "masks", name.replace(".jpg", ".png")), mask)
    drone.append({"file": name, "orig_name": r["name"], "w": W, "h": H,
                  "fx": float(newK[0, 0]), "fy": float(newK[1, 1]), "cx": float(newK[0, 2]), "cy": float(newK[1, 2]),
                  "qvec": r["qvec"], "tvec": r["tvec"], "elev": r["elev"], "source": "drone"})
meta["frames"] = meta["frames"] + drone
meta["n_frames"] = len(meta["frames"]); meta["n_drone_frames"] = len(drone)
meta["drone_note"] = "drone frames from a YouTube drone video (channel 'Explore World'), registered with COLMAP against the tourist photos with tourist poses fixed"
json.dump(meta, open(os.path.join(DST, "dataset.json"), "w"), indent=1)
print("tourist", len(meta["frames"]) - len(drone), "drone", len(drone), "->", DST)
