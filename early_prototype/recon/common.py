"""Shared data loading for the MegaScenes experiments.

Loads an *undistorted* COLMAP model (PINHOLE cameras) produced by
`colmap image_undistorter` from a MegaScenes sparse reconstruction, downsizes
the images, and normalises the scene so the main structure sits in a unit ball.
"""
import os
import numpy as np
import pycolmap
from PIL import Image

import json
# Which scene / where results go are set by env vars so the same code runs on any MegaScenes scene:
#   MS_SCENE=qutub/undist MS_RESULTS=results_qutub python recon/nerf.py
_ROOT = os.path.join(os.path.dirname(__file__), "..")
SCENE = os.path.join(_ROOT, os.environ.get("MS_SCENE", "scene/undist"))
RESULTS = os.path.join(_ROOT, os.environ.get("MS_RESULTS", "results"))


def video_camera(scene):
    """Intrinsics for rendered videos (portrait for tall scenes, if norm.json says so)."""
    v = scene.norm.get("video", {"H": 360, "W": 540, "f": 594})
    K = np.array([[v["f"], 0, v["W"] / 2], [0, v["f"], v["H"] / 2], [0, 0, 1]])
    return K, v["H"], v["W"]


class Scene:
    def __init__(self, root=SCENE, max_side=640, test_every=10):
        rec = pycolmap.Reconstruction(os.path.join(root, "sparse"))
        self.rec = rec
        ims = sorted(rec.images.values(), key=lambda im: im.name)
        pts = np.array([p.xyz for p in rec.points3D.values()])
        npath = os.path.join(root, "norm.json")
        self.norm = json.load(open(npath)) if os.path.exists(npath) else {}
        if "center" in self.norm:  # explicit object of interest (e.g. the minaret)
            self.center = np.array(self.norm["center"]); self.scale = 1.0 / self.norm["radius"]
        else:
            # Normalisation: centre on the median 3D point, scale so 90% of
            # points (the main structure) lie inside radius 1.
            self.center = np.median(pts, 0)
            d = np.linalg.norm(pts - self.center, axis=1)
            self.scale = 1.0 / np.percentile(d, 90)
        self.points = (pts - self.center) * self.scale
        self.point_rgb = np.array([p.color for p in rec.points3D.values()]) / 255.0

        self.names, self.K, self.c2w, self.w2c, self.images, self.hw = [], [], [], [], [], []
        self.point_ids = []
        for im in ims:
            cam = rec.cameras[im.camera_id]
            fx, fy, cx, cy = cam.params
            s = max_side / max(cam.width, cam.height)
            W, H = int(round(cam.width * s)), int(round(cam.height * s))
            sx, sy = W / cam.width, H / cam.height
            K = np.array([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
            Rt = im.cam_from_world().matrix()  # 3x4 world->cam
            R, t = Rt[:, :3], Rt[:, 3]
            # world' = (world - c) * s  =>  cam = R (world'/s + c) + t
            # keep metric of normalised space: cam' = s*cam
            t_n = (R @ self.center + t) * self.scale
            w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = t_n
            c2w = np.linalg.inv(w2c)
            img = Image.open(os.path.join(root, "images", im.name)).convert("RGB").resize((W, H), Image.LANCZOS)
            self.names.append(im.name); self.K.append(K); self.w2c.append(w2c); self.c2w.append(c2w)
            self.images.append(np.asarray(img)); self.hw.append((H, W))
            self.point_ids.append({p.point3D_id for p in im.points2D if p.has_point3D()})
        self.K = np.array(self.K); self.c2w = np.array(self.c2w); self.w2c = np.array(self.w2c)
        n = len(self.names)
        self.test_ids = [i for i in range(n) if i % test_every == 0]
        self.train_ids = [i for i in range(n) if i % test_every != 0]
        self._pid_index = {pid: k for k, pid in enumerate(rec.points3D.keys())}

    def __len__(self):
        return len(self.names)

    def neighbours(self, i, k=6):
        """Views sharing the most sparse points with view i (for MVS)."""
        shared = [(len(self.point_ids[i] & self.point_ids[j]), j) for j in range(len(self)) if j != i]
        shared.sort(reverse=True)
        return [j for c, j in shared[:k] if c > 30]

    def depth_range(self, i):
        """Robust near/far from sparse points seen in view i (normalised units)."""
        idx = [self._pid_index[p] for p in self.point_ids[i]]
        P = self.points[idx]
        z = (P @ self.w2c[i][:3, :3].T + self.w2c[i][:3, 3])[:, 2]
        z = z[z > 0]
        return float(np.percentile(z, 1)) * 0.8, float(np.percentile(z, 99)) * 1.2


def look_at_orbit(scene, n=120, radius=None, height=None):
    """Smooth orbit around the arch for video rendering (camera-to-world, OpenCV)."""
    C = scene.c2w[:, :3, 3]
    up = -np.mean(scene.c2w[:, :3, 1], 0); up /= np.linalg.norm(up)
    r = radius or float(np.median(np.linalg.norm(C, axis=1))) * scene.norm.get("orbit_scale", 0.9)
    h = height if height is not None else float(np.median(C @ up))
    a = np.cross(up, [1, 0, 0]); a /= np.linalg.norm(a); b = np.cross(up, a)
    poses = []
    for th in np.linspace(0, 2 * np.pi, n, endpoint=False):
        cpos = r * (np.cos(th) * a + np.sin(th) * b) + h * up
        target = 0.3 * up * 0  # look at origin
        z = target - cpos; z /= np.linalg.norm(z)
        x = np.cross(z, up); x /= np.linalg.norm(x)  # OpenCV: x right, y down, z fwd
        y = np.cross(z, x)
        c2w = np.eye(4); c2w[:3, 0], c2w[:3, 1], c2w[:3, 2], c2w[:3, 3] = x, y, z, cpos
        poses.append(c2w)
    return np.array(poses), up


def psnr(a, b):
    return float(-10 * np.log10(np.mean((a - b) ** 2) + 1e-12))


def color_correct(pred, gt):
    """Fit per-image affine colour transform pred->gt (least squares) — makes
    PSNR comparable for in-the-wild photos with unknown exposure/white balance."""
    X = np.concatenate([pred.reshape(-1, 3), np.ones((pred.size // 3, 1))], 1)
    A, *_ = np.linalg.lstsq(X, gt.reshape(-1, 3), rcond=None)
    return np.clip(X @ A, 0, 1).reshape(gt.shape)
