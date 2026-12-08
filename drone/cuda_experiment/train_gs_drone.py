"""[taj_drone_laptopA] Copy of laptop A's train_gs.py with two changes for the drone experiment:
  1. scene_scale from tourist cameras only, so it matches the tourist-only run
  2. held-out frames scored separately: "psnr"/"ssim" = tourist photos (comparable to the tourist-only run),
     "psnr_aerial"/"ssim_aerial" = held-out drone frames ("source": "drone" in dataset.json)
  Everything else (split rule every 8th frame, losses, densification, eval protocol) is unchanged.

Custom 3D Gaussian Splatting trainer for MegaScenes monument scenes.

Only the differentiable rasteriser comes from gsplat; the training loop, data
handling, per-image appearance correction, loss masking, memory capping and
export are written here so they can be tuned for internet tourist photos on an
8 GB laptop GPU.

Two things matter for this data that a vanilla 3DGS trainer does not handle:

* Exposure and white balance vary wildly between Wikimedia photos. We learn a
  per-image affine colour transform applied to the render before the loss, so
  the Gaussians model geometry and albedo instead of soaking up one photo's
  colour cast. Renders use the identity transform, giving a consistent video.
* Tourists are in the frame. If masks/ exists, person pixels are excluded from
  the loss so people do not get baked in as floaters.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

C0 = 0.28209479177387814  # SH band-0 constant


def rgb_to_sh0(rgb):
    return (rgb - 0.5) / C0


def sh0_to_rgb(sh0):
    return sh0 * C0 + 0.5


def qvec2rotmat_t(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    R = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
    ], dim=-1).reshape(-1, 3, 3)
    return R


def gaussian_window(ws, sigma, device):
    g = torch.arange(ws, dtype=torch.float32, device=device) - ws // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(a, b, win, mask=None):
    """SSIM on [1,3,H,W] tensors, averaged over valid pixels."""
    ws = win.shape[-1]
    pad = ws // 2
    w = win.expand(a.shape[1], 1, ws, ws)
    mu_a = F.conv2d(a, w, padding=pad, groups=a.shape[1])
    mu_b = F.conv2d(b, w, padding=pad, groups=b.shape[1])
    aa = F.conv2d(a * a, w, padding=pad, groups=a.shape[1]) - mu_a ** 2
    bb = F.conv2d(b * b, w, padding=pad, groups=b.shape[1]) - mu_b ** 2
    ab = F.conv2d(a * b, w, padding=pad, groups=a.shape[1]) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * ab + c2)) / \
        ((mu_a ** 2 + mu_b ** 2 + c1) * (aa + bb + c2))
    if mask is not None:
        m = mask.expand_as(s)
        return (s * m).sum() / m.sum().clamp(min=1.0)
    return s.mean()


class Dataset:
    """Holds every selected image in CPU RAM as uint8 and serves one at a time."""

    def __init__(self, root, test_every=8, device="cuda"):
        import cv2
        self.root = root
        self.device = device
        meta = json.load(open(os.path.join(root, "dataset.json"), encoding="utf-8"))
        self.meta = meta
        frames = meta["frames"]
        mask_dir = os.path.join(root, "masks")
        self.has_masks = os.path.isdir(mask_dir)

        self.imgs, self.masks, self.Ks, self.viewmats, self.sizes = [], [], [], [], []
        qs = torch.tensor([f["qvec"] for f in frames], dtype=torch.float32)
        Rs = qvec2rotmat_t(qs).numpy()
        for i, f in enumerate(frames):
            p = os.path.join(root, "images", f["file"])
            im = cv2.imread(p, cv2.IMREAD_COLOR)
            if im is None:
                raise RuntimeError("cannot read %s" % p)
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            self.imgs.append(torch.from_numpy(np.ascontiguousarray(im)))
            if self.has_masks:
                mp = os.path.join(mask_dir, f["file"].replace(".jpg", ".png"))
                if os.path.exists(mp):
                    mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
                    if mk is not None and mk.shape[:2] != im.shape[:2]:
                        mk = cv2.resize(mk, (im.shape[1], im.shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
                    self.masks.append(torch.from_numpy((mk > 127).astype(np.uint8))
                                      if mk is not None else None)
                else:
                    self.masks.append(None)
            else:
                self.masks.append(None)
            K = np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1]],
                         dtype=np.float32)
            self.Ks.append(K)
            vm = np.eye(4, dtype=np.float32)
            vm[:3, :3] = Rs[i]
            vm[:3, 3] = np.array(f["tvec"], dtype=np.float32)
            self.viewmats.append(vm)
            self.sizes.append((f["w"], f["h"]))
        self.Ks = torch.from_numpy(np.stack(self.Ks))
        self.viewmats = torch.from_numpy(np.stack(self.viewmats))
        n = len(frames)
        allidx = np.arange(n)
        self.test_idx = allidx[::test_every] if test_every > 0 else np.array([], int)
        self.train_idx = np.array([i for i in allidx if i not in set(self.test_idx.tolist())])

    def get(self, i):
        img = self.imgs[i].to(self.device, non_blocking=True).float() / 255.0
        img = img.permute(2, 0, 1)[None]  # [1,3,H,W]
        m = self.masks[i] if self.masks else None
        if m is not None:
            m = m.to(self.device).float()[None, None]
        return img, m, self.Ks[i].to(self.device)[None], \
            self.viewmats[i].to(self.device)[None]


def knn_scale(xyz, k=3):
    """Initial Gaussian size: mean distance to k nearest neighbours.

    Done on CPU with a KD-tree. A dense GPU cdist over a few hundred thousand
    init points would need several GB and OOM an 8 GB card.
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(xyz)), algorithm="kd_tree")
    nn.fit(xyz)
    d, _ = nn.kneighbors(xyz)
    out = d[:, 1:].mean(axis=1) if d.shape[1] > 1 else np.full(len(xyz), 1e-3)
    return np.clip(out, 1e-7, None)


def build_params(points, rgb, sh_degree, device):
    n = len(points)
    means = torch.from_numpy(points).float()
    scales = torch.log(torch.from_numpy(knn_scale(points)).float())[:, None].repeat(1, 3)
    quats = torch.zeros(n, 4)
    quats[:, 0] = 1.0
    opac = torch.logit(torch.full((n,), 0.1))
    col = torch.from_numpy(rgb.astype(np.float32) / 255.0)
    sh0 = rgb_to_sh0(col)[:, None, :]
    nrest = (sh_degree + 1) ** 2 - 1
    shN = torch.zeros(n, nrest, 3)
    p = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(means),
        "scales": torch.nn.Parameter(scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(opac),
        "sh0": torch.nn.Parameter(sh0),
        "shN": torch.nn.Parameter(shN),
    }).to(device)
    return p


def make_optimizers(params, scene_scale, batch_scale=1.0):
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20.0,
    }
    return {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k] * batch_scale}],
                                eps=1e-15 / batch_scale,
                                betas=(1 - batch_scale * (1 - 0.9),
                                       1 - batch_scale * (1 - 0.999)))
            for k in lrs}


def export_ply(path, params, sh_degree):
    """Write the standard INRIA 3DGS .ply so common viewers can open it."""
    means = params["means"].detach().cpu().numpy()
    scales = params["scales"].detach().cpu().numpy()
    quats = params["quats"].detach().cpu().numpy()
    quats = quats / np.linalg.norm(quats, axis=1, keepdims=True)
    opac = params["opacities"].detach().cpu().numpy().reshape(-1, 1)
    sh0 = params["sh0"].detach().cpu().numpy().reshape(len(means), -1)
    shN = params["shN"].detach().cpu().numpy()
    shN = shN.transpose(0, 2, 1).reshape(len(means), -1)  # viewer channel order
    n = len(means)

    names = ["x", "y", "z", "nx", "ny", "nz"]
    names += ["f_dc_%d" % i for i in range(sh0.shape[1])]
    names += ["f_rest_%d" % i for i in range(shN.shape[1])]
    names += ["opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]
    data = np.concatenate(
        [means, np.zeros((n, 3), np.float32), sh0, shN, opac, scales, quats],
        axis=1).astype(np.float32)
    with open(path, "wb") as f:
        f.write(b"ply\nformat binary_little_endian 1.0\n")
        f.write(("element vertex %d\n" % n).encode())
        for nm in names:
            f.write(("property float %s\n" % nm).encode())
        f.write(b"end_header\n")
        f.write(data.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=15000)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--cap", type=int, default=1_200_000,
                    help="hard ceiling on Gaussians (8 GB VRAM safety)")
    ap.add_argument("--test-every", type=int, default=8)
    ap.add_argument("--ssim-weight", type=float, default=0.2)
    ap.add_argument("--appearance", type=int, default=1)
    ap.add_argument("--grow-grad2d", type=float, default=0.0002)
    ap.add_argument("--aniso-reg", type=float, default=0.01,
                    help="weight penalising elongated Gaussians (glass shards)")
    ap.add_argument("--aniso-limit", type=float, default=8.0,
                    help="max tolerated max/min scale ratio before penalty")
    # Measured on Qutb Minar: pruning at 0.05 removed 124k of 489k Gaussians
    # and gutted the model -- most held-out views rendered nearly blank, PSNR
    # 13.9. Plenty of legitimate Gaussians sit between 0.005 and 0.05 and
    # contribute through alpha compositing. 0.005 is the standard 3DGS value
    # and matches what the densification strategy already prunes at, so this
    # final pass is now a safety net rather than a second, harsher filter.
    ap.add_argument("--min-opacity", type=float, default=0.005,
                    help="post-training cleanup: drop Gaussians fainter than this")
    ap.add_argument("--max-scale-frac", type=float, default=0.0,
                    help="post-training cleanup: drop Gaussians bigger than this "
                         "fraction of the scene scale (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-drone", action="store_true",
                    help="[drone experiment] baseline: train on tourist photos only; drone frames are still scored as the aerial test")
    ap.add_argument("--log-every", type=int, default=500)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda"
    os.makedirs(a.out, exist_ok=True)

    ds = Dataset(a.data, test_every=a.test_every, device=device)
    if a.no_drone:  # [drone experiment] tourist-only baseline on the identical dataset and split
        ds.train_idx = np.array([i for i in ds.train_idx if ds.meta["frames"][i].get("source") != "drone"])
    pts = np.load(os.path.join(a.data, "points.npz"))
    xyz, rgb = pts["xyz"].astype(np.float64), pts["rgb"]

    cam_centers = []
    for i in range(len(ds.viewmats)):
        if ds.meta["frames"][i].get("source") == "drone":
            continue  # [drone experiment] scene_scale from tourist cameras only
        vm = ds.viewmats[i].numpy()
        cam_centers.append(-vm[:3, :3].T @ vm[:3, 3])
    cam_centers = np.stack(cam_centers)
    # Robust scene scale. Using .max() (as reference 3DGS does on curated
    # captures) lets a single stray camera define the scene: on these
    # internet photo sets it inflated Amber Fort to 35.8 against a typical
    # camera radius of 4.5. That is corrosive, because scene_scale sets both
    # the position learning rate AND densification's size-pruning thresholds
    # -- so positions jittered at ~4x the intended rate while oversized,
    # needle-shaped Gaussians escaped pruning. Those needles are the "broken
    # glass" artifact. A high percentile about the median is outlier-safe.
    cc_mid = np.median(cam_centers, axis=0)
    cc_d = np.linalg.norm(cam_centers - cc_mid, axis=1)
    scene_scale = float(np.percentile(cc_d, 90))
    raw_scale = float(cc_d.max())
    if raw_scale > 2.0 * scene_scale:
        print("scene scale: using robust %.2f instead of max %.2f "
              "(%d outlier cameras)"
              % (scene_scale, raw_scale, int((cc_d > 2 * scene_scale).sum())))
    print("scene_scale %.3f | init pts %d | train %d | test %d"
          % (scene_scale, len(xyz), len(ds.train_idx), len(ds.test_idx)))

    params = build_params(xyz, rgb, a.sh_degree, device)
    opts = make_optimizers(params, scene_scale)

    # Internet photo sets are sparse per viewpoint, so densify a little more
    # eagerly than the defaults and keep refining for half the schedule.
    strategy = DefaultStrategy(verbose=False, refine_stop_iter=int(a.iters * 0.5),
                               reset_every=3000, refine_every=100,
                               grow_grad2d=a.grow_grad2d,
                               refine_start_iter=500)
    state = strategy.initialize_state(scene_scale=scene_scale)
    strategy.check_sanity(params, opts)

    napp = len(ds.meta["frames"])
    app_M = torch.nn.Parameter(torch.eye(3, device=device)[None].repeat(napp, 1, 1))
    app_b = torch.nn.Parameter(torch.zeros(napp, 3, device=device))
    app_opt = torch.optim.Adam([app_M, app_b], lr=1e-3) if a.appearance else None

    win = gaussian_window(11, 1.5, device)
    means_lr0 = 1.6e-4 * scene_scale
    t0 = time.time()
    train_idx = ds.train_idx.copy()
    order = np.random.permutation(train_idx)
    ptr = 0

    for step in range(a.iters):
        if ptr >= len(order):
            order = np.random.permutation(train_idx)
            ptr = 0
        i = int(order[ptr]); ptr += 1

        gt, mask, K, vm = ds.get(i)
        H, W = gt.shape[-2], gt.shape[-1]

        # exponential decay on the position LR, as in the reference 3DGS schedule
        f = 0.01 ** (step / max(a.iters - 1, 1))
        for g in opts["means"].param_groups:
            g["lr"] = means_lr0 * f

        sh_deg = min(a.sh_degree, step // max(a.iters // (a.sh_degree + 1), 1))

        colors = torch.cat([params["sh0"], params["shN"]], dim=1)
        render, alphas, info = rasterization(
            means=params["means"],
            quats=params["quats"],
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=colors,
            viewmats=vm,
            Ks=K,
            width=W,
            height=H,
            sh_degree=sh_deg,
            packed=True,
            near_plane=0.01,
            render_mode="RGB",
        )
        strategy.step_pre_backward(params, opts, state, step, info)

        img = render.permute(0, 3, 1, 2).clamp(0, 1)
        if a.appearance:
            M, b = app_M[i], app_b[i]
            img = torch.einsum("ij,bjhw->bihw", M, img) + b[None, :, None, None]
            img = img.clamp(0, 1)

        if mask is not None:
            l1 = ((img - gt).abs() * mask).sum() / mask.sum().clamp(min=1.0) / 3.0
            sv = ssim(img, gt, win, mask)
        else:
            l1 = (img - gt).abs().mean()
            sv = ssim(img, gt, win)
        loss = (1 - a.ssim_weight) * l1 + a.ssim_weight * (1 - sv)

        # Needle-shaped Gaussians are what make an orbit look like it is shot
        # through broken glass: a very elongated splat catches the light and
        # renders as a shard. Clamping shapes after training does not help,
        # because the model has already fitted the images with those shapes.
        # Penalising elongation inside the loss stops them forming at all.
        if a.aniso_reg > 0:
            s = torch.exp(params["scales"])
            ratio = s.max(dim=1).values / s.min(dim=1).values.clamp(min=1e-9)
            loss = loss + a.aniso_reg * F.relu(ratio - a.aniso_limit).mean()

        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if app_opt is not None:
            app_opt.step(); app_opt.zero_grad(set_to_none=True)

        strategy.step_post_backward(params, opts, state, step, info, packed=True)

        # safety prune: keep VRAM bounded on an 8 GB card
        if params["means"].shape[0] > a.cap:
            with torch.no_grad():
                keep = torch.topk(params["opacities"],
                                  a.cap, largest=True).indices
                keep, _ = torch.sort(keep)
            for k in list(params.keys()):
                newp = torch.nn.Parameter(params[k].detach()[keep])
                params[k] = newp
                opts[k] = torch.optim.Adam(
                    [{"params": params[k],
                      "lr": opts[k].param_groups[0]["lr"]}], eps=1e-15)
            state = strategy.initialize_state(scene_scale=scene_scale)

        if step % a.log_every == 0 or step == a.iters - 1:
            print("step %6d | loss %.4f | l1 %.4f | ssim %.4f | N %7d | %.1f min"
                  % (step, loss.item(), l1.item(), sv.item(),
                     params["means"].shape[0], (time.time() - t0) / 60.0),
                  flush=True)

    # ---- floater cleanup --------------------------------------------------
    # Internet photo sets leave large, near-transparent Gaussians in weakly
    # observed space; they read as translucent smears drifting across an orbit
    # even while the building itself is sharp. They are identifiable by shape
    # rather than position: very low opacity, or physically far too big for
    # the scene. Dropping them is safe because neither kind carries detail.
    with torch.no_grad():
        opa = torch.sigmoid(params["opacities"])
        wscale = torch.exp(params["scales"]).max(dim=1).values
        keep = torch.ones_like(opa, dtype=torch.bool)
        if a.min_opacity > 0:
            keep &= opa >= a.min_opacity
        if a.max_scale_frac > 0:
            keep &= wscale <= a.max_scale_frac * scene_scale
        n_before = int(keep.numel())
        n_keep = int(keep.sum())
        if 0 < n_keep < n_before:
            idx = torch.where(keep)[0]
            for k in list(params.keys()):
                params[k] = torch.nn.Parameter(params[k].detach()[idx])
            print("floater cleanup: %d -> %d gaussians (-%.1f%%)"
                  % (n_before, n_keep, 100.0 * (1 - n_keep / n_before)),
                  flush=True)
    n_pruned = n_before - n_keep

    export_ply(os.path.join(a.out, "gaussians.ply"), params, a.sh_degree)
    torch.save({k: v.detach().cpu() for k, v in params.items()},
               os.path.join(a.out, "params.pt"))

    # ---- evaluation on the held-out split ---------------------------------
    # Each Wikimedia photo has its own exposure and white balance, which the
    # model cannot know for an unseen view. Scoring an identity-colour render
    # against it mostly measures that colour cast. So we use the standard
    # in-the-wild protocol: fit the per-image affine colour transform on the
    # LEFT half of the test image, then score on the RIGHT half only, which
    # the fit never saw. Raw identity numbers are reported alongside.
    psnrs, ssims, psnrs_raw = [], [], []
    is_drone = []  # [drone experiment] which held-out frames are drone frames
    colors_eval = torch.cat([params["sh0"], params["shN"]], dim=1)
    for i in ds.test_idx.tolist():
        gt, _, K, vm = ds.get(i)
        is_drone.append(ds.meta["frames"][i].get("source") == "drone")
        H, W = gt.shape[-2], gt.shape[-1]
        with torch.no_grad():
            render, _, _ = rasterization(
                means=params["means"], quats=params["quats"],
                scales=torch.exp(params["scales"]),
                opacities=torch.sigmoid(params["opacities"]),
                colors=colors_eval, viewmats=vm, Ks=K, width=W, height=H,
                sh_degree=a.sh_degree, packed=True, near_plane=0.01,
                render_mode="RGB")
            base = render.permute(0, 3, 1, 2).clamp(0, 1)
            mse_raw = ((base - gt) ** 2).mean().item()
            psnrs_raw.append(-10.0 * math.log10(max(mse_raw, 1e-12)))

        half = W // 2
        M = torch.eye(3, device=device).requires_grad_(True)
        b = torch.zeros(3, device=device).requires_grad_(True)
        opt = torch.optim.Adam([M, b], lr=5e-3)
        for _ in range(200):
            fit = (torch.einsum("ij,bjhw->bihw", M, base[..., :half])
                   + b[None, :, None, None])
            l = (fit.clamp(0, 1) - gt[..., :half]).abs().mean()
            opt.zero_grad(set_to_none=True)
            l.backward()
            opt.step()
        with torch.no_grad():
            out = (torch.einsum("ij,bjhw->bihw", M, base[..., half:])
                   + b[None, :, None, None]).clamp(0, 1)
            tgt = gt[..., half:]
            mse = ((out - tgt) ** 2).mean().item()
            psnrs.append(-10.0 * math.log10(max(mse, 1e-12)))
            ssims.append(ssim(out, tgt, win).item())
    # [drone experiment] split the held-out scores: tourist photos vs drone frames
    g = np.array(is_drone, bool); P_, S_, R_ = np.array(psnrs), np.array(ssims), np.array(psnrs_raw)
    psnrs, ssims, psnrs_raw = P_[~g].tolist(), S_[~g].tolist(), R_[~g].tolist()
    aerial = {"psnr_aerial": float(P_[g].mean()), "ssim_aerial": float(S_[g].mean()),
              "psnr_identity_colour_aerial": float(R_[g].mean()), "n_test_aerial": int(g.sum()),
              "n_train_drone": int(sum(ds.meta["frames"][j].get("source") == "drone" for j in ds.train_idx.tolist()))} if g.any() else {}
    res = {
        "scene_id": ds.meta["scene_id"], "label": ds.meta.get("label", ""),
        "n_train": int(len(ds.train_idx)), "n_test": int(len(psnrs)), **aerial,
        "iters": a.iters, "n_gaussians": int(params["means"].shape[0]),
        "n_floaters_pruned": int(n_pruned),
        "psnr": float(np.mean(psnrs)) if psnrs else None,
        "ssim": float(np.mean(ssims)) if ssims else None,
        "psnr_identity_colour": float(np.mean(psnrs_raw)) if psnrs_raw else None,
        "eval_protocol": "appearance fitted on left half, scored on right half",
        "minutes": (time.time() - t0) / 60.0,
        "scene_scale": scene_scale,
        "arc_deg": ds.meta.get("arc_deg"),
    }
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("DONE %s" % json.dumps(res))


if __name__ == "__main__":
    main()
