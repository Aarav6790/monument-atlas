"""Train and evaluate our NeRF (nerf/model.py) on one monument (dataset.json format, see data_prep/).

Kept identical to the 3DGS side so the numbers compare like-for-like:
  * split: every 8th frame of the final dataset.json is held out (train_gs.py, test_every=8)
  * person masks: masked pixels are excluded from the loss
  * eval: render the test view at full dataset resolution, fit a 3x3+bias colour
    transform on the LEFT half (Adam, L1, 200 steps, as train_gs.py), score PSNR / SSIM
    (11x11 Gaussian window, sigma 1.5) on the RIGHT half only
  * orbit: the same coverage-fitted path as render_orbit.py (focus point, arc, crop
    radius, push-out, framing focal, foreground near plane), 240 frames @ 30 fps

Usage:
  python nerf/train_nerf.py --data data/sites/Taj_Mahal --out outputs/nerf/Taj_Mahal --iters 6000 --fast_eval
  python nerf/train_nerf.py --data data/sites/Taj_Mahal_drone --out outputs/nerf/Taj_drone --no_drone   # drone test
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn.functional as F
import imageio.v2 as imageio
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import NeRF, render_rays, get_rays, dev  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402
_ro = paths.numpy_only_render_orbit()  # the coverage-fitted camera path code shared with the 3DGS renderer
focus_point, look_at_viewmat, build_path = _ro.focus_point, _ro.look_at_viewmat, _ro.build_path


def free_mem():
    if dev.type == "cuda": torch.cuda.empty_cache()
    elif dev.type == "mps": torch.mps.empty_cache()


def _hardware():
    import platform
    if dev.type == "cuda":
        return f"{torch.cuda.get_device_name(0)}, PyTorch CUDA"
    if dev.type == "mps":
        return f"Apple silicon ({platform.machine()}), PyTorch MPS"
    return "CPU"


HARDWARE = _hardware()


def qrot(q):
    q = np.asarray(q, float); q = q / np.linalg.norm(q); w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gaussian_window(ws=11, sigma=1.5):
    g = torch.arange(ws, dtype=torch.float32, device=dev) - ws // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None]


def ssim(a, b, win):
    pad = win.shape[-1] // 2; w = win.expand(3, 1, *win.shape[-2:])
    mu_a = F.conv2d(a, w, padding=pad, groups=3); mu_b = F.conv2d(b, w, padding=pad, groups=3)
    aa = F.conv2d(a * a, w, padding=pad, groups=3) - mu_a ** 2
    bb = F.conv2d(b * b, w, padding=pad, groups=3) - mu_b ** 2
    ab = F.conv2d(a * b, w, padding=pad, groups=3) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu_a * mu_b + c1) * (2 * ab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (aa + bb + c2))).mean()


class HandoffScene:
    """Loads dataset.json; normalises world' = (world - centre) * scale (scene in unit ball)."""

    def __init__(self, root, max_side, test_every=8, norm_frac=2.0, obj_quantile=0.45, no_drone=False):
        self.root = root
        self.meta = json.load(open(os.path.join(root, "dataset.json"), encoding="utf-8"))
        fr = self.meta["frames"]
        pts = np.load(os.path.join(root, "points.npz"))["xyz"].astype(np.float64)
        # extra (drone) frames are training data only: centre, scale, orbit and the tourist split come from the tourist photos
        self.ground_ids = [k for k, f in enumerate(fr) if f.get("source") != "drone"]
        drone = [k for k, f in enumerate(fr) if f.get("source") == "drone"]
        # same centre and monument radius as render_orbit.py
        c = focus_point([fr[k] for k in self.ground_ids], np.array(self.meta["center"], float))
        if not np.all(np.isfinite(c)):
            c = np.array(self.meta["center"], float)
        self.center = c
        self.obj_radius = float(np.quantile(np.linalg.norm(pts - c, axis=1), obj_quantile))
        # the crop sphere of render_orbit (2 x monument radius) becomes the unit ball
        self.scale = 1.0 / (norm_frac * self.obj_radius)
        self.K, self.c2w, self.hw, self.K_full, self.hw_full = [], [], [], [], []
        self.images, self.masks, self.files = [], [], []
        for f in fr:
            R = qrot(f["qvec"]); t = np.array(f["tvec"], float)
            w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = (R @ c + t) * self.scale
            self.c2w.append(np.linalg.inv(w2c))
            Wf, Hf = f["w"], f["h"]
            Kf = np.array([[f["fx"], 0, f["cx"]], [0, f["fy"], f["cy"]], [0, 0, 1]])
            s = min(1.0, max_side / max(Wf, Hf)); W, H = int(round(Wf * s)), int(round(Hf * s))
            K = Kf.copy(); K[0] *= W / Wf; K[1] *= H / Hf
            self.K.append(K); self.hw.append((H, W)); self.K_full.append(Kf); self.hw_full.append((Hf, Wf))
            self.files.append(f["file"])
            img = Image.open(os.path.join(root, "images", f["file"])).convert("RGB")
            self.images.append(np.asarray(img.resize((W, H), Image.LANCZOS)))
            mp = os.path.join(root, "masks", f["file"].replace(".jpg", ".png"))
            if os.path.exists(mp):
                m = Image.open(mp).convert("L").resize((W, H), Image.NEAREST)
                self.masks.append(np.asarray(m) > 127)
            else:
                self.masks.append(np.ones((H, W), bool))
        self.K = np.array(self.K); self.c2w = np.array(self.c2w)
        n = len(fr)
        self.test_ids = [self.ground_ids[j] for j in range(0, len(self.ground_ids), test_every)]  # = every 8th when no drone frames
        # held-out drone frames: global index % 8 == 0, the same rule as gaussian_splatting/train_gs.py (test_idx = allidx[::8])
        self.aerial_test_ids = [k for k in drone if k % test_every == 0]
        held = set(self.test_ids) | set(self.aerial_test_ids)
        self.train_ids = [i for i in range(n) if i not in held and not (no_drone and fr[i].get("source") == "drone")]

    def full_image(self, i):
        return np.asarray(Image.open(os.path.join(self.root, "images", self.files[i])).convert("RGB"))


@torch.no_grad()
def render(model, K, c2w, H, W, app, chunk=16384, near=0.0, crop=None, sigma_min=0.0):
    K = torch.tensor(K, dtype=torch.float32, device=dev); c2w = torch.tensor(c2w, dtype=torch.float32, device=dev)
    o, d = get_rays(K, c2w, H, W, dev)
    d = d / d.norm(dim=-1, keepdim=True)
    if near > 0:
        o = o + d * near  # foreground near plane: start the rays past it
    if crop is not None:  # radial crop (render_orbit --crop-radius-frac): no density outside
        base = NeRF.density.__get__(model)
        def cropped(x):
            s, g = base(x)
            keep = (x.norm(dim=-1) <= crop) & (s >= sigma_min)  # crop + thin-haze cleanup
            return s * keep.float(), g
        model.density = cropped
    cols = []
    for i in range(0, o.shape[0], chunk):
        n = min(chunk, o.shape[0] - i)
        c, _, _, _ = render_rays(model, o[i:i + n], d[i:i + n], app.expand(n, -1), train=False)
        cols.append(c)
    if crop is not None:
        del model.density
    return torch.cat(cols).reshape(H, W, 3).clamp(0, 1)


def to_c2w(vm, sc):
    """COLMAP world->cam from render_orbit -> our normalised cam->world."""
    R, t = vm[:3, :3].astype(float), vm[:3, 3].astype(float)
    w2c = np.eye(4); w2c[:3, :3] = R; w2c[:3, 3] = (R @ sc.center + t) * sc.scale
    return np.linalg.inv(w2c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=10000)
    ap.add_argument("--rays", type=int, default=4096)
    ap.add_argument("--max_side", type=int, default=640, help="training resolution (eval is at full res)")
    ap.add_argument("--fast_eval", action="store_true", help="render test views at training res, bicubic-upsample to full res, score at full res")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--sigma_min", type=float, default=8.0, help="video only: drop density below this (removes thin haze/floaters)")
    ap.add_argument("--metrics_file", default="metrics.json")
    ap.add_argument("--aerial_from", default="", help="with --skip_train: score this model on the aerial (drone) test frames of another dataset dir")
    ap.add_argument("--video_scale", type=float, default=0.5, help="render orbit at this fraction of 1600x900, then upscale")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--modes", default="auto", help="auto = orbit, plus ascend for 360-degree scenes")
    ap.add_argument("--skip_eval", action="store_true", help="with --skip_train: only re-render videos")
    ap.add_argument("--no_drone", action="store_true", help="baseline: train on tourist photos only (drone frames still scored as the aerial test)")
    ap.add_argument("--elev_top", type=float, default=None, help="ascend video: top elevation in degrees (default as render_orbit.py)")
    ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    sc = HandoffScene(a.data, a.max_side, no_drone=a.no_drone)
    tr = sc.train_ids
    print(f"{sc.meta.get('label')}: {len(sc.files)} frames, train {len(tr)}, test {len(sc.test_ids)}, "
          f"obj radius {sc.obj_radius:.2f}, scale {sc.scale:.3f}, load {time.time()-t0:.0f}s", flush=True)

    model = NeRF(len(sc.files)).to(dev)
    ck = os.path.join(a.out, "nerf_model.pt")
    tr_t = torch.tensor(tr, device=dev)
    if a.skip_train and os.path.exists(ck):
        model.load_state_dict(torch.load(ck, map_location=dev))
        mp = os.path.join(a.out, "metrics.json")
        train_min = json.load(open(mp)).get("train_minutes") if os.path.exists(mp) else None
    else:
        Hm = max(sc.hw[i][0] for i in tr); Wm = max(sc.hw[i][1] for i in tr)
        imgs = torch.zeros(len(tr), Hm, Wm, 3, dtype=torch.uint8)
        msk = torch.zeros(len(tr), Hm, Wm, dtype=torch.bool)
        for k, i in enumerate(tr):
            h, w = sc.hw[i]; imgs[k, :h, :w] = torch.from_numpy(sc.images[i]); msk[k, :h, :w] = torch.from_numpy(sc.masks[i])
        imgs, msk = imgs.to(dev), msk.to(dev)
        hw = torch.tensor([sc.hw[i] for i in tr], device=dev).float()
        Ks = torch.tensor(sc.K[tr], dtype=torch.float32, device=dev)
        c2ws = torch.tensor(sc.c2w[tr], dtype=torch.float32, device=dev)
        opt = torch.optim.Adam([
            {"params": model.grid.parameters(), "lr": 1e-2, "eps": 1e-15},
            {"params": list(model.sigma_net.parameters()) + list(model.rgb_net.parameters()), "lr": 1e-2, "weight_decay": 1e-6},
            {"params": model.app.parameters(), "lr": 5e-3}])
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: 0.05 ** min(it / a.iters, 1))
        log = open(os.path.join(a.out, "nerf_log.txt"), "w")
        t1 = time.time()
        for it in range(1, a.iters + 1):
            k = torch.randint(0, len(tr), (a.rays,), device=dev)
            u = (torch.rand(a.rays, device=dev) * hw[k, 1]).floor(); v = (torch.rand(a.rays, device=dev) * hw[k, 0]).floor()
            gt = imgs[k, v.long(), u.long()].float() / 255
            m = msk[k, v.long(), u.long()].float()
            K = Ks[k]; c2w = c2ws[k]
            dc = torch.stack([(u + 0.5 - K[:, 0, 2]) / K[:, 0, 0], (v + 0.5 - K[:, 1, 2]) / K[:, 1, 1], torch.ones_like(u)], -1)
            d = (c2w[:, :3, :3] @ dc[..., None])[..., 0]; d = d / d.norm(dim=-1, keepdim=True)
            col, _, _, dist = render_rays(model, c2w[:, :3, 3], d, model.app(tr_t[k]))
            ch = torch.sqrt((col - gt) ** 2 + 1e-3).mean(-1)
            loss = (ch * m).sum() / m.sum().clamp_min(1) + 1e-3 * dist
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if it % 500 == 0:
                mse = (((col - gt) ** 2).mean(-1) * m).sum() / m.sum().clamp_min(1)
                msg = f"it {it} psnr {-10*math.log10(mse.item()):.2f} {time.time()-t1:.0f}s"
                print(msg, flush=True); log.write(msg + "\n"); log.flush()
            if it % 5000 == 0 or it == a.iters:
                torch.save(model.state_dict(), ck)
        train_min = (time.time() - t1) / 60
        del imgs, msk; free_mem()

    mean_app = model.app.weight[tr_t].mean(0, keepdim=True)
    if a.aerial_from:
        sc2 = HandoffScene(a.aerial_from, a.max_side)
        p_, s_, r_ = eval_ids(a, sc2, model, sc2.aerial_test_ids, mean_app, "aerial_")
        json.dump({"psnr_aerial": p_, "ssim_aerial": s_, "psnr_identity_colour_aerial": r_, "n_test_aerial": len(sc2.aerial_test_ids),
                   "note": "model trained WITHOUT drone frames, scored on held-out drone frames"},
                  open(os.path.join(a.out, "metrics_aerial.json"), "w"), indent=1)
        print("AERIAL", p_, s_, flush=True)
    if not a.skip_eval:
        evaluate(a, sc, model, tr, mean_app, train_min)
    if not a.no_video:
        render_videos(a, sc, model, mean_app)
    print(f"DONE total {(time.time()-t0)/60:.1f} min", flush=True)


def evaluate(a, sc, model, tr, mean_app, train_min):
    # ---------------- held-out evaluation (same protocol as train_gs.py)
    t2 = time.time()
    p_, s_, r_ = eval_ids(a, sc, model, sc.test_ids, mean_app, "")
    extra = {}
    if sc.aerial_test_ids:
        pa, sa, ra = eval_ids(a, sc, model, sc.aerial_test_ids, mean_app, "aerial_")
        extra = {"psnr_aerial": pa, "ssim_aerial": sa, "psnr_identity_colour_aerial": ra, "n_test_aerial": len(sc.aerial_test_ids),
                 "n_train_drone": sum(1 for i in tr if sc.meta["frames"][i].get("source") == "drone")}
    res = {"scene_id": sc.meta["scene_id"], "label": sc.meta.get("label", ""), "method": "our NeRF (nerf/model.py: tri-plane+voxel grid, NeRF-W appearance, mip-NeRF360 contraction)",
           "n_train": len(tr), "n_test": len(sc.test_ids), "iters": a.iters, "rays_per_iter": a.rays,
           "train_resolution_max_side": a.max_side, "eval_resolution": ("rendered at training res, bicubic-upsampled to full dataset res, scored at full res" if a.fast_eval else "rendered and scored at full dataset resolution (max side 1400)"),
           "psnr": p_, "ssim": s_, "psnr_identity_colour": r_,
           "eval_protocol": "appearance fitted on left half, scored on right half (same as train_gs.py); test = every 8th frame",
           "train_minutes": train_min, "eval_minutes": (time.time() - t2) / 60,
           "arc_deg": sc.meta.get("arc_deg"), "hardware": HARDWARE, **extra}
    json.dump(res, open(os.path.join(a.out, a.metrics_file), "w"), indent=1)
    print("METRICS", json.dumps({k: res[k] for k in ("psnr", "ssim", "psnr_identity_colour", "train_minutes")}), flush=True)


def eval_ids(a, sc, model, ids, mean_app, tag):
    win = gaussian_window()
    psnrs, ssims, raws = [], [], []
    td = os.path.join(a.out, "test_views"); os.makedirs(td, exist_ok=True)
    t2 = time.time()
    for n, i in enumerate(ids):
        H, W = sc.hw_full[i]
        if a.fast_eval:
            h, w = sc.hw[i]
            base = render(model, sc.K[i], sc.c2w[i], h, w, mean_app).permute(2, 0, 1)[None]
            base = F.interpolate(base, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)
        else:
            base = render(model, sc.K_full[i], sc.c2w[i], H, W, mean_app).permute(2, 0, 1)[None]
        gt = torch.from_numpy(sc.full_image(i)).to(dev).float().permute(2, 0, 1)[None] / 255
        raws.append(-10 * math.log10(max(((base - gt) ** 2).mean().item(), 1e-12)))
        half = W // 2
        M = torch.eye(3, device=dev).requires_grad_(True); b = torch.zeros(3, device=dev).requires_grad_(True)
        opt = torch.optim.Adam([M, b], lr=5e-3)
        for _ in range(200):
            fit = torch.einsum("ij,bjhw->bihw", M, base[..., :half]) + b[None, :, None, None]
            l = (fit.clamp(0, 1) - gt[..., :half]).abs().mean()
            opt.zero_grad(set_to_none=True); l.backward(); opt.step()
        with torch.no_grad():
            outp = (torch.einsum("ij,bjhw->bihw", M, base[..., half:]) + b[None, :, None, None]).clamp(0, 1)
            tgt = gt[..., half:]
            psnrs.append(-10 * math.log10(max(((outp - tgt) ** 2).mean().item(), 1e-12)))
            ssims.append(ssim(outp, tgt, win).item())
            if n % 4 == 0:
                cat = torch.cat([gt[0], base[0]], 2).permute(1, 2, 0).cpu().numpy()
                imageio.imwrite(os.path.join(td, f"{tag}{i:03d}_gt_vs_nerf.jpg"), (cat * 255).astype(np.uint8))
        print(f"  {tag}test {n+1}/{len(ids)}  psnr {psnrs[-1]:.2f} ssim {ssims[-1]:.3f}  {time.time()-t2:.0f}s", flush=True)
    return float(np.mean(psnrs)), float(np.mean(ssims)), float(np.mean(raws))



def render_videos(a, sc, model, mean_app):
    # ---------------- coverage-fitted orbit (same path as render_orbit.py defaults)
    meta = dict(sc.meta); meta["center"] = sc.center.tolist()
    elevs = np.array([meta["frames"][k]["elev"] for k in sc.ground_ids])  # same path with or without drone frames
    elev_base = float(np.clip(np.median(elevs), -5.0, 45.0))
    train_top = float(np.percentile(elevs, 95))
    elev_top = max(a.elev_top if a.elev_top is not None else min(train_top + 18.0, 35.0), elev_base)
    crop_r = 2.0 * sc.obj_radius
    eff = max(1.0, crop_r * 1.35 / meta["median_radius"])
    Wv, Hv = int(1600 * a.video_scale), int(900 * a.video_scale)
    modes = (["orbit", "ascend"] if float(meta.get("arc_deg", 0)) >= 350 else ["orbit"]) if a.modes == "auto" else a.modes.split(",")
    for mode in modes:
        vms, az, el, target = build_path(meta, a.frames, mode, eff, elev_base, elev_top, 0.12, sc.obj_radius)
        dist0 = float(np.linalg.norm(-vms[0][:3, :3].T @ vms[0][:3, 3] - target))
        f = min((900 / 2.0) / (sc.obj_radius * 1.25 / dist0), 4.0 * 900) * a.video_scale
        K = np.array([[f, 0, Wv / 2], [0, f, Hv / 2], [0, 0, 1]])
        near = max(0.15 * sc.obj_radius, dist0 - sc.obj_radius * 1.15) * sc.scale
        w = imageio.get_writer(os.path.join(a.out, f"orbit_{mode}.mp4"), fps=30, codec="libx264", quality=8, macro_block_size=1)
        t3 = time.time()
        for j, vm in enumerate(vms):
            img = render(model, K, to_c2w(vm, sc), Hv, Wv, mean_app, near=near, crop=1.0, sigma_min=a.sigma_min)
            img = (img.cpu().numpy() * 255).astype(np.uint8)
            if a.video_scale != 1.0:
                img = np.asarray(Image.fromarray(img).resize((1600, 900), Image.LANCZOS))
            w.append_data(img)
            if mode == "orbit" and j % 60 == 0:
                imageio.imwrite(os.path.join(a.out, f"still_{j:04d}.png"), img)
            if j % 30 == 0:
                print(f"  {mode} frame {j}/{a.frames}  {time.time()-t3:.0f}s", flush=True)
        w.close()
        json.dump({"mode": mode, "frames": a.frames, "fps": 30, "arc_deg": meta.get("arc_deg"),
                   "az_range": [float(az.min()), float(az.max())], "elev_range": [float(el.min()), float(el.max())],
                   "train_elev_p95": train_top, "elev_extrapolated_deg": float(max(0, el.max() - train_top)),
                   "orbit_radius": float(meta["median_radius"] * eff), "obj_radius": sc.obj_radius,
                   "render_resolution": [Wv, Hv], "output_resolution": [1600, 900]},
                  open(os.path.join(a.out, f"render_info_{mode}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
