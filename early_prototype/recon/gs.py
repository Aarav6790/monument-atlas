"""3D Gaussian Splatting in pure PyTorch (no CUDA; runs on Apple MPS).

Follows Kerbl et al. 2023 closely:
  * init Gaussians from the MegaScenes SfM points
  * EWA projection of 3D covariances to 2D (Jacobian of the perspective map)
  * tile-based front-to-back alpha compositing (tiles of 8x8 px; gaussians are
    duplicated per overlapped tile, sorted by (tile, depth), composited in chunks)
  * adaptive density control: clone / split by view-space gradient, prune by opacity
  * L1 + 0.2 D-SSIM loss, SH colour up to degree 3
In-the-wild extension: a per-image 3x3 colour matrix + bias ("appearance
affine") that soaks up exposure / white-balance differences between photos.

Usage: python recon/gs.py --iters 7000
"""
import argparse, os, time, math
import numpy as np
import torch, torch.nn.functional as F
import imageio.v2 as imageio
from scipy.spatial import cKDTree
from common import Scene, look_at_orbit, psnr, color_correct, RESULTS, video_camera
from nerf import sh_enc

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
OUT = os.path.join(RESULTS, "gs")
TILE = 8
MAX_ELEMS = 40_000_000  # training budget for (blocks x K x pixels) ~ 2-3 GB of autograd state


class MemoryBudget(Exception):
    pass


def quat_to_rot(q):
    q = F.normalize(q, dim=-1); w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


class Gaussians:
    def __init__(self, xyz, rgb):
        n = len(xyz)
        d, _ = cKDTree(xyz).query(xyz, k=4)
        s = np.clip(d[:, 1:].mean(1), 1e-4, 0.05)
        self.p = {
            "means": torch.tensor(xyz, dtype=torch.float32),
            "scales": torch.log(torch.tensor(s, dtype=torch.float32))[:, None].repeat(1, 3),
            "quats": torch.tensor([[1., 0, 0, 0]]).repeat(n, 1),
            "opac": torch.logit(torch.full((n,), 0.1)),
            "sh0": ((torch.tensor(rgb, dtype=torch.float32) - 0.5) / 0.28209479)[:, None, :],
            "shN": torch.zeros(n, 15, 3),
        }
        self.p = {k: v.to(dev).requires_grad_(True) for k, v in self.p.items()}

    def __len__(self): return self.p["means"].shape[0]


def project(G, w2c, K, H, W, sh_deg):
    R, t = w2c[:3, :3], w2c[:3, 3]
    m = G.p["means"]
    pc = m @ R.T + t
    z = pc[:, 2]
    vis = z > 0.05
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    zc = z.clamp_min(0.05)
    limx, limy = 1.3 * (W / 2) / fx, 1.3 * (H / 2) / fy
    tx = (pc[:, 0] / zc).clamp(-limx - cx / fx, limx + (W - cx) / fx) * zc
    ty = (pc[:, 1] / zc).clamp(-limy - cy / fy, limy + (H - cy) / fy) * zc
    J = torch.zeros(len(m), 2, 3, device=dev)
    J[:, 0, 0] = fx / zc; J[:, 0, 2] = -fx * tx / zc ** 2
    J[:, 1, 1] = fy / zc; J[:, 1, 2] = -fy * ty / zc ** 2
    Rq = quat_to_rot(G.p["quats"]); S = torch.exp(G.p["scales"])
    M = Rq * S[:, None, :]
    cov3 = M @ M.transpose(1, 2)
    T = J @ R[None]
    cov2 = T @ cov3 @ T.transpose(1, 2)
    a = cov2[:, 0, 0] + 0.3; b = cov2[:, 0, 1]; c = cov2[:, 1, 1] + 0.3
    det = (a * c - b * b).clamp_min(1e-8)
    conic = torch.stack([c / det, -b / det, a / det], -1)
    # opacity-aware extent: beyond k*sigma the alpha is < 1/255 and is skipped anyway
    op = torch.sigmoid(G.p["opac"]).detach()
    kk = torch.sqrt(2 * torch.log((255 * op).clamp_min(1.0)))
    radius = torch.stack([torch.ceil(kk * torch.sqrt(a)), torch.ceil(kk * torch.sqrt(c))], -1).detach()
    mean2d = torch.stack([fx * pc[:, 0] / zc + cx, fy * pc[:, 1] / zc + cy], -1)
    vis &= (op > 1 / 255) & (radius.max(-1).values < 4 * max(H, W))
    vis &= (mean2d[:, 0] + radius[:, 0] > 0) & (mean2d[:, 0] - radius[:, 0] < W) & (mean2d[:, 1] + radius[:, 1] > 0) & (mean2d[:, 1] - radius[:, 1] < H)
    # view-dependent colour
    cam_c = -R.T @ t
    dirs = F.normalize(m - cam_c, dim=-1)
    sh = torch.cat([G.p["sh0"], G.p["shN"]], 1)  # N,16,3
    basis = sh_enc(dirs)  # N,16
    nco = (sh_deg + 1) ** 2
    rgb = (basis[:, :nco, None] * sh[:, :nco]).sum(1) + 0.5
    rgb = rgb.clamp_min(0)
    return mean2d, conic, radius, z, rgb, vis


def rasterize(mean2d, conic, radius, z, rgb, opac, vis, H, W, bg, K=32):
    """Fully vectorised tile rasteriser.
    (gaussian,tile) pairs are sorted by (tile, depth) and packed into blocks of K
    gaussians.  Alpha for every (block, pixel, slot) is computed in one shot; the
    front-to-back transmittance is an exclusive cumulative sum of log(1-alpha):
    within a block via cumsum over K, across blocks of the same tile via a padded
    (tile, block) cumsum.  A few dozen big kernels instead of a python loop."""
    TX, TY = math.ceil(W / TILE), math.ceil(H / TILE)
    ntiles = TX * TY; P = TILE * TILE
    idx = torch.nonzero(vis)[:, 0]
    if len(idx) == 0:
        return bg.expand(H, W, 3).clone(), torch.zeros(H, W, device=dev)
    m2, r = mean2d[idx].detach(), radius[idx]
    x0 = ((m2[:, 0] - r[:, 0]) / TILE).floor().clamp(0, TX - 1).long(); x1 = ((m2[:, 0] + r[:, 0]) / TILE).floor().clamp(0, TX - 1).long()
    y0 = ((m2[:, 1] - r[:, 1]) / TILE).floor().clamp(0, TY - 1).long(); y1 = ((m2[:, 1] + r[:, 1]) / TILE).floor().clamp(0, TY - 1).long()
    wx, wy = x1 - x0 + 1, y1 - y0 + 1
    nt = wx * wy
    gl = torch.repeat_interleave(torch.arange(len(idx), device=dev), nt)
    start = torch.cumsum(nt, 0) - nt
    k = torch.arange(len(gl), device=dev) - start[gl]
    tile = (y0[gl] + torch.div(k, wx[gl], rounding_mode="floor")) * TX + (x0[gl] + k % wx[gl])
    rank = torch.empty_like(idx); rank[torch.argsort(z[idx].detach())] = torch.arange(len(idx), device=dev)
    order = torch.argsort(tile * len(idx) + rank[gl])
    gs_sorted = idx[gl[order]]
    counts = torch.bincount(tile[order], minlength=ntiles)
    tstart = torch.cumsum(counts, 0) - counts
    nb = torch.div(counts + K - 1, K, rounding_mode="floor")
    B = int(nb.sum().item()); nbmax = int(nb.max().item())
    tile_b = torch.repeat_interleave(torch.arange(ntiles, device=dev), nb)
    bstart = torch.cumsum(nb, 0) - nb
    blk = torch.arange(B, device=dev) - bstart[tile_b]
    j = torch.arange(K, device=dev)
    slot = blk[:, None] * K + j[None]
    valid = slot < counts[tile_b, None]
    g = gs_sorted[(tstart[tile_b, None] + slot).clamp(max=len(gs_sorted) - 1)]  # B,K
    # pixel centres of each block's tile
    py, px = torch.meshgrid(torch.arange(TILE, device=dev), torch.arange(TILE, device=dev), indexing="ij")
    px = px.reshape(1, -1).float(); py = py.reshape(1, -1).float()
    op_all = torch.sigmoid(opac)

    def alpha_of(sl):
        tb = tile_b[sl]; gg = g[sl]
        pxb = (tb % TX).float()[:, None] * TILE + px + 0.5
        pyb = torch.div(tb, TX, rounding_mode="floor").float()[:, None] * TILE + py + 0.5
        mg = mean2d[gg]; cg = conic[gg]
        dx = pxb[:, :, None] - mg[:, None, :, 0]; dy = pyb[:, :, None] - mg[:, None, :, 1]  # b,P,K
        power = -0.5 * (cg[:, None, :, 0] * dx * dx + cg[:, None, :, 2] * dy * dy) - cg[:, None, :, 1] * dx * dy
        al = (op_all[gg][:, None] * torch.exp(power.clamp(max=0))).clamp(max=0.99)
        return torch.where(valid[sl][:, None] & (al > 1 / 255), al, torch.zeros_like(al))

    flat = tile_b * nbmax + blk
    elems = B * K * P
    if torch.is_grad_enabled():
        if MAX_ELEMS and elems > MAX_ELEMS:
            raise MemoryBudget(elems)
        chunks = [slice(0, B)]
    else:  # inference: stream over blocks, memory stays bounded
        step = max(1, 20_000_000 // (K * P))
        chunks = [slice(s0, min(B, s0 + step)) for s0 in range(0, B, step)]
    # pass 1: per-block log-transmittance totals
    if len(chunks) == 1:
        alpha = alpha_of(chunks[0]); la = torch.log1p(-alpha); btot = la.sum(-1)
    else:
        btot = torch.cat([torch.log1p(-alpha_of(sl)).sum(-1) for sl in chunks])
    pad = torch.zeros(ntiles * nbmax, P, device=dev).index_copy(0, flat, btot).view(ntiles, nbmax, P)
    cpad = torch.cumsum(pad, 1)
    boff_all = (cpad - pad).reshape(-1, P)[flat]  # exclusive offset for each block
    col = torch.zeros(ntiles, P, 3, device=dev); dep = torch.zeros(ntiles, P, device=dev)
    # pass 2: weights and colours
    for sl in chunks:
        if len(chunks) > 1:
            alpha = alpha_of(sl); la = torch.log1p(-alpha)
        within = torch.cumsum(la, -1) - la
        w = alpha * torch.exp(boff_all[sl][:, :, None] + within)  # b,P,K
        col = col.index_add(0, tile_b[sl], torch.bmm(w, rgb[g[sl]]))
        dep = dep.index_add(0, tile_b[sl], torch.bmm(w, z[g[sl]][:, :, None])[..., 0])
    Tr = torch.exp(cpad[:, -1])  # ntiles,P
    img = col + Tr[..., None] * bg
    img = img.reshape(TY, TX, TILE, TILE, 3).permute(0, 2, 1, 3, 4).reshape(TY * TILE, TX * TILE, 3)[:H, :W]
    acc = (1 - Tr).reshape(TY, TX, TILE, TILE).permute(0, 2, 1, 3).reshape(TY * TILE, TX * TILE)[:H, :W]
    dd = dep.reshape(TY, TX, TILE, TILE).permute(0, 2, 1, 3).reshape(TY * TILE, TX * TILE)[:H, :W]
    return img, dd / acc.clamp_min(1e-4)


def render(G, w2c, K, H, W, sh_deg=3, bg=None):
    w2c = torch.as_tensor(w2c, dtype=torch.float32, device=dev); K = torch.as_tensor(K, dtype=torch.float32, device=dev)
    mean2d, conic, radius, z, rgb, vis = project(G, w2c, K, H, W, sh_deg)
    bg = torch.zeros(3, device=dev) if bg is None else bg
    img, depth = rasterize(mean2d, conic, radius, z, rgb, G.p["opac"], vis, H, W, bg)
    return img, depth, mean2d, vis, radius


def ssim(a, b):  # a,b: H,W,3 in [0,1]
    a = a.permute(2, 0, 1)[None]; b = b.permute(2, 0, 1)[None]
    k = 11; g = torch.exp(-((torch.arange(k, device=dev) - k // 2) ** 2) / (2 * 1.5 ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None])[None, None].repeat(3, 1, 1, 1)
    f = lambda x: F.conv2d(x, w, padding=k // 2, groups=3)
    ma, mb = f(a), f(b)
    sa, sb, sab = f(a * a) - ma ** 2, f(b * b) - mb ** 2, f(a * b) - ma * mb
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * ma * mb + C1) * (2 * sab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (sa + sb + C2))).mean()


def save_ply(G, path):
    """Standard 3DGS .ply (viewable in SuperSplat, antimatter15/splat, etc.)."""
    from plyfile import PlyData, PlyElement
    p = {k: v.detach().cpu().numpy() for k, v in G.p.items()}
    n = len(p["means"])
    fields = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)] + [f"f_rest_{i}" for i in range(45)] + \
             ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    arr = np.concatenate([p["means"], np.zeros((n, 3)), p["sh0"].reshape(n, 3),
                          p["shN"].transpose(0, 2, 1).reshape(n, 45), p["opac"][:, None], p["scales"], p["quats"]], 1)
    el = np.empty(n, dtype=[(f, "f4") for f in fields]); el[:] = list(map(tuple, arr.astype(np.float32)))
    PlyData([PlyElement.describe(el, "vertex")]).write(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=7000)
    ap.add_argument("--max_side", type=int, default=480)
    ap.add_argument("--max_gauss", type=int, default=200000)
    ap.add_argument("--no_app", action="store_true")
    args = ap.parse_args()
    out = OUT + ("_noapp" if args.no_app else ""); os.makedirs(os.path.join(out, "test"), exist_ok=True)
    sc = Scene(max_side=args.max_side)
    G = Gaussians(sc.points, sc.point_rgb)
    n_img = len(sc)
    app_A = torch.eye(3, device=dev)[None].repeat(n_img, 1, 1).requires_grad_(True)
    app_b = torch.zeros(n_img, 3, device=dev, requires_grad=True)
    # learnable per-photo background ("sky") colour; novel views use the mean
    bg_logit = torch.zeros(n_img, 3, device=dev, requires_grad=True)
    extent = 5.0
    lrs = {"means": 1.6e-4 * extent, "scales": 5e-3, "quats": 1e-3, "opac": 0.05, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}

    def make_opt():
        return torch.optim.Adam([{"params": [G.p[k]], "lr": lrs[k], "name": k} for k in G.p] +
                                [{"params": [app_A, app_b], "lr": 1e-3, "name": "app"}, {"params": [bg_logit], "lr": 1e-2, "name": "bg"}], eps=1e-15)
    opt = make_opt()
    grad_acc = torch.zeros(len(G), device=dev); denom = torch.zeros(len(G), device=dev)
    imgs = [torch.tensor(im, device=dev).float() / 255 for im in sc.images]
    log = open(os.path.join(out, "log.txt"), "w"); t0 = time.time()
    rng = np.random.default_rng(0)
    n_crops = 0
    for it in range(1, args.iters + 1):
        frac = it / args.iters
        for g in opt.param_groups:
            if g["name"] == "means": g["lr"] = lrs["means"] * (0.01 ** frac)
        i = int(rng.choice(sc.train_ids)); H, W = sc.hw[i]
        sh_deg = min(3, it // 1000)
        # render the full view; if it is too heavy for the memory budget, train on a random crop
        ch, cw, x0, y0 = H, W, 0, 0
        for _try in range(6):
            Kc = sc.K[i].copy(); Kc[0, 2] -= x0; Kc[1, 2] -= y0
            try:
                img, _, mean2d, vis, radius = render(G, sc.w2c[i], Kc, ch, cw, sh_deg, torch.sigmoid(bg_logit[i]))
                break
            except MemoryBudget as e:
                f = min(0.85, math.sqrt(MAX_ELEMS / e.args[0]) * 0.9)
                ch, cw = max(64, int(ch * f)), max(64, int(cw * f))
                y0, x0 = int(rng.integers(0, H - ch + 1)), int(rng.integers(0, W - cw + 1))
                n_crops += 1
        mean2d.retain_grad()
        if not args.no_app:
            img = img @ app_A[i].T + app_b[i]
        gt = imgs[i][y0:y0 + ch, x0:x0 + cw]
        l1 = (img - gt).abs().mean()
        loss = 0.8 * l1 + 0.2 * (1 - ssim(img, gt))
        if not args.no_app:
            loss = loss + 1e-2 * ((app_A[i] - torch.eye(3, device=dev)) ** 2).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

        with torch.no_grad():
            # --- adaptive density control ---
            if it < args.iters * 0.6:
                g2 = mean2d.grad[:, :2].norm(dim=-1) * (max(H, W) / 2)  # ~NDC-scale gradient
                grad_acc[vis] += g2[vis]; denom[vis] += 1
                if it > 300 and it % 100 == 0:
                    avg = grad_acc / denom.clamp_min(1)
                    if it % 1000 == 0 or it == 400:
                        q = avg[denom > 0]; print(f"  densify stats: grad p50 {q.median().item():.2e} p90 {q.quantile(0.9).item():.2e} n>thr {(avg > 2e-4).sum().item()}", flush=True)
                    S = torch.exp(G.p["scales"]).max(-1).values
                    big = avg > 2e-4
                    clone = big & (S <= 0.01 * extent)
                    split = big & (S > 0.01 * extent)
                    room = args.max_gauss - len(G)
                    if room <= 0: clone[:] = False; split[:] = False
                    new = {}
                    for k, v in G.p.items():
                        new[k] = [v.detach()]
                    # clone: duplicate
                    for k in G.p: new[k].append(G.p[k].detach()[clone])
                    # split: two samples from the gaussian, shrink by 1.6
                    if split.any():
                        Rq = quat_to_rot(G.p["quats"][split]); Ss = torch.exp(G.p["scales"][split])
                        for _ in range(2):
                            smp = (Rq @ (torch.randn_like(Ss) * Ss)[..., None])[..., 0] + G.p["means"][split]
                            for k in G.p:
                                v = G.p[k].detach()[split]
                                if k == "means": v = smp
                                if k == "scales": v = torch.log(Ss / 1.6)
                                new[k].append(v)
                    prune = torch.sigmoid(G.p["opac"]) < 0.005
                    prune |= torch.exp(G.p["scales"]).max(-1).values > 0.5 * extent
                    keep = torch.cat([~(prune | split), torch.ones(int(clone.sum()) + 2 * int(split.sum()), dtype=torch.bool, device=dev)])
                    G.p = {k: torch.cat(v)[keep].contiguous().requires_grad_(True) for k, v in new.items()}
                    opt = make_opt()
                    grad_acc = torch.zeros(len(G), device=dev); denom = torch.zeros(len(G), device=dev)
                if it % 3000 == 0:
                    G.p["opac"].data.clamp_(max=float(torch.logit(torch.tensor(0.01))))
        if it % 100 == 0:
            if dev.type == "mps": torch.mps.empty_cache()
            msg = f"it {it} loss {loss.item():.4f} psnr {psnr(img.detach().cpu().numpy(), gt.cpu().numpy()):.2f} n={len(G)} crops={n_crops} {time.time()-t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()

    save_ply(G, os.path.join(out, "splat.ply"))
    torch.save({k: v.detach().cpu() for k, v in G.p.items()}, os.path.join(out, "gaussians.pt"))
    # ---- evaluate on held-out views (identity appearance = "average" look) ----
    rows = []
    bg = torch.sigmoid(bg_logit[torch.tensor(sc.train_ids, device=dev)]).mean(0).detach()
    with torch.no_grad():
        for i in sc.test_ids:
            H, W = sc.hw[i]
            img, dep, *_ = render(G, sc.w2c[i], sc.K[i], H, W, 3, bg)
            pred = img.clamp(0, 1).cpu().numpy(); gt = sc.images[i] / 255.0
            rows.append((psnr(pred, gt), psnr(color_correct(pred, gt), gt)))
            dep = dep.cpu().numpy(); np.save(os.path.join(out, "test", f"{i:03d}_depth.npy"), dep)
            dv = 1 / np.clip(dep, 1e-3, None); dv = (dv - dv.min()) / (np.percentile(dv, 99) - dv.min() + 1e-8)
            imageio.imwrite(os.path.join(out, "test", f"{i:03d}.jpg"), np.concatenate(
                [sc.images[i], (pred * 255).astype(np.uint8), (np.clip(dv, 0, 1)[..., None] * 255).repeat(3, -1).astype(np.uint8)], 1))
        r = np.array(rows)
        msg = f"TEST psnr {r[:,0].mean():.2f}  colour-corrected psnr {r[:,1].mean():.2f}  (n={len(r)})  gaussians={len(G)}"
        print(msg); log.write(msg + "\n"); log.close()
        poses, _ = look_at_orbit(sc, n=90)
        K, H, W = video_camera(sc)
        frames = []
        for p in poses:
            img, *_ = render(G, np.linalg.inv(p), K, H, W, 3, bg)
            frames.append((img.clamp(0, 1).cpu().numpy() * 255).astype(np.uint8))
        imageio.mimwrite(os.path.join(out, "orbit.mp4"), frames, fps=24, quality=8)


if __name__ == "__main__":
    main()
