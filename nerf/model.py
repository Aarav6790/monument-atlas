"""The NeRF model: a compact K-Planes / NeRF-W style radiance field in pure PyTorch (CUDA, Apple MPS or CPU).

Key ingredients
  * multi-resolution tri-plane (resolutions 128-1024, K-Planes style) plus a coarse 96^3 voxel grid for
    density/feature lookup; a hash grid (HashGrid, Instant-NGP style) is kept for reference but was about
    10x slower on Apple GPUs and is not used
  * mip-NeRF 360 scene contraction so the unbounded background fits in a box
  * per-image appearance embeddings (NeRF-W / nerfacto) to absorb the
    lighting / exposure / white-balance differences of internet photos
  * hierarchical sampling: no-grad coarse pass -> importance samples

Training and evaluation live in nerf/train_nerf.py; this file only defines the model and the renderer.
"""
import argparse, os, time, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


# ----------------------------------------------------------------- encoders
class HashGrid(nn.Module):
    def __init__(self, L=16, F_=2, log2T=19, base=16, top=2048):
        super().__init__()
        self.L, self.F, self.T = L, F_, 2 ** log2T
        b = math.exp((math.log(top) - math.log(base)) / (L - 1))
        res = torch.tensor([int(base * b ** l) for l in range(L)])
        self.register_buffer("res", res)
        self.register_buffer("dense", ((res + 1) ** 3 <= self.T))
        self.register_buffer("offs", torch.arange(L) * self.T)
        self.emb = nn.Parameter(torch.empty(L * self.T, F_).uniform_(-1e-4, 1e-4))
        self.out_dim = L * F_

    def forward(self, x):  # x in [0,1]^3, (N,3)
        N = x.shape[0]
        xs = x[:, None, :] * self.res[None, :, None].float()  # N,L,3
        x0 = torch.floor(xs).long(); fr = xs - x0
        r1 = (self.res + 1)[None, :]
        out = 0
        for c in range(8):
            o = torch.tensor([(c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1], device=x.device)
            cc = x0 + o  # N,L,3
            w = torch.where(o.bool(), fr, 1 - fr).prod(-1, keepdim=True)  # N,L,1
            idx_d = cc[..., 0] + cc[..., 1] * r1 + cc[..., 2] * r1 * r1
            idx_h = (cc[..., 0] ^ (cc[..., 1] * 2654435761) ^ (cc[..., 2] * 805459861)) % self.T
            idx = torch.where(self.dense[None], idx_d, idx_h) + self.offs[None]
            out = out + w * self.emb[idx]
        return out.reshape(N, -1)


class TriPlaneGrid(nn.Module):
    """K-Planes style multi-resolution tri-plane + a coarse dense voxel grid.
    ~10x faster than the hash grid on Apple MPS because grid_sample is a
    native, fused kernel there (the hash grid needs 8 gathers x 16 levels)."""
    def __init__(self, plane_res=(128, 256, 512, 1024), C=8, vol_res=96):
        super().__init__()
        self.planes = nn.ParameterList([nn.Parameter(torch.empty(3, C, r, r).uniform_(0.1, 0.5)) for r in plane_res])
        self.vol = nn.Parameter(torch.empty(1, C, vol_res, vol_res, vol_res).uniform_(-1e-2, 1e-2))
        self.out_dim = C * (len(plane_res) + 1)

    def forward(self, x):  # x in [0,1]^3
        g = x * 2 - 1
        pts = torch.stack([g[:, [0, 1]], g[:, [0, 2]], g[:, [1, 2]]], 0)[:, None]  # 3,1,N,2
        feats = [F.grid_sample(p, pts, align_corners=True)[:, :, 0].prod(0) for p in self.planes]
        feats.append(F.grid_sample(self.vol, g[None, None, None], align_corners=True)[0, :, 0, 0])
        return torch.cat(feats, 0).T


def sh_enc(d):  # degree-4 real spherical harmonics, d unit (N,3)
    x, y, z = d.unbind(-1)
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    return torch.stack([
        0.28209479 * torch.ones_like(x), -0.48860251 * y, 0.48860251 * z, -0.48860251 * x,
        1.09254843 * xy, -1.09254843 * yz, 0.94617470 * zz - 0.31539157, -1.09254843 * xz,
        0.54627421 * (xx - yy), 0.59004359 * y * (-3 * xx + yy), 2.89061144 * xy * z,
        0.45704580 * y * (1 - 5 * zz), 0.37317633 * z * (5 * zz - 3), 0.45704580 * x * (1 - 5 * zz),
        1.44530572 * z * (xx - yy), 0.59004359 * x * (-xx + 3 * yy)], -1)


def contract(x):
    r = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.where(r <= 1, x, (2 - 1 / r) * x / r)


class NeRF(nn.Module):
    def __init__(self, n_images, app_dim=16):
        super().__init__()
        self.grid = TriPlaneGrid()
        self.sigma_net = nn.Sequential(nn.Linear(self.grid.out_dim, 64), nn.ReLU(), nn.Linear(64, 16))
        self.app = nn.Embedding(n_images, app_dim); nn.init.normal_(self.app.weight, 0, 0.01)
        self.rgb_net = nn.Sequential(nn.Linear(15 + 16 + app_dim, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))

    def density(self, x):
        h = self.sigma_net(self.grid((contract(x) + 2) / 4))
        return torch.exp(h[..., 0].clamp(max=15) - 1), h[..., 1:]

    def forward(self, x, d, app):
        sigma, g = self.density(x)
        rgb = torch.sigmoid(self.rgb_net(torch.cat([g, sh_enc(d), app], -1)))
        return sigma, rgb


# ----------------------------------------------------------------- rendering
def make_bins(o, n, near=0.05, far=200.0, rand=True):
    """Piecewise spacing: 75% linear up to just past the object, 25% in disparity."""
    t_lin = o.norm(dim=-1, keepdim=True) + 1.5
    n1 = int(n * 0.75); n2 = n - n1
    u = torch.linspace(0, 1, n1 + 1, device=o.device)[None]
    t1 = near + (t_lin - near) * u
    v = torch.linspace(0, 1, n2 + 1, device=o.device)[None, 1:]
    t2 = 1 / (1 / t_lin + (1 / far - 1 / t_lin) * v)
    edges = torch.cat([t1, t2], -1)
    if rand:
        mid = 0.5 * (edges[:, 1:] + edges[:, :-1])
        lo = torch.cat([edges[:, :1], mid], -1); hi = torch.cat([mid, edges[:, -1:]], -1)
        edges = lo + (hi - lo) * torch.rand_like(edges)
        edges = edges.sort(-1).values
    return edges


def sample_pdf(edges, w, n):
    w = w + 1e-5
    pdf = w / w.sum(-1, keepdim=True)
    cdf = torch.cat([torch.zeros_like(pdf[:, :1]), pdf.cumsum(-1)], -1)
    u = torch.rand(w.shape[0], n, device=w.device)
    idx = torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True).clamp(1, cdf.shape[-1] - 1)
    c0, c1 = cdf.gather(1, idx - 1), cdf.gather(1, idx)
    e0, e1 = edges.gather(1, idx - 1), edges.gather(1, idx)
    return e0 + (u - c0) / (c1 - c0).clamp_min(1e-6) * (e1 - e0)


def composite(sigma, t, rgb=None):
    delta = torch.cat([t[:, 1:] - t[:, :-1], torch.full_like(t[:, :1], 1e3)], -1)
    alpha = 1 - torch.exp(-sigma * delta)
    T = torch.cumprod(torch.cat([torch.ones_like(alpha[:, :1]), 1 - alpha[:, :-1] + 1e-10], -1), -1)
    w = alpha * T
    return w


def render_rays(model, o, d, app, n_coarse=128, n_fine=48, n_strat=48, train=True):
    with torch.no_grad():
        e = make_bins(o, n_coarse, rand=train)
        tm = 0.5 * (e[:, 1:] + e[:, :-1])
        s, _ = model.density((o[:, None] + d[:, None] * tm[..., None]).reshape(-1, 3))
        w = composite(s.reshape(tm.shape), tm)
        t_imp = sample_pdf(e, w[:, :], n_fine)
        t_st = make_bins(o, n_strat, rand=train)[:, :-1]
        t = torch.cat([t_imp, t_st], -1).sort(-1).values
    R, S = t.shape
    x = (o[:, None] + d[:, None] * t[..., None]).reshape(-1, 3)
    dd = d[:, None].expand(R, S, 3).reshape(-1, 3)
    aa = app[:, None].expand(R, S, app.shape[-1]).reshape(R * S, -1)
    sigma, rgb = model(x, dd, aa)
    w = composite(sigma.reshape(R, S), t)
    col = (w[..., None] * rgb.reshape(R, S, 3)).sum(1)
    acc = w.sum(1)
    depth = (w * t).sum(1) / acc.clamp_min(1e-6)
    # distortion-style regulariser on the (contracted) sample positions: penalise spread
    sc = contract(o[:, None] + d[:, None] * t[..., None]).norm(dim=-1)
    mu = (w * sc).sum(1, keepdim=True)
    dist = (w * (sc - mu).abs()).sum(1).mean()
    return col, depth, acc, dist


def get_rays(K, c2w, H, W, dev):
    v, u = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
    dirs = torch.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], torch.ones_like(u, dtype=torch.float32)], -1)
    d = dirs.reshape(-1, 3) @ c2w[:3, :3].T
    o = c2w[:3, 3].expand_as(d)
    return o, d


@torch.no_grad()
def render_image(model, K, c2w, H, W, app, chunk=8192):
    K = torch.tensor(K, dtype=torch.float32, device=dev); c2w = torch.tensor(c2w, dtype=torch.float32, device=dev)
    o, d = get_rays(K, c2w, H, W, dev)
    dn = d / d.norm(dim=-1, keepdim=True)
    cols, deps = [], []
    for i in range(0, o.shape[0], chunk):
        c, z, _, _ = render_rays(model, o[i:i + chunk], dn[i:i + chunk], app.expand(min(chunk, o.shape[0] - i), -1), train=False)
        cols.append(c); deps.append(z / d[i:i + chunk].norm(dim=-1))  # z-depth
    return torch.cat(cols).reshape(H, W, 3).cpu().numpy(), torch.cat(deps).reshape(H, W).cpu().numpy()


