"""Classic dense multi-view stereo on a MegaScenes reconstruction (PyTorch / MPS).

Pipeline (the same idea as COLMAP PatchMatch / OpenMVS, simplified):
  1. For every reference view pick neighbour views that share many SfM points.
  2. Plane-sweep: for D depth hypotheses (uniform in inverse depth, range from
     the sparse SfM points), warp each neighbour into the reference view and
     score photo-consistency with windowed NCC (invariant to the exposure /
     white-balance changes that internet photos have).
  3. Robust aggregation: average the best-k neighbours (handles occlusion).
  4. Winner-take-all + sub-pixel parabola refinement -> depth & confidence.
  5. Geometric consistency: keep pixels whose depth re-projects consistently
     into >= 2 neighbour depth maps.
  6. Fuse to a coloured point cloud -> normals -> screened Poisson mesh.

Usage: python recon/mvs.py
"""
import os, time
import numpy as np
import torch, torch.nn.functional as F
import open3d as o3d
import imageio.v2 as imageio
from common import Scene, RESULTS

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
OUT = os.path.join(RESULTS, "mvs")
D, NB, TOPK, WIN = 128, 5, 2, 7


def gray(img):
    return torch.tensor(img, dtype=torch.float32, device=dev).mul(1 / 255).matmul(torch.tensor([0.299, 0.587, 0.114], device=dev))


def box(x):
    return F.avg_pool2d(x, WIN, 1, WIN // 2, count_include_pad=False)


@torch.no_grad()
def plane_sweep(sc, i, nbs):
    H, W = sc.hw[i]
    I = gray(sc.images[i])[None, None]
    mI = box(I); vI = (box(I * I) - mI ** 2).clamp_min(1e-5)
    near, far = sc.depth_range(i)
    inv = torch.linspace(1 / near, 1 / far, D, device=dev)
    depths = 1 / inv
    v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing="ij")
    Ki = torch.tensor(np.linalg.inv(sc.K[i]), dtype=torch.float32, device=dev)
    dr = torch.stack([u + .5, v + .5, torch.ones_like(u)], -1) @ Ki.T  # H,W,3
    Rr, tr = sc.w2c[i][:3, :3], sc.w2c[i][:3, 3]
    # per-neighbour warp setup (computed once)
    nb_data = []
    for j in nbs:
        Rj, tj = sc.w2c[j][:3, :3], sc.w2c[j][:3, 3]
        A = torch.tensor(Rj @ Rr.T, dtype=torch.float32, device=dev)
        b = torch.tensor(tj - Rj @ Rr.T @ tr, dtype=torch.float32, device=dev)
        Kj = torch.tensor(sc.K[j], dtype=torch.float32, device=dev)
        nb_data.append((dr @ A.T, b, Kj, sc.hw[j], gray(sc.images[j])[None, None]))
    k = min(TOPK, len(nbs))
    # memory-lean: loop over depth chunks, aggregate best-k neighbours immediately,
    # store only the aggregated (D,H,W) cost volume
    score = torch.empty(D, H, W, device=dev)
    for s in range(0, D, 16):
        z = depths[s:s + 16, None, None, None]
        nccs = []
        for Ad, b, Kj, (Hj, Wj), J in nb_data:
            p = (z * Ad[None] + b) @ Kj.T
            zz = p[..., 2:3]
            uv = p[..., :2] / zz.clamp_min(1e-6)
            grid = torch.stack([uv[..., 0] / Wj * 2 - 1, uv[..., 1] / Hj * 2 - 1], -1)
            valid = (zz[..., 0] > 0) & (grid.abs() < 1).all(-1)
            Jw = F.grid_sample(J.expand(len(z), -1, -1, -1), grid, align_corners=False, padding_mode="border")
            mJ = box(Jw); vJ = (box(Jw * Jw) - mJ ** 2).clamp_min(1e-5)
            ncc = (box(I * Jw) - mI * mJ) / torch.sqrt(vI * vJ)
            nccs.append(torch.where(valid[:, None], ncc, torch.full_like(ncc, -1.0))[:, 0])
        score[s:s + 16] = torch.stack(nccs, 0).topk(k, dim=0).values.mean(0)
        del nccs
    best = score.argmax(0)
    conf = score.max(0).values
    # sub-pixel refinement in inverse-depth index space
    b0 = best.clamp(1, D - 2)
    s_m = score.gather(0, (b0 - 1)[None])[0]; s_0 = score.gather(0, b0[None])[0]; s_p = score.gather(0, (b0 + 1)[None])[0]
    off = 0.5 * (s_m - s_p) / (s_m - 2 * s_0 + s_p).clamp(max=-1e-6)
    idx = b0.float() + off.clamp(-0.5, 0.5)
    invd = 1 / near + (1 / far - 1 / near) * idx / (D - 1)
    depth = 1 / invd
    depth[(conf < 0.5) | (best == 0) | (best == D - 1)] = 0
    return depth.cpu().numpy(), conf.cpu().numpy()


def consistency_and_fuse(sc, depths, nbrs):
    pts, cols, cams = [], [], []
    for i in range(len(sc)):
        di = depths[i]
        if di is None: continue
        H, W = di.shape
        v, u = np.mgrid[0:H, 0:W].astype(np.float32)
        m = di > 0
        ray = np.stack([u + .5, v + .5, np.ones_like(u)], -1) @ np.linalg.inv(sc.K[i]).T
        Xc = ray * di[..., None]
        Xw = (Xc - sc.w2c[i][:3, 3]) @ sc.w2c[i][:3, :3]  # world
        count = np.zeros((H, W), np.int32)
        for j in nbrs[i]:
            dj = depths[j]
            if dj is None: continue
            Pj = Xw @ sc.w2c[j][:3, :3].T + sc.w2c[j][:3, 3]
            z = Pj[..., 2]; pj = Pj @ sc.K[j].T
            uj = pj[..., 0] / np.maximum(z, 1e-6); vj = pj[..., 1] / np.maximum(z, 1e-6)
            Hj, Wj = dj.shape
            ok = m & (z > 0) & (uj >= 0) & (uj < Wj - 1) & (vj >= 0) & (vj < Hj - 1)
            ui, vi = uj.astype(int).clip(0, Wj - 1), vj.astype(int).clip(0, Hj - 1)
            dd = dj[vi, ui]
            ok &= dd > 0
            # reproject neighbour point back into ref
            ray_j = np.stack([ui + .5, vi + .5, np.ones_like(uj)], -1) @ np.linalg.inv(sc.K[j]).T
            Xj = (ray_j * dd[..., None] - sc.w2c[j][:3, 3]) @ sc.w2c[j][:3, :3]
            Pr = Xj @ sc.w2c[i][:3, :3].T + sc.w2c[i][:3, 3]
            pr = Pr @ sc.K[i].T
            ur, vr = pr[..., 0] / np.maximum(Pr[..., 2], 1e-6), pr[..., 1] / np.maximum(Pr[..., 2], 1e-6)
            err = np.hypot(ur - (u + .5), vr - (v + .5))
            rel = np.abs(Pr[..., 2] - di) / np.maximum(di, 1e-6)
            count += (ok & (err < 1.5) & (rel < 0.01)).astype(np.int32)
        keep = m & (count >= 2)
        depths[i] = np.where(keep, di, 0)
        pts.append(Xw[keep]); cols.append(sc.images[i][keep] / 255.0)
        cams.append(np.repeat(sc.c2w[i][None, :3, 3], keep.sum(), 0))
    return np.concatenate(pts), np.concatenate(cols), np.concatenate(cams)


def main():
    os.makedirs(OUT, exist_ok=True); os.makedirs(os.path.join(OUT, "depth"), exist_ok=True)
    sc = Scene(max_side=640)
    nbrs = [sc.neighbours(i, NB) for i in range(len(sc))]
    depths = [None] * len(sc)
    t0 = time.time()
    for i in range(len(sc)):
        if len(nbrs[i]) < 2: continue
        depths[i], conf = plane_sweep(sc, i, nbrs[i])
        if dev.type == 'mps': torch.mps.empty_cache()
        if i % 25 == 0:
            print(f"view {i}/{len(sc)} valid {(depths[i]>0).mean():.2f} {time.time()-t0:.0f}s", flush=True)
    raw = [None if d is None else d.copy() for d in depths]
    P, C, Cam = consistency_and_fuse(sc, depths, nbrs)
    roi = np.linalg.norm(P, axis=1) < 1.5  # region of interest around the main structure
    P, C, Cam = P[roi], C[roi], Cam[roi]
    print("fused points", len(P))
    # save a few depth visualisations (raw vs filtered)
    for i in [5, 40, 120, 200, 300]:
        if raw[i] is None: continue
        def vis(d):
            inv = np.where(d > 0, 1 / np.maximum(d, 1e-6), 0); nz = inv[inv > 0]
            lo, hi = (np.percentile(nz, 2), np.percentile(nz, 98)) if nz.size else (0, 1)
            x = np.clip((inv - lo) / (hi - lo + 1e-8), 0, 1)
            import matplotlib.cm as cm
            out = (cm.turbo(x)[..., :3] * 255).astype(np.uint8); out[d <= 0] = 0; return out
        imageio.imwrite(os.path.join(OUT, "depth", f"{i:03d}.jpg"), np.concatenate([sc.images[i], vis(raw[i]), vis(depths[i])], 1))

    # back to original (un-normalised) units is unnecessary for viewing; keep normalised
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pcd.colors = o3d.utility.Vector3dVector(C)
    pcd = pcd.voxel_down_sample(0.004)
    pcd, _ = pcd.remove_statistical_outlier(20, 2.0)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.03, max_nn=30))
    # orient normals towards the mean camera that saw the region
    tree_cams = Cam[np.random.default_rng(0).choice(len(Cam), min(len(Cam), 200000), replace=False)]
    pcd.orient_normals_towards_camera_location(np.median(sc.c2w[:, :3, 3], 0))
    o3d.io.write_point_cloud(os.path.join(OUT, "dense_points.ply"), pcd)
    print("downsampled points", len(pcd.points))

    mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10, n_threads=1)  # multithreaded Poisson can crash ("failed to close loop")
    dens = np.asarray(dens)
    mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.08))
    bb = o3d.geometry.AxisAlignedBoundingBox(np.asarray(pcd.points).min(0), np.asarray(pcd.points).max(0))
    mesh = mesh.crop(bb)
    mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
    o3d.io.write_triangle_mesh(os.path.join(OUT, "poisson_mesh.ply"), mesh)
    print("mesh", len(mesh.vertices), "verts", len(mesh.triangles), "tris", f"{time.time()-t0:.0f}s total")
    np.save(os.path.join(OUT, "depths_filtered.npy"), np.array(depths, dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
