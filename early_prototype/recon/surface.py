"""Surfaces from radiance fields: TSDF-fuse rendered depth maps into a mesh,
and a CPU ray-caster to render any mesh from a camera (for figures).

  python recon/surface.py gs     # mesh from the trained Gaussian splats
  python recon/surface.py nerf   # mesh from the trained NeRF
  python recon/surface.py figs   # comparison figure of all meshes
"""
import os, sys
import numpy as np
import torch  # must be imported before open3d (OpenMP/library clash -> segfault otherwise)
import open3d as o3d
import imageio.v2 as imageio
from common import Scene, RESULTS

ROOT = RESULTS


def render_mesh(mesh, K, c2w, H, W):
    """Ray-cast a mesh (vertex-coloured if available) -> shaded RGB image."""
    tm = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    rs = o3d.t.geometry.RaycastingScene(); rs.add_triangles(tm)
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.stack([(u + .5 - K[0, 2]) / K[0, 0], (v + .5 - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ c2w[:3, :3].T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    o = np.broadcast_to(c2w[:3, 3], d.shape)
    ans = rs.cast_rays(o3d.core.Tensor(np.concatenate([o, d], -1).astype(np.float32)))
    hit = np.isfinite(ans["t_hit"].numpy())
    n = ans["primitive_normals"].numpy()
    shade = np.abs((n * -d).sum(-1))[..., None] * 0.75 + 0.25
    tri = ans["primitive_ids"].numpy(); uv = ans["primitive_uvs"].numpy()
    if mesh.has_vertex_colors():
        F = np.asarray(mesh.triangles); C = np.asarray(mesh.vertex_colors)
        t = np.where(hit, tri, 0)
        c = C[F[t, 0]] * (1 - uv[..., :1] - uv[..., 1:]) + C[F[t, 1]] * uv[..., :1] + C[F[t, 2]] * uv[..., 1:]
        rgb = c * (0.6 + 0.4 * shade)
    else:
        rgb = np.repeat(shade, 3, -1) * np.array([0.85, 0.82, 0.75])
    rgb[~hit] = 1.0
    geo = np.repeat(shade, 3, -1) * np.array([0.85, 0.82, 0.75]); geo[~hit] = 1.0
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8), (np.clip(geo, 0, 1) * 255).astype(np.uint8)


def tsdf_fuse(sc, depth_fn, out_path, res=320, trunc=0.03, radius=1.4):
    """Volumetric TSDF fusion (Curless & Levoy) on a dense voxel grid, in PyTorch.
    (Open3D 0.20's ScalableTSDFVolume returns empty meshes on this machine.)"""
    import torch
    from skimage.measure import marching_cubes
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cache = os.path.join(os.path.dirname(out_path), "tsdf_depths.npz")
    ids = sc.train_ids[::2]
    if os.path.exists(cache):
        z = np.load(cache); depths = [z[str(i)] for i in ids]
    else:
        depths = [depth_fn(i).astype(np.float32) for i in ids]
        np.savez_compressed(cache, **{str(i): d for i, d in zip(ids, depths)})
    lin = torch.linspace(-radius, radius, res, device=dev)
    X = torch.stack(torch.meshgrid(lin, lin, lin, indexing="ij"), -1).reshape(-1, 3)
    tsdf = torch.ones(X.shape[0], device=dev); wsum = torch.zeros(X.shape[0], device=dev)
    col = torch.zeros(X.shape[0], 3, device=dev)
    for i, dep in zip(ids, depths):
        H, W = dep.shape
        w2c = torch.tensor(sc.w2c[i], dtype=torch.float32, device=dev); K = torch.tensor(sc.K[i], dtype=torch.float32, device=dev)
        D = torch.tensor(dep, device=dev); I = torch.tensor(sc.images[i], dtype=torch.float32, device=dev) / 255
        for s0 in range(0, X.shape[0], 8_000_000):
            Xc = X[s0:s0 + 8_000_000] @ w2c[:3, :3].T + w2c[:3, 3]
            zc = Xc[:, 2]
            u = (K[0, 0] * Xc[:, 0] / zc.clamp_min(1e-6) + K[0, 2]).floor().long()
            v = (K[1, 1] * Xc[:, 1] / zc.clamp_min(1e-6) + K[1, 2]).floor().long()
            ok = (zc > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            uu, vv = u.clamp(0, W - 1), v.clamp(0, H - 1)  # clamped gather (boolean indexing segfaults on MPS)
            d = torch.where(ok, D[vv, uu], torch.zeros_like(zc))
            sdf = d - zc
            ok &= (d > 0) & (sdf > -trunc)
            t = (sdf / trunc).clamp(-1, 1)
            sl = slice(s0, s0 + 8_000_000)
            w_old = wsum[sl]
            tsdf[sl] = torch.where(ok, (tsdf[sl] * w_old + t) / (w_old + 1), tsdf[sl])
            c = I[vv, uu]
            col[sl] = torch.where(ok[:, None], (col[sl] * w_old[:, None] + c) / (w_old[:, None] + 1), col[sl])
            wsum[sl] = w_old + ok.float()
    vol = tsdf.reshape(res, res, res).cpu().numpy(); wv = wsum.reshape(res, res, res).cpu().numpy()
    colv = col.reshape(res, res, res, 3).cpu().numpy()
    verts, faces, _, _ = marching_cubes(vol, level=0.0, mask=wv >= 2)
    step = 2 * radius / (res - 1)
    vidx = np.clip(np.round(verts).astype(int), 0, res - 1)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(verts * step - radius), o3d.utility.Vector3iVector(faces[:, ::-1].copy()))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colv[vidx[:, 0], vidx[:, 1], vidx[:, 2]])
    # keep the largest connected components (drop floaters)
    cl, n, _ = mesh.cluster_connected_triangles(); cl = np.asarray(cl); n = np.asarray(n)
    mesh.remove_triangles_by_mask(n[cl] < 0.02 * n.max()); mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, mesh)
    print(out_path, len(mesh.vertices), "verts", len(mesh.triangles), "tris")
    return mesh


def gs_depths(sc):
    import torch, gs
    p = torch.load(os.path.join(ROOT, "gs", "gaussians.pt"))
    G = gs.Gaussians.__new__(gs.Gaussians); G.p = {k: v.to(gs.dev) for k, v in p.items()}

    def fn(i):
        with torch.no_grad():
            # opacity = 1 - transmittance, from two renders on black / white backgrounds
            img0, dep, *_ = gs.render(G, sc.w2c[i], sc.K[i], *sc.hw[i], 3, torch.zeros(3, device=gs.dev))
            img1, *_ = gs.render(G, sc.w2c[i], sc.K[i], *sc.hw[i], 3, torch.ones(3, device=gs.dev))
            acc = 1 - (img1 - img0).mean(-1)
            # semi-transparent sky splats give meaningless depth: keep only near-opaque pixels
            dep = torch.where(acc > 0.95, dep, torch.zeros_like(dep))
        return dep.cpu().numpy()
    return fn


def nerf_depths(sc):
    import torch, nerf
    model = nerf.NeRF(len(sc)).to(nerf.dev)
    model.load_state_dict(torch.load(os.path.join(ROOT, "nerf", "model.pt"), map_location=nerf.dev))
    mean_app = model.app.weight[torch.tensor(sc.train_ids, device=nerf.dev)].mean(0, keepdim=True)

    def fn(i):
        return nerf.render_image(model, sc.K[i], sc.c2w[i], *sc.hw[i], mean_app)[1]
    return fn


def figs():
    sc = Scene(max_side=480)
    meshes = {"MVS + Poisson": os.path.join(ROOT, "mvs", "poisson_mesh.ply"),
              "NeRF depth + TSDF": os.path.join(ROOT, "nerf", "tsdf_mesh.ply"),
              "3DGS depth + TSDF": os.path.join(ROOT, "gs", "tsdf_mesh.ply")}
    os.makedirs(os.path.join(ROOT, "figs"), exist_ok=True)
    for i in sc.test_ids[:12]:
        H, W = sc.hw[i]
        row_c, row_g = [sc.images[i]], [sc.images[i]]
        for name, pth in meshes.items():
            if not os.path.exists(pth): continue
            m = o3d.io.read_triangle_mesh(pth); m.compute_vertex_normals()
            c, g = render_mesh(m, sc.K[i], sc.c2w[i], H, W)
            row_c.append(c); row_g.append(g)
        imageio.imwrite(os.path.join(ROOT, "figs", f"mesh_{i:03d}.jpg"),
                        np.concatenate([np.concatenate(row_c, 1), np.concatenate(row_g, 1)], 0))


if __name__ == "__main__":
    what = sys.argv[1]
    if what == "figs":
        figs()
    else:
        sc = Scene(max_side=480)
        fn = gs_depths(sc) if what == "gs" else nerf_depths(sc)
        tsdf_fuse(sc, fn, os.path.join(ROOT, what, "tsdf_mesh.ply"))
