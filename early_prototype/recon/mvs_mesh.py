"""Re-run only the meshing stage of mvs.py from the saved dense point cloud."""
import os, sys, time
import numpy as np, open3d as o3d
from common import RESULTS
out = os.path.join(RESULTS, "mvs"); t0 = time.time()
pcd = o3d.io.read_point_cloud(os.path.join(out, "dense_points.ply"))
mesh, dens = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=10, n_threads=1)
dens = np.asarray(dens)
mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.08))
P = np.asarray(pcd.points)
mesh = mesh.crop(o3d.geometry.AxisAlignedBoundingBox(P.min(0), P.max(0)))
mesh.remove_degenerate_triangles(); mesh.remove_unreferenced_vertices()
o3d.io.write_triangle_mesh(os.path.join(out, "poisson_mesh.ply"), mesh)
print("mesh", len(mesh.vertices), "verts", len(mesh.triangles), "tris", f"{time.time()-t0:.0f}s")
