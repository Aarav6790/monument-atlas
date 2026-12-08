"""Diagnose why a trained scene renders poorly from some viewpoints.

Distinguishes the two failure modes that look similar in a comparison sheet:

* the model is too transparent / too sparse -> rendered alpha coverage is low
  from every direction, and the opacity histogram is crushed toward zero;
* the geometry is fine but some viewpoints miss it -> alpha is high for some
  azimuths and near zero for others, which points at pose or centre problems
  rather than at training.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

from gsplat import rasterization

from train_gs import Dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args()

    device = "cuda"
    p = {k: v.to(device) for k, v in
         torch.load(os.path.join(a.model, "params.pt"), map_location=device).items()}
    opa = torch.sigmoid(p["opacities"])
    sc = torch.exp(p["scales"])
    print("gaussians: %d" % len(opa))
    print("opacity quantiles [1,10,50,90,99]: %s"
          % np.round(np.quantile(opa.cpu().numpy(), [.01, .1, .5, .9, .99]), 4))
    print("frac opacity < 0.05: %.3f" % float((opa < 0.05).float().mean()))
    print("scale (max axis) quantiles [50,90,99]: %s"
          % np.round(np.quantile(sc.max(dim=1).values.cpu().numpy(),
                                 [.5, .9, .99]), 4))

    ds = Dataset(a.data, test_every=8, device=device)
    frames = ds.meta["frames"]
    colors = torch.cat([p["sh0"], p["shN"]], dim=1)
    idx = list(ds.test_idx)
    idx.sort(key=lambda i: frames[i]["az"])
    pick = [idx[int(round(x))] for x in
            np.linspace(0, len(idx) - 1, min(a.n, len(idx)))]

    print("\n%6s %8s %8s %8s %8s" % ("az", "alpha", "gt_mean", "r_mean", "n_vis"))
    for i in pick:
        gt, _, K, vm = ds.get(int(i))
        H, W = gt.shape[-2], gt.shape[-1]
        with torch.no_grad():
            r, al, info = rasterization(
                means=p["means"], quats=p["quats"], scales=sc, opacities=opa,
                colors=colors, viewmats=vm, Ks=K, width=W, height=H,
                sh_degree=a.sh_degree, packed=True, near_plane=0.01,
                render_mode="RGB")
        nvis = int(info["radii"].shape[0]) if "radii" in info else -1
        print("%6.0f %8.3f %8.3f %8.3f %8d"
              % (frames[int(i)]["az"], float(al.mean()), float(gt.mean()),
                 float(r.mean()), nvis))

    # where do the cameras sit relative to the gaussians?
    ctr = np.array(ds.meta["center"])
    m = p["means"].detach().cpu().numpy().astype(np.float64)
    dg = np.linalg.norm(m - ctr, axis=1)
    print("\ngaussian dist-from-centre quantiles [50,90,99]: %s"
          % np.round(np.quantile(dg, [.5, .9, .99]), 3))
    print("median camera radius: %.3f" % ds.meta["median_radius"])


if __name__ == "__main__":
    main()
