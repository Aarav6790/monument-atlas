"""Side-by-side figure: real held-out photo vs the model's render of that pose.

These views are excluded from training, so this shows genuine novel-view
quality rather than how well the model memorised its inputs. The per-image
colour transform is fitted on the left half only (same protocol as the
reported metrics), so the comparison is not flattered by colour matching.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import torch

from gsplat import rasterization

from train_gs import Dataset, ssim, gaussian_window


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--sh-degree", type=int, default=3)
    ap.add_argument("--tile-h", type=int, default=260)
    a = ap.parse_args()

    device = "cuda"
    ds = Dataset(a.data, test_every=8, device=device)
    ck = torch.load(os.path.join(a.model, "params.pt"), map_location=device)
    p = {k: v.to(device) for k, v in ck.items()}
    colors = torch.cat([p["sh0"], p["shN"]], dim=1)
    win = gaussian_window(11, 1.5, device)

    # spread the chosen test views around the monument
    frames = ds.meta["frames"]
    test = list(ds.test_idx)
    test.sort(key=lambda i: frames[i]["az"])
    pick = [test[int(round(x))] for x in
            np.linspace(0, len(test) - 1, min(a.n, len(test)))]

    rows, recs = [], []
    for i in pick:
        gt, _, K, vm = ds.get(int(i))
        H, W = gt.shape[-2], gt.shape[-1]
        with torch.no_grad():
            r, _, _ = rasterization(
                means=p["means"], quats=p["quats"],
                scales=torch.exp(p["scales"]),
                opacities=torch.sigmoid(p["opacities"]),
                colors=colors, viewmats=vm, Ks=K, width=W, height=H,
                sh_degree=a.sh_degree, packed=True, near_plane=0.01,
                render_mode="RGB")
            base = r.permute(0, 3, 1, 2).clamp(0, 1)

        half = W // 2
        M = torch.eye(3, device=device).requires_grad_(True)
        b = torch.zeros(3, device=device).requires_grad_(True)
        opt = torch.optim.Adam([M, b], lr=5e-3)
        for _ in range(200):
            fit = (torch.einsum("ij,bjhw->bihw", M, base[..., :half])
                   + b[None, :, None, None])
            loss = (fit.clamp(0, 1) - gt[..., :half]).abs().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            img = (torch.einsum("ij,bjhw->bihw", M, base)
                   + b[None, :, None, None]).clamp(0, 1)
            mse = ((img[..., half:] - gt[..., half:]) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            sv = ssim(img[..., half:], gt[..., half:], win).item()

        def to_np(t):
            return (t[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[:, :, ::-1]

        g, m = to_np(gt), to_np(img)
        h = a.tile_h
        w = int(g.shape[1] * h / g.shape[0])
        g = cv2.resize(g, (w, h))
        m = cv2.resize(m, (w, h))
        pair = np.hstack([g, np.full((h, 4, 3), 255, np.uint8), m])
        pair = cv2.copyMakeBorder(pair, 24, 6, 4, 4, cv2.BORDER_CONSTANT,
                                  value=(255, 255, 255))
        cv2.putText(pair, "az %3.0f  real | render   PSNR %.1f  SSIM %.2f"
                    % (frames[int(i)]["az"], psnr, sv), (6, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
        rows.append(pair)
        recs.append({"frame": frames[int(i)]["file"],
                     "az": frames[int(i)]["az"], "psnr": psnr, "ssim": sv})

    if not rows:
        print("no test views to compare")
        return
    wmax = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 0, 0, wmax - r.shape[1],
                               cv2.BORDER_CONSTANT, value=(255, 255, 255))
            for r in rows]
    os.makedirs(a.out, exist_ok=True)
    cv2.imwrite(os.path.join(a.out, "heldout_comparison.png"), np.vstack(rows))
    json.dump(recs, open(os.path.join(a.out, "heldout_comparison.json"), "w"),
              indent=1)
    print("wrote heldout_comparison.png (%d held-out views)" % len(rows))


if __name__ == "__main__":
    main()
