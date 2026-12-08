"""Remove or mask out tourists, and flag unusable images, for one dataset.

Tourists in internet photos become smeared floaters in a splat reconstruction.
Two mechanisms here:

* images where people dominate the frame are dropped outright,
* in the rest, person pixels get a zero loss mask, so the Gaussians are never
  asked to explain them.

Also flags images that are not useful photographs of the monument exterior:
very blurry scans, near-greyscale historical plates and engravings, and frames
whose pixels are nearly all sky or wall.

Uses torchvision's COCO Mask R-CNN, so no extra dependency beyond torch.
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

PERSON = 1  # COCO category id in torchvision detection models


def load_model(device):
    from torchvision.models.detection import (
        maskrcnn_resnet50_fpn_v2, MaskRCNN_ResNet50_FPN_V2_Weights)
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    m = maskrcnn_resnet50_fpn_v2(weights=w)
    m.eval().to(device)
    return m


def quality_flags(bgr):
    """Cheap, explainable checks for images that will not help the model."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    sat = float(hsv[:, :, 1].mean())
    # fraction of pixels in the single most common intensity decile
    hist = np.histogram(gray, bins=10, range=(0, 256))[0].astype(np.float64)
    flat = float(hist.max() / max(hist.sum(), 1))
    return {"blur_var": blur, "mean_saturation": sat, "flatness": flat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--drop-person-frac", type=float, default=0.18,
                    help="drop the image if people cover more than this")
    ap.add_argument("--score-thresh", type=float, default=0.60)
    ap.add_argument("--dilate", type=int, default=9)
    ap.add_argument("--blur-min", type=float, default=12.0)
    ap.add_argument("--max-dim", type=int, default=1000,
                    help="detector input is downscaled to this for speed")
    ap.add_argument("--batch", type=int, default=2,
                    help="kept small: Mask R-CNN peaked near 7.5 GB of this "
                         "8 GB card at batch 4")
    ap.add_argument("--apply", action="store_true",
                    help="rewrite dataset.json without the dropped frames")
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta = json.load(open(os.path.join(a.data, "dataset.json"), encoding="utf-8"))
    frames = meta["frames"]
    mask_dir = os.path.join(a.data, "masks")
    os.makedirs(mask_dir, exist_ok=True)
    model = load_model(device)

    kernel = np.ones((a.dilate, a.dilate), np.uint8) if a.dilate > 0 else None
    report = []
    drop = set()

    with torch.no_grad():
        for s in range(0, len(frames), a.batch):
            chunk = frames[s:s + a.batch]
            imgs, metas = [], []
            for f in chunk:
                p = os.path.join(a.data, "images", f["file"])
                bgr = cv2.imread(p, cv2.IMREAD_COLOR)
                if bgr is None:
                    report.append({"file": f["file"], "error": "unreadable"})
                    drop.add(f["file"])
                    continue
                H, W = bgr.shape[:2]
                sc = min(1.0, a.max_dim / float(max(H, W)))
                small = cv2.resize(bgr, (int(W * sc), int(H * sc)),
                                   interpolation=cv2.INTER_AREA) if sc < 1 else bgr
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
                imgs.append(t.to(device))
                metas.append((f, bgr, small.shape[:2], (H, W)))
            if not imgs:
                continue
            # An unattended multi-hour run must not die on one oversized frame:
            # fall back to one-at-a-time, then to CPU, before giving up.
            try:
                outs = model(imgs)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                outs = []
                for one in imgs:
                    try:
                        outs.append(model([one])[0])
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        model.cpu()
                        outs.append(model([one.cpu()])[0])
                        model.to(device)
                        outs[-1] = {k: v.to(device) for k, v in outs[-1].items()}

            for (f, bgr, (sh, sw), (H, W)), out in zip(metas, outs):
                q = quality_flags(bgr)
                keep_person = ((out["labels"] == PERSON)
                               & (out["scores"] >= a.score_thresh))
                if keep_person.any():
                    m = out["masks"][keep_person, 0].max(dim=0).values
                    pm = (m.cpu().numpy() > 0.5).astype(np.uint8)
                else:
                    pm = np.zeros((sh, sw), np.uint8)
                if kernel is not None and pm.any():
                    pm = cv2.dilate(pm, kernel, iterations=1)
                person_frac = float(pm.mean())

                if pm.shape != (H, W):
                    pm = cv2.resize(pm, (W, H), interpolation=cv2.INTER_NEAREST)
                loss_mask = ((1 - pm) * 255).astype(np.uint8)

                rec = {"file": f["file"], "person_frac": person_frac, **q}
                reasons = []
                if person_frac > a.drop_person_frac:
                    reasons.append("people %.0f%%" % (100 * person_frac))
                if q["blur_var"] < a.blur_min:
                    reasons.append("blurry %.1f" % q["blur_var"])
                if q["mean_saturation"] < 8.0:
                    reasons.append("near-greyscale")
                if q["flatness"] > 0.90:
                    reasons.append("flat/featureless")
                rec["drop_reasons"] = reasons
                if reasons:
                    drop.add(f["file"])
                else:
                    cv2.imwrite(
                        os.path.join(mask_dir, f["file"].replace(".jpg", ".png")),
                        loss_mask)
                report.append(rec)
            print("  masked %d/%d" % (min(s + a.batch, len(frames)), len(frames)),
                  flush=True)

    kept = [r for r in report if not r.get("drop_reasons") and "error" not in r]
    masked_any = [r for r in kept if r["person_frac"] > 0.001]
    summary = {
        "n_input": len(frames),
        "n_dropped": len(drop),
        "n_kept": len(kept),
        "n_with_person_pixels_masked": len(masked_any),
        "mean_person_frac_kept": float(np.mean([r["person_frac"] for r in kept]))
        if kept else 0.0,
        "drop_person_frac": a.drop_person_frac,
        "records": report,
    }
    json.dump(summary, open(os.path.join(a.data, "filter_report.json"), "w"),
              indent=1)

    if a.apply and drop:
        meta["frames"] = [f for f in frames if f["file"] not in drop]
        meta["n_frames"] = len(meta["frames"])
        meta["n_dropped_by_filter"] = len(drop)
        json.dump(meta, open(os.path.join(a.data, "dataset.json"), "w"), indent=1)

    print("filter: kept %d, dropped %d, person-masked %d of kept"
          % (len(kept), len(drop), len(masked_any)))


if __name__ == "__main__":
    main()
