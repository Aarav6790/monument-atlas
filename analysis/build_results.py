"""Build the results table and every statistic quoted in the report from the files in results/.

    python analysis/build_results.py
writes results/summary/results_all.csv and results/summary/stats.json (and prints a summary).

Sources (all in this repository):
  results/coverage/shortlist.json          coverage analysis of every candidate site (all 20 used here), by the 3DGS machine
  results/summary/gs_scores_native.json    3DGS PSNR/SSIM of the final model of each site, at training resolution (1400 px)
  results/summary/gs_scores_640px.json     the same 3DGS models re-scored at 640 px (first-run models for the 3 refit sites)
  results/summary/nerf_machine_A.json      NeRF PSNR for the 10 sites whose NeRF ran on the 3DGS machine (640 px)
  results/sites/<site>/                    dataset.json, filter_report.json, gs_metrics*.json, nerf_metrics.json
                                           for the 10 sites where both methods ran on identical data
"""
import csv
import json
import os
import sys
from collections import Counter

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

S = paths.RESULTS / "summary"
load = lambda p: json.load(open(p, encoding="utf-8"))

mons = paths.monuments()
short = {(x["scene_id"], x["model"]): x for x in load(paths.RESULTS / "coverage" / "shortlist.json")}
native = {r["monument"]: r for r in load(S / "gs_scores_native.json")}
g640 = load(S / "gs_scores_640px.json")
nerfA = {r["monument"]: r for r in load(S / "nerf_machine_A.json")}

rows = []
for m in mons:
    k = m["key"]; sh = short[(m["megascenes_scene_id"], m["megascenes_model"])]
    site = paths.RESULTS / "sites" / k
    paired = (site / "nerf_metrics.json").exists()
    r = {"monument": k, "name": m["name"], "paired": paired,
         "n_registered": sh["n_images"], "n_usable": sh["n_usable"], "n_selected": sh["n_selected"],
         "arc_deg": sh["arc_deg"], "az_bins": sh["bins_available"], "view_entropy": sh["entropy_selected"],
         "aerial_available": sh["aerial_available"],
         "gs_psnr": native[k]["psnr"], "gs_ssim": native[k]["ssim"], "gs_refit": native[k]["source"] == "refit",
         "gs_size_mb": native[k]["size_mb"], "gs_psnr_640": g640[k]["psnr"], "gs_ssim_640": g640[k]["ssim"],
         "n_test": g640[k]["n_test"]}
    if paired:
        ds = load(site / "dataset.json"); fr = load(site / "filter_report.json")
        gm = load(site / ("gs_metrics_first_run.json" if r["gs_refit"] else "gs_metrics.json"))
        nm = load(site / "nerf_metrics.json")
        reasons = Counter(x for rec in fr["records"] for x in rec["drop_reasons"][:1])
        r.update({"n_filter_input": fr["n_input"], "n_dropped": fr["n_dropped"], "n_kept": fr["n_kept"],
                  "n_person_masked": fr["n_with_person_pixels_masked"], "n_train": gm["n_train"],
                  "drop_reasons": dict(reasons), "bands_available": ds["band_counts_available"],
                  "coverage_score": ds["coverage_score_all"],
                  "gs_minutes_first_run": gm["minutes"], "gs_first_run_psnr": gm["psnr"], "gs_first_run_ssim": gm["ssim"],
                  "gs_scene_scale_first_run": gm.get("scene_scale"),
                  "nerf_psnr": nm["psnr"], "nerf_ssim": nm["ssim"], "nerf_psnr_raw": nm["psnr_identity_colour"],
                  "gs_psnr_raw": gm["psnr_identity_colour"] if not r["gs_refit"] else None,
                  "nerf_minutes": nm["train_minutes"], "nerf_iters": nm["iters"], "nerf_n_train": nm["n_train"],
                  "nerf_by": "machine_B"})
    else:
        r.update({"nerf_psnr": nerfA[k]["nerf_psnr"], "nerf_ssim": None, "nerf_by": "machine_A"})
    rows.append(r)

# ------------------------------------------------------------------ table
cols = ["monument", "name", "paired", "nerf_by", "n_registered", "n_usable", "n_selected", "n_filter_input", "n_dropped",
        "n_kept", "n_person_masked", "n_train", "n_test", "arc_deg", "az_bins", "view_entropy", "coverage_score",
        "aerial_available", "gs_psnr", "gs_ssim", "gs_psnr_640", "gs_ssim_640", "gs_refit", "gs_size_mb",
        "gs_minutes_first_run", "nerf_psnr", "nerf_ssim", "nerf_minutes", "nerf_iters", "nerf_n_train"]
with open(S / "results_all.csv", "w", newline="") as f:
    w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader()
    for r in sorted(rows, key=lambda r: (not r["paired"], -r["gs_ssim"])):
        w.writerow({c: (round(v, 6) if isinstance(v, float) else v) for c, v in r.items() if c in cols})

# ------------------------------------------------------------------ statistics
P = [r for r in rows if r["paired"]]; A = [r for r in rows if not r["paired"]]
arr = lambda rs, key: np.array([r[key] for r in rs], float)
st = {}


def spear(x, y):
    rho, p = stats.spearmanr(x, y); return {"rho": round(float(rho), 3), "p": round(float(p), 3), "n": len(x)}


# paired comparison (identical data, both at full resolution)
d_ssim = arr(P, "gs_ssim") - arr(P, "nerf_ssim"); rel = d_ssim / arr(P, "nerf_ssim")
d_psnr = arr(P, "gs_psnr") - arr(P, "nerf_psnr")
st["paired"] = {
    "n": len(P), "gs_ssim_mean": arr(P, "gs_ssim").mean(), "nerf_ssim_mean": arr(P, "nerf_ssim").mean(),
    "ssim_gap_mean": d_ssim.mean(), "ssim_gap_min": d_ssim.min(), "ssim_gap_max": d_ssim.max(),
    "ssim_gap_min_site": P[int(d_ssim.argmin())]["monument"], "ssim_gap_max_site": P[int(d_ssim.argmax())]["monument"],
    "gs_wins_ssim": int((d_ssim > 0).sum()),
    "ssim_rel_gap_mean": rel.mean(), "ssim_rel_gap_min": rel.min(), "ssim_rel_gap_max": rel.max(),
    "rel_gap_by_site": {r["monument"]: round(float(x), 3) for r, x in zip(P, rel)},
    "gs_psnr_mean": arr(P, "gs_psnr").mean(), "nerf_psnr_mean": arr(P, "nerf_psnr").mean(),
    "psnr_gap_mean": d_psnr.mean(), "nerf_wins_psnr": int((d_psnr < 0).sum()),
    "wilcoxon_ssim_p": stats.wilcoxon(arr(P, "gs_ssim"), arr(P, "nerf_ssim")).pvalue,
    "wilcoxon_psnr_p": stats.wilcoxon(arr(P, "gs_psnr"), arr(P, "nerf_psnr")).pvalue,
    "rank_agreement_ssim": spear(arr(P, "gs_ssim"), arr(P, "nerf_ssim")),
    "rank_agreement_psnr": spear(arr(P, "gs_psnr"), arr(P, "nerf_psnr")),
    "gs_minutes_mean": arr(P, "gs_minutes_first_run").mean(), "nerf_minutes_mean": arr(P, "nerf_minutes").mean(),
    "gs_size_mb_mean": arr(P, "gs_size_mb").mean(),
    "raw_colour_drop_nerf": (arr(P, "nerf_psnr") - arr(P, "nerf_psnr_raw")).mean(),
    "raw_colour_drop_gs": float(np.mean([r["gs_psnr"] - r["gs_psnr_raw"] for r in P if r["gs_psnr_raw"] is not None])),
}
# the other 10 sites (NeRF on the 3DGS machine, both scored at 640 px)
dA = arr(A, "nerf_psnr") - arr(A, "gs_psnr_640")
st["machine_A_sites"] = {"n": len(A), "nerf_psnr_mean": arr(A, "nerf_psnr").mean(), "gs_psnr_640_mean": arr(A, "gs_psnr_640").mean(),
                         "nerf_minus_gs_mean": dA.mean(), "nerf_ahead": int((dA > 0).sum()), "nerf_ahead_by_over_0p1": int((dA > 0.1).sum()),
                         "max_site": A[int(dA.argmax())]["monument"], "max": dA.max(),
                         "wilcoxon_psnr_p": stats.wilcoxon(arr(A, "nerf_psnr"), arr(A, "gs_psnr_640")).pvalue}
st["all20_nerf_psnr_ahead"] = int((d_psnr < 0).sum() + (dA > 0).sum())
# resolution check: native vs 640 px for the 17 sites whose 640 px score is of the same model
same = [r for r in rows if not r["gs_refit"]]
st["resolution_effect_psnr"] = float(np.mean([r["gs_psnr_640"] - r["gs_psnr"] for r in same]))
st["resolution_effect_ssim"] = float(np.mean([r["gs_ssim_640"] - r["gs_ssim"] for r in same]))
st["resolution_effect_n"] = len(same)
# scene-scale fix (first run vs refit, same data and split)
st["scale_fix"] = {r["monument"]: {"scale_first": r["gs_scene_scale_first_run"], "psnr": [r["gs_first_run_psnr"], r["gs_psnr"]],
                                   "ssim": [r["gs_first_run_ssim"], r["gs_ssim"]]} for r in P if r["gs_refit"]}

# data funnel and sampling (paired sites, where the per-photo records exist)
bands = Counter()
for r in P: bands.update(r["bands_available"])
reasons = Counter()
for r in P: reasons.update(r["drop_reasons"])
st["funnel"] = {"registered": int(arr(P, "n_registered").sum()), "usable": int(arr(P, "n_usable").sum()),
                "selected": int(arr(P, "n_filter_input").sum()), "dropped": int(arr(P, "n_dropped").sum()),
                "kept": int(arr(P, "n_kept").sum()), "person_masked": int(arr(P, "n_person_masked").sum()),
                "train": int(arr(P, "n_train").sum()), "test": int(arr(P, "n_test").sum()),
                "drop_reasons": dict(reasons), "bands_available": dict(bands),
                "per_site": {r["monument"]: [r["n_registered"], r["n_usable"], r["n_filter_input"], r["n_kept"], r["n_train"], r["n_test"]] for r in P}}
st["all20"] = {"registered_total": int(arr(rows, "n_registered").sum()), "registered_min": int(arr(rows, "n_registered").min()),
               "registered_max": int(arr(rows, "n_registered").max()), "selected_min": int(arr(rows, "n_selected").min()),
               "selected_max": int(arr(rows, "n_selected").max()), "aerial_total": int(arr(rows, "aerial_available").sum()),
               "n_test_min": int(arr(rows, "n_test").min()), "n_test_max": int(arr(rows, "n_test").max()),
               "sites_capped": int(sum(r["n_usable"] > r["n_selected"] for r in rows)),
               "frac_used_median": float(np.median(arr(rows, "n_selected") / arr(rows, "n_registered")))}

# normalisation by data available: Spearman of each score with each data measure
measures = {"n_registered": "Photos registered", "n_selected": "Photos selected", "arc_deg": "Photo arc", "view_entropy": "View balance (entropy)"}
st["spearman"] = {}
for key in measures:
    st["spearman"][key] = {"gs_ssim_20": spear(arr(rows, key), arr(rows, "gs_ssim")),
                           "gs_psnr_20": spear(arr(rows, key), arr(rows, "gs_psnr")),
                           "nerf_ssim_10": spear(arr(P, key), arr(P, "nerf_ssim")),
                           "nerf_psnr_20": spear(arr(rows, key), np.array([r["nerf_psnr"] for r in rows])),
                           "ssim_gap_10": spear(arr(P, key), d_ssim)}
# per-photo normalisation: score per selected photo is meaningless at a cap, so report tiers instead
tiers = [("360", lambda a: a >= 360), ("190-250", lambda a: 190 <= a < 360), ("120-180", lambda a: a <= 180)]
st["arc_tiers"] = {}
for name, f in tiers:
    t = [r for r in rows if f(r["arc_deg"])]; tp = [r for r in t if r["paired"]]
    st["arc_tiers"][name] = {"n": len(t), "gs_ssim": arr(t, "gs_ssim").mean(), "gs_psnr": arr(t, "gs_psnr").mean(),
                             "nerf_psnr": np.mean([r["nerf_psnr"] for r in t]),
                             "n_paired": len(tp), "nerf_ssim_paired": arr(tp, "nerf_ssim").mean() if tp else None,
                             "gs_ssim_paired": arr(tp, "gs_ssim").mean() if tp else None,
                             "sites": [r["monument"] for r in t]}
q = np.quantile(arr(rows, "n_registered"), [1 / 3, 2 / 3])
st["count_tiers"] = {}
for name, lo, hi in [("low", 0, q[0]), ("mid", q[0], q[1]), ("high", q[1], 1e9)]:
    t = [r for r in rows if lo < r["n_registered"] <= hi] if name != "low" else [r for r in rows if r["n_registered"] <= hi]
    st["count_tiers"][name] = {"n": len(t), "range": [int(min(r["n_registered"] for r in t)), int(max(r["n_registered"] for r in t))],
                               "gs_ssim": arr(t, "gs_ssim").mean(), "gs_psnr": arr(t, "gs_psnr").mean(),
                               "nerf_psnr": float(np.mean([r["nerf_psnr"] for r in t])), "n_paired": sum(r["paired"] for r in t),
                               "nerf_ssim_paired": float(np.mean([r["nerf_ssim"] for r in t if r["paired"]]))}

# drone experiment
reg = load(paths.RESULTS / "drone" / "registered.json")
el = np.array([f["elev"] for f in reg["frames"]])
aer = load(paths.RESULTS / "sites" / "Taj_Mahal" / "nerf_metrics_aerial.json")
taj = load(paths.RESULTS / "sites" / "Taj_Mahal" / "nerf_metrics.json")
st["drone"] = {"n_registered": reg["n_drone_total"], "elev_min": el.min(), "elev_max": el.max(), "elev_median": float(np.median(el)),
               "tourist_drift": reg["tourist_pose_drift_median"], "n_test_aerial": aer["n_test_aerial"],
               "psnr_tourist": taj["psnr"], "ssim_tourist": taj["ssim"], "psnr_aerial": aer["psnr_aerial"], "ssim_aerial": aer["ssim_aerial"],
               "taj_max_tourist_elev": float(max(f["elev"] for f in load(paths.RESULTS / "sites" / "Taj_Mahal" / "dataset.json")["frames"]))}


def clean(o):
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)): return round(float(o), 4)
    if isinstance(o, np.integer): return int(o)
    return o


json.dump(clean(st), open(S / "stats.json", "w"), indent=1)
print(json.dumps(clean({k: v for k, v in st.items() if k not in ("funnel",)}), indent=1)[:6000])
print("funnel", {k: v for k, v in st["funnel"].items() if k != "per_site"})
