"""Report figures, from results/summary/stats.json, results_all.csv and the per-site files.

    python analysis/make_figures.py          (run analysis/build_results.py first)
writes results/figures/fig*.pdf (vector, used by report/main.tex) and .png previews.
The orbit stills for the qualitative figure come from the release (models/stills/), see docs/DATA.md.
"""
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import paths  # noqa: E402

GS, NERF, GREY, INK, INK2 = "#257de0", "#f47230", "#c9c9c9", "#191919", "#666666"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.6,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.5, "legend.frameon": False,
                     "pdf.fonttype": 42, "savefig.dpi": 200})
OUT = paths.RESULTS / "figures"; OUT.mkdir(parents=True, exist_ok=True)
st = json.load(open(paths.RESULTS / "summary" / "stats.json"))
rows = list(csv.DictReader(open(paths.RESULTS / "summary" / "results_all.csv")))
num = lambda r, k: float(r[k]) if r[k] not in ("", "None") else np.nan
NAME = {m["key"]: m["name"] for m in paths.monuments()}
SHORT = {"Chennakesava_Temple_Belur": "Chennakesava, Belur", "Chennakesava_Temple_Somanathapura": "Chennakesava, Somanathapura",
         "Victoria_Memorial_Kolkata": "Victoria Memorial", "Itmad-Ud-Daulah_s_Tomb": "Itmad-ud-Daulah"}
label = lambda k: SHORT.get(k, NAME[k])


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: data funnel + azimuth sampling
fig = plt.figure(figsize=(7.0, 2.05))
ax = fig.add_axes([0.0, 0.12, 0.30, 0.78])
f = st["funnel"]
stages = [("Registered in MegaScenes", f["registered"]), ("Usable poses", f["usable"]), ("Selected (balanced, cap 350)", f["selected"]),
          ("Kept after filtering", f["kept"]), ("Training", f["train"]), ("Held out (every 8th)", f["test"])]
y = np.arange(len(stages))[::-1]
ax.barh(y, [v for _, v in stages], color=[GREY, GREY, GS, GS, GS, NERF], height=0.62)
for yi, (s, v) in zip(y, stages):
    ax.text(v + 250, yi, f"{v:,}", va="center", color=INK, fontsize=7)
ax.set_yticks(y, [s for s, _ in stages]); ax.set_xlim(0, 16500); ax.grid(axis="y", visible=False)
ax.set_xticks([0, 5000, 10000, 15000], ["0", "5k", "10k", "15k"]); ax.set_xlabel("photos, summed over the 10 paired sites")
ax.set_title("(a) Data funnel", loc="left", fontsize=8, color=INK)
for i, k in enumerate(["Taj_Mahal", "Gateway_of_India", "Hawa_Mahal"]):
    ds = json.load(open(paths.RESULTS / "sites" / k / "dataset.json"))
    av, se = np.array(ds["avail_hist"], float), np.array(ds["sel_hist"], float)
    a = fig.add_axes([0.46 + i * 0.19, 0.06, 0.15, 0.74], projection="polar")
    th = np.deg2rad(np.arange(36) * 10 + 5)
    a.bar(th, np.sqrt(av / av.max()), width=np.deg2rad(9), color=GREY, linewidth=0)
    a.bar(th, 0.85 * np.sqrt(se / se.max()), width=np.deg2rad(5), color=GS, linewidth=0)
    a.set_theta_zero_location("N"); a.set_theta_direction(-1); a.set_yticks([]); a.set_xticks(np.deg2rad([0, 90, 180, 270]), [])
    a.grid(color="#e4e4e4", linewidth=0.4); a.spines["polar"].set_color("#cfcfcf"); a.spines["polar"].set_linewidth(0.5)
    a.set_title(f"({'bcd'[i]}) {label(k)}\n{int(av.sum()):,} avail., arc {ds['arc_deg']:.0f}°", fontsize=7, color=INK, pad=6)
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GREY), plt.Rectangle((0, 0), 1, 1, color=GS)],
           labels=["available photos per 10° bin (√, scaled to max)", "selected for training (√, scaled to max)"],
           loc="lower center", bbox_to_anchor=(0.73, -0.13), ncol=2, fontsize=6.5, handlelength=1, columnspacing=1.2)
save(fig, "fig1_data_sampling")

# ---------------------------------------------------------------- Fig 2: paired comparison (dumbbells)
P = sorted([r for r in rows if r["paired"] == "True"], key=lambda r: num(r, "gs_ssim"))
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.45), sharey=True, gridspec_kw={"wspace": 0.08})
y = np.arange(len(P))
for ax, met, lab, lo, hi in [(axs[0], "ssim", "SSIM (higher is better)", 0.32, 0.79), (axs[1], "psnr", "PSNR, dB (higher is better)", 12.2, 17.8)]:
    g = np.array([num(r, "gs_" + met) for r in P]); n = np.array([num(r, "nerf_" + met) for r in P])
    ax.hlines(y, np.minimum(g, n), np.maximum(g, n), color="#bdbdbd", linewidth=1.2, zorder=1)
    ax.scatter(n, y, s=22, color=NERF, zorder=3, edgecolor="white", linewidth=0.8, label="NeRF (ours)")
    ax.scatter(g, y, s=22, color=GS, zorder=3, edgecolor="white", linewidth=0.8, label="3DGS")
    ax.set_xlabel(lab); ax.set_xlim(lo, hi); ax.grid(axis="y", visible=False)
axs[0].set_yticks(y, [label(r["monument"]) for r in P])
for yi, r in zip(y, P):
    d = num(r, "gs_ssim") - num(r, "nerf_ssim")
    axs[0].text(0.787, yi, f"+{d:.3f}", ha="right", va="center", fontsize=6.3, color=INK2)
axs[1].legend(loc="lower right", fontsize=6.8, handletextpad=0.2, borderaxespad=0.2)
axs[0].set_title("(a) SSIM: 3DGS ahead at 10 of 10 sites", loc="left", fontsize=8, color=INK)
axs[1].set_title("(b) PSNR: split, NeRF ahead at 4 of 10", loc="left", fontsize=8, color=INK)
save(fig, "fig2_paired_comparison")

# ---------------------------------------------------------------- Fig 3: PSNR difference, all 20
R = sorted(rows, key=lambda r: num(r, "nerf_psnr") - (num(r, "gs_psnr") if r["paired"] == "True" else num(r, "gs_psnr_640")))
fig, ax = plt.subplots(figsize=(3.35, 3.1))
for i, r in enumerate(R):
    g = num(r, "gs_psnr") if r["paired"] == "True" else num(r, "gs_psnr_640")
    d = num(r, "nerf_psnr") - g
    ax.barh(i, d, color=GS if r["paired"] == "True" else NERF, height=0.68)
    ax.text(d + (0.06 if d >= 0 else -0.06), i, f"{d:+.2f}", va="center", ha="left" if d >= 0 else "right", fontsize=5.8, color=INK2)
ax.axvline(0, color="#8a8a8a", linewidth=0.6)
ax.set_yticks(range(len(R)), [label(r["monument"]) for r in R], fontsize=6.3); ax.grid(axis="y", visible=False)
ax.set_xlim(-2.6, 4.3); ax.set_xlabel("NeRF PSNR − 3DGS PSNR (dB)")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=GS), plt.Rectangle((0, 0), 1, 1, color=NERF)],
          labels=["paired: our NeRF vs 3DGS, full res.", "NeRF on 3DGS machine vs 3DGS, 640 px"], loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=1, fontsize=6, handlelength=1)
save(fig, "fig3_psnr_difference")

# ---------------------------------------------------------------- Fig 4: scores against data available
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.42})
allr = rows; Pr = [r for r in rows if r["paired"] == "True"]
sp = st["spearman"]
for ax, key, xl, logx, rk in [(axs[0], "n_registered", "photos registered in MegaScenes (log)", True, "n_registered"),
                              (axs[1], "arc_deg", "photo arc around the monument (°)", False, "arc_deg")]:
    x = np.array([num(r, key) for r in allr]); g = np.array([num(r, "gs_ssim") for r in allr])
    xp = np.array([num(r, key) for r in Pr]); n = np.array([num(r, "nerf_ssim") for r in Pr])
    ax.scatter(x, g, s=16, color=GS, edgecolor="white", linewidth=0.7, zorder=3, label=f"3DGS, 20 sites (ρ = {sp[rk]['gs_ssim_20']['rho']:+.2f})")
    ax.scatter(xp, n, s=16, color=NERF, edgecolor="white", linewidth=0.7, zorder=3, marker="D", label=f"NeRF, 10 sites (ρ = {sp[rk]['nerf_ssim_10']['rho']:+.2f})")
    if logx: ax.set_xscale("log"); ax.set_xticks([200, 500, 1000, 2000, 5000], ["200", "500", "1k", "2k", "5k"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    else: ax.set_xticks([120, 180, 240, 300, 360])
    ax.set_xlabel(xl); ax.set_ylim(0.20, 0.74); ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.1, borderaxespad=0.1)
axs[0].set_ylabel("SSIM on held-out photos")
for k, dx, dy, ha in [("Hoysaleswara_Temple", 5, -3, "left"), ("Taj_Mahal", 3, 6, "right")]:
    r = next(r for r in allr if r["monument"] == k)
    axs[0].annotate(label(k).replace(" Temple", ""), (num(r, "n_registered"), num(r, "gs_ssim")), xytext=(dx, dy), textcoords="offset points", fontsize=5.8, color=INK2, ha=ha)
axs[0].set_title("(a) vs photo count", loc="left", fontsize=8, color=INK)
axs[1].set_title("(b) vs photo arc", loc="left", fontsize=8, color=INK)
ax = axs[2]
x = np.array([num(r, "n_registered") for r in Pr]); rel = np.array([(num(r, "gs_ssim") - num(r, "nerf_ssim")) / num(r, "nerf_ssim") * 100 for r in Pr])
ax.scatter(x, rel, s=16, color=INK2, edgecolor="white", linewidth=0.7, zorder=3)
for r, xi, yi in zip(Pr, x, rel):
    off = {"Chennakesava_Temple_Somanathapura": (5, -2, "left"), "Chennakesava_Temple_Belur": (5, -2, "left"),
           "Humayun_s_Tomb_Delhi": (0, 5, "center"), "Taj_Mahal": (3, -10, "right")}.get(r["monument"])
    if off:
        ax.annotate(label(r["monument"]).replace("Chennakesava, ", "Chenn., "), (xi, yi), xytext=off[:2], textcoords="offset points", fontsize=5.6, color=INK2, ha=off[2])
ax.set_xscale("log"); ax.set_xticks([200, 500, 1000, 2000, 5000], ["200", "500", "1k", "2k", "5k"]); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.set_ylim(0, 36)
ax.set_xlabel("photos registered (log)"); ax.set_ylabel("3DGS SSIM advantage (%)")
ax.set_title(f"(c) gap vs count (ρ = {sp['n_registered']['ssim_gap_10']['rho']:+.2f})", loc="left", fontsize=8, color=INK)
save(fig, "fig4_normalised_by_data")

# ---------------------------------------------------------------- Fig 5: qualitative, same orbit camera
stills = paths.MODELS / "stills"
pairs = [k for k in ["Taj_Mahal", "Chennakesava_Temple_Belur"] if (stills / f"{k}_gs_0060.png").exists()]
if pairs:
    from PIL import Image
    fig, axs = plt.subplots(len(pairs), 2, figsize=(7.0, 2.0 * len(pairs)), gridspec_kw={"wspace": 0.02, "hspace": 0.12})
    for i, k in enumerate(pairs):
        for j, (m, t) in enumerate([("gs", "3DGS"), ("nerf", "NeRF (ours)")]):
            a = axs[i, j]; a.imshow(Image.open(stills / f"{k}_{m}_0060.png")); a.set_xticks([]); a.set_yticks([]); a.grid(False)
            for s in a.spines.values(): s.set_visible(False)
            a.set_title(f"{label(k)}: {t}", fontsize=7.5, color=INK, loc="left", pad=2)
    save(fig, "fig5_qualitative")
print("figures ->", OUT)
