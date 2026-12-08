# Monument Atlas: Gaussian Splatting vs NeRF on Indian monuments from tourist photos

**Authors: Uday Sodhi and Aarav Singh Luthra**

Code, results and report for a comparison of **3D Gaussian Splatting (3DGS)** and **NeRF** on 20 Indian monuments,
reconstructed from Wikimedia Commons tourist photos with camera poses from [MegaScenes](https://megascenes.github.io).

- **Report:** [`report/main.pdf`](report/main.pdf) (LaTeX source `report/main.tex`)
- **Live demo:** https://monument-atlas.netlify.app (all 20 models viewable in the browser)

## Main results

| | 3DGS | NeRF (ours) |
|---|---|---|
| SSIM, 10 paired sites (identical data and split) | **0.591** | 0.517 |
| PSNR, 10 paired sites | 15.48 dB | 15.26 dB |
| Sites where the method has higher SSIM | **10 of 10** | 0 of 10 |

- Photo count does not predict quality (Spearman ρ = −0.17); the photographed arc weakly does (ρ = +0.33).
- The 3DGS advantage does not depend on how much data a site has.
- A tourist-only NeRF drops from 16.8 to 11.5 dB PSNR when tested on held-out drone views.

All numbers are held-out photos (every 8th), with colour fitted on the left half of each photo and scored on the right half.

## Repository layout

| Folder | Contents |
|---|---|
| `data_prep/` | MegaScenes pose download, coverage analysis, azimuth-balanced view selection, photo download and undistortion, people masks (Mask R-CNN), nerfstudio export |
| `gaussian_splatting/` | 3DGS trainer (gsplat rasteriser, per-photo colour transform, masked L1+SSIM loss), orbit renderer, diagnostics |
| `nerf/` | Our NeRF: `model.py` (tri-plane + voxel grid, NeRF-W appearance codes, mip-NeRF 360 contraction), `train_nerf.py` (training, evaluation, orbit videos) |
| `drone/` | Registering Taj Mahal drone-video frames into the tourist reconstruction (COLMAP / pycolmap); `cuda_experiment/` holds the prepared 3DGS/NeRF ± drone script |
| `analysis/` | `build_results.py` (results table and every statistic in the report) and `make_figures.py` (report figures) |
| `results/` | Per-site metrics, dataset and filter records, logs and held-out comparisons (`sites/`); summary tables (`summary/`); coverage of all candidate sites (`coverage/`); drone registration (`drone/`); figures (`figures/`) |
| `website/` | The Monument Atlas site (`public/index.html`, a WebGL Gaussian-splat viewer) and the scripts that convert models for it (`build/`) |
| `samples/` | Example renders of both methods from the same camera, website preview clips, 3DGS orbit videos, and sample training photos with masks |
| `early_prototype/` | First from-scratch MVS, NeRF and 3DGS implementations on Qutb Minar (Apple M4) |
| `configs/monuments.json` | The 20 monuments, their MegaScenes scene ids and which machine ran each NeRF |
| `paths.py` | All data/model/output locations (override with `MA_DATA`, `MA_MODELS`, `MA_OUTPUTS`) |

## Reproduce

Regenerate the report's numbers and figures from the results in this repository (no GPU needed):

```bash
pip install numpy scipy matplotlib pillow
python analysis/build_results.py      # -> results/summary/results_all.csv, stats.json
python analysis/make_figures.py       # -> results/figures/
cd report && tectonic main.tex        # -> report/main.pdf
```

Rebuild a site from scratch (downloads poses and photos from the public MegaScenes bucket):

```bash
python data_prep/prepare_dataset.py --npz data/poses/scene_113197_m0.npz --scene 113197 \
       --out data/sites/Taj_Mahal --label Taj_Mahal --target 350 --max-dim 1400
python data_prep/make_masks.py --data data/sites/Taj_Mahal --apply
python gaussian_splatting/train_gs.py --data data/sites/Taj_Mahal --out outputs/gs/Taj_Mahal              # CUDA + gsplat
python nerf/train_nerf.py --data data/sites/Taj_Mahal --out outputs/nerf/Taj_Mahal --iters 6000 --fast_eval  # CUDA, MPS or CPU
```

Scene ids for every monument are in `configs/monuments.json`; `env/gsenv.sh` has the CUDA environment used for 3DGS
(RTX 5060 laptop GPU, CUDA 12.8). Our NeRF ran on an Apple M4 (16 GB) with PyTorch MPS.

Trained models, full training datasets, all videos and the built website are too large for git. They are attached to the
[GitHub Release](https://github.com/Aarav6790/monument-atlas/releases) (see `docs/RELEASE_ASSETS.md`).

## Data and licences

Photos are from Wikimedia Commons via MegaScenes. Each keeps its original licence, and `dataset.json` records every
photo's original Commons file name (`orig_name`) for attribution. The Taj Mahal drone frames come from a third-party video
and are not redistributed; only their registered poses are included (`results/drone/`).

## Notes

- Ten sites had NeRF trained on the 3DGS machine, which recorded PSNR only (`results/summary/nerf_machine_A.json`). SSIM
  comparisons therefore use only the 10 paired sites.
- Three 3DGS sites (Gateway of India, Vittala Temple, Chennakesava Belur) were refit after a scene-scale fix. Both runs are kept:
  `gs_metrics_first_run.json` and `gs_metrics.json`.

## Authors

This project is by **Uday Sodhi** and **Aarav Singh Luthra**.
