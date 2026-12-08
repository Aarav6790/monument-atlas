# 3D reconstruction of monuments from internet photos (MegaScenes)

Three ways to turn ordinary photos into 3D, written from scratch in PyTorch so they run on a Mac (Apple Silicon / MPS). No NVIDIA GPU is needed, and they also run on CUDA or CPU.

| Method | File | Output |
|---|---|---|
| Dense multi-view stereo (MVS) | `recon/mvs.py` | depth map per photo, then fused point cloud, then Poisson mesh |
| NeRF | `recon/nerf.py` | neural radiance field: novel views, depth, orbit video |
| 3D Gaussian splatting | `recon/gs.py` | 3D Gaussians (`splat.ply`, opens in any 3DGS viewer), novel views, orbit video |
| Surfaces from NeRF / splats | `recon/surface.py` | TSDF fusion of rendered depth, then a mesh |

The data and camera poses come from the [MegaScenes dataset](https://megascenes.github.io), which publishes COLMAP reconstructions of Wikimedia Commons photos, downloaded from its public S3 bucket.

## Setup
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
brew install colmap        # or: sudo apt install colmap  (only used for undistortion)
```

## Run (Qutb Minar, MegaScenes scene 275801)
```bash
./run_all.sh qutub 275801
```
Or step by step: `python prepare_scene.py --scene 275801 --name qutub`, then from `recon/` with
`MS_SCENE=qutub/undist MS_RESULTS=results_qutub` set, run `nerf.py`, `mvs.py`, `gs.py` and `surface.py gs|nerf|figs`.
Find other scenes' IDs in `https://megascenes.s3.us-west-2.amazonaws.com/metadata/categories.json`.

## What each part does
- **`common.py`**: loads the undistorted COLMAP model, normalises the scene so the monument sits in a unit sphere, and holds out every 10th photo for testing.
- **`nerf.py`**: multi-resolution tri-plane and voxel features (K-Planes style; faster than a hash grid on Apple GPUs), mip-NeRF 360 scene contraction, a per-photo appearance code (NeRF-W) for lighting changes, coarse-to-fine ray sampling, and a Charbonnier loss.
- **`gs.py`**: Gaussians start from the SfM points. It includes an EWA projection, a vectorised tile rasteriser in pure PyTorch, clone/split/prune densification, an L1 + SSIM loss, a per-photo colour matrix and sky colour, and random-crop training when a view exceeds the memory budget.
- **`mvs.py`**: plane-sweep stereo with NCC over 128 depths and 5 neighbour views, best-2 aggregation, multi-view geometric consistency filtering, fusion, and screened Poisson meshing (Open3D).
- **`surface.py`**: TSDF fusion of NeRF or splat depth maps on a 320³ grid, then marching cubes, plus mesh rendering for figures.

## Results on Qutb Minar (400 photos, Apple M4, 16 GB)
| Method | Held-out PSNR (colour-corrected) | Time | Surface |
|---|---|---|---|
| MVS + Poisson | n/a | ~16 min | complete but noisy (2.2M vertices) |
| NeRF | 18.4 dB | ~45 min | upper tower missing |
| Gaussian splatting | 18.5 dB | ~66 min | most complete and cleanest (via TSDF) |

## Notes and gotchas
- Run GPU jobs one at a time on a 16 GB Mac. Running them together causes out-of-memory errors.
- Import `torch` before `open3d` (already done in the code), or you get a segfault on macOS.
- `KMP_DUPLICATE_LIB_OK=TRUE` is needed because torch and open3d each ship their own OpenMP runtime.
- On an NVIDIA machine, compare against the standard tools: COLMAP dense stereo, nerfstudio, and gsplat or the official 3DGS code.
