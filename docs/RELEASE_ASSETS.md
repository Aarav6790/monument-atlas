# Release assets

Large files live in the [GitHub Release](https://github.com/Aarav6790/monument-atlas/releases), not in git.
Download what you need into the folders `paths.py` expects.

| Asset | What it is | Put it in |
|---|---|---|
| `gs_<Monument>.ply` (20) | Trained 3DGS models, standard INRIA format (opens in SuperSplat, antimatter15/splat, Blender) | `models/gs/<Monument>.ply` |
| `gs_Taj_Mahal_Merged_tourist_plus_drone.ply` | 3DGS model of the Taj Mahal trained on tourist photos plus drone frames (used by the website) | `models/gs/Taj_Mahal_Merged.ply` |
| `nerf_<Monument>.pt` (10) | Our NeRF checkpoints for the 10 paired sites | `models/nerf/<Monument>/nerf_model.pt` |
| `data_<Monument>.zip` (10) | Exact training/test data of the 10 paired sites: `images/`, `masks/`, `dataset.json`, `filter_report.json`, `points.npz`, `transforms.json` | unzip into `data/sites/` |
| `megascenes_poses_20_sites.zip` | MegaScenes poses and sparse points for all 20 sites (input to `data_prep/prepare_dataset.py`) | unzip into `data/` |
| `videos_nerf_orbits.zip` | NeRF orbit videos, all 20 sites | anywhere |
| `videos_gs_orbits.zip` | 3DGS orbit videos, 10 paired sites | anywhere |
| `website_built.zip` | The complete built Monument Atlas site (deploy as-is to Netlify or Vercel) | anywhere |

For the 10 sites whose datasets are not attached, rebuild them from the poses with `data_prep/prepare_dataset.py`;
it downloads the same photos from the public MegaScenes bucket.

Photos are from Wikimedia Commons via MegaScenes and keep their original licences; `dataset.json` lists each photo's
Commons file name (`orig_name`). The Taj Mahal drone frames come from a third-party video and are not included.
