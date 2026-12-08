# Samples

Small examples of what the pipeline produces. Full models, videos and datasets are in the repository's GitHub Release.

## Renders: same camera, both methods

Frame 60 of each monument's coverage-fitted orbit, rendered from the 3DGS model (left) and our NeRF (right).
The NeRF videos are cropped to the monument with a density threshold, hence the black background.

| Monument | 3DGS | NeRF (ours) |
|---|---|---|
| Chennakesava Temple Belur | ![](renders/Chennakesava_Temple_Belur_3dgs.jpg) | ![](renders/Chennakesava_Temple_Belur_nerf.jpg) |
| Chennakesava Temple Somanathapura | ![](renders/Chennakesava_Temple_Somanathapura_3dgs.jpg) | ![](renders/Chennakesava_Temple_Somanathapura_nerf.jpg) |
| Gateway of India | ![](renders/Gateway_of_India_3dgs.jpg) | ![](renders/Gateway_of_India_nerf.jpg) |
| Hawa Mahal | ![](renders/Hawa_Mahal_3dgs.jpg) | ![](renders/Hawa_Mahal_nerf.jpg) |
| Hoysaleswara Temple | ![](renders/Hoysaleswara_Temple_3dgs.jpg) | ![](renders/Hoysaleswara_Temple_nerf.jpg) |
| Humayun s Tomb Delhi | ![](renders/Humayun_s_Tomb_Delhi_3dgs.jpg) | ![](renders/Humayun_s_Tomb_Delhi_nerf.jpg) |
| Itmad-Ud-Daulah s Tomb | ![](renders/Itmad-Ud-Daulah_s_Tomb_3dgs.jpg) | ![](renders/Itmad-Ud-Daulah_s_Tomb_nerf.jpg) |
| Taj Mahal | ![](renders/Taj_Mahal_3dgs.jpg) | ![](renders/Taj_Mahal_nerf.jpg) |
| Victoria Memorial Kolkata | ![](renders/Victoria_Memorial_Kolkata_3dgs.jpg) | ![](renders/Victoria_Memorial_Kolkata_nerf.jpg) |
| Vittala Temple | ![](renders/Vittala_Temple_3dgs.jpg) | ![](renders/Vittala_Temple_nerf.jpg) |

## Videos

- `videos/website_previews/`: the short flythrough clips the Monument Atlas plays when you hover a monument (all 20).
- `videos/gs_orbits/`: 3DGS orbit videos along the same coverage-fitted path as the NeRF videos (10 paired sites).

## Training data

`data/Taj_Mahal/` has 8 of the 334 Taj Mahal training photos, spread around the monument, with their people masks
(white = pixel used in the loss) and their poses (`dataset_sample.json`). `ATTRIBUTION.md` links each photo to its
Wikimedia Commons page. The full per-site datasets are in the GitHub Release, or rebuild them with `data_prep/prepare_dataset.py`.
