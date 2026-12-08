#!/bin/bash
# Taj Mahal drone experiment on laptop A (CUDA). Four runs on ONE dataset and ONE split:
#   3DGS (laptop A's own train_gs.py + gsplat)  x  {tourist photos only, + drone frames}
#   NeRF (laptop B's recon/nerf.py, now on CUDA) x  {tourist photos only, + drone frames}
# then results/comparison.md and results/comparison_ascend.mp4.
# Run from inside this folder after `source gsenv.sh` (the same env laptop A used for its splats).
set -e
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
PY=${PY:-python}
D=data/Taj_Mahal_drone

$PY -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('GPU:', torch.cuda.get_device_name(0))"
mkdir -p results logs

# ---------- 3DGS: laptop A's trainer (train_gs_drone.py = train_gs.py + tourist/aerial score split) ----------
$PY scripts/train_gs_drone.py --data $D --out results/gs_tourist_only --no-drone 2>&1 | tee logs/gs_tourist_only.txt
$PY scripts/train_gs_drone.py --data $D --out results/gs_with_drone           2>&1 | tee logs/gs_with_drone.txt
for R in gs_tourist_only gs_with_drone; do
  # --data points at the tourist-only dataset.json so BOTH models fly the identical camera path
  $PY scripts/render_orbit.py --data data/Taj_Mahal_render --model results/$R --out results/$R --mode orbit --still-every 60
  $PY scripts/render_orbit.py --data data/Taj_Mahal_render --model results/$R --out results/$R --mode ascend --elev-top 30
done

# ---------- NeRF: laptop B's code (same as the Mac runs; 6000 iterations like every other monument) ----------
$PY nerf/nerf_handoff.py --data $D --out results/nerf_tourist_only --no_drone --iters 6000 --modes orbit,ascend --elev_top 30 2>&1 | tee logs/nerf_tourist_only.txt
$PY nerf/nerf_handoff.py --data $D --out results/nerf_with_drone             --iters 6000 --modes orbit,ascend --elev_top 30 2>&1 | tee logs/nerf_with_drone.txt

$PY make_comparison.py
echo "ALL DONE -> results/comparison.md, results/comparison_ascend.mp4"
