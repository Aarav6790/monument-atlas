#!/bin/bash
# Full pipeline on one MegaScenes scene. GPU jobs run one after another
# (on a 16 GB Mac they run out of memory if run together).
set -e
cd "$(dirname "$0")"
NAME=${1:-qutub}
SCENE=${2:-275801}
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONUNBUFFERED=1
export MS_SCENE=$NAME/undist MS_RESULTS=results_$NAME

python prepare_scene.py --scene $SCENE --name $NAME
cd recon
python nerf.py --iters 10000          # ~45 min on Apple M4
python mvs.py                         # ~20 min (depth maps, fused points, Poisson mesh)
python gs.py --iters 7000             # ~65 min
python surface.py gs                  # mesh from splat depth (TSDF)
python surface.py nerf                # mesh from NeRF depth (TSDF)
python surface.py figs                # side-by-side mesh comparison images
echo "Results in results_$NAME/"
