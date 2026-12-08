"""Where data, models and outputs live. Every script imports this instead of hard-coding paths.

Defaults are folders inside the repository (all git-ignored); override any of them with an
environment variable, e.g. `MA_DATA=/mnt/big/monuments python nerf/train_nerf.py ...`.

    data/poses/scene_<id>_m<model>.npz   MegaScenes poses + sparse points  (data_prep/fetch_poses.py)
    data/sites/<Monument>/               images/, masks/, dataset.json, filter_report.json,
                                         points.npz, transforms.json      (data_prep/prepare_dataset.py)
    data/sites/Taj_Mahal_drone/          Taj Mahal tourist photos + registered drone frames (drone/build_dataset.py)
    data/drone/                          COLMAP work folder for the drone registration  (drone/prep_drone.py)
    data/coverage_meta/<Monument>.json   coverage frame rebuilt from public poses       (website/build/meta_from_poses.py)
    models/gs/<Monument>.ply             trained 3DGS models (release asset)
    models/nerf/<Monument>/nerf_model.pt trained NeRF checkpoints (release asset)
    outputs/                             anything a training or rendering run writes
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("MA_DATA", ROOT / "data"))
MODELS = Path(os.environ.get("MA_MODELS", ROOT / "models"))
OUTPUTS = Path(os.environ.get("MA_OUTPUTS", ROOT / "outputs"))
RESULTS = ROOT / "results"

POSES = DATA / "poses"
SITES = DATA / "sites"
DRONE = DATA / "drone"
COVERAGE_META = DATA / "coverage_meta"
GS_MODELS = MODELS / "gs"
NERF_MODELS = MODELS / "nerf"
WEB = ROOT / "website" / "public"

DATA_PREP = ROOT / "data_prep"
GAUSSIAN_SPLATTING = ROOT / "gaussian_splatting"
NERF = ROOT / "nerf"


def monuments():
    """The 20 monuments, from configs/monuments.json."""
    with open(ROOT / "configs" / "monuments.json", encoding="utf-8") as f:
        return json.load(f)["monuments"]


def import_from(*folders):
    """Make sibling code folders importable (e.g. import_from(paths.GAUSSIAN_SPLATTING))."""
    for d in folders:
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))


def numpy_only_render_orbit():
    """render_orbit.py imports gsplat (CUDA) at module level, but its camera-path code is pure numpy.
    Stub gsplat so the path code can be reused on machines without CUDA."""
    import types
    sys.modules.setdefault("gsplat", types.SimpleNamespace(rasterization=None))
    import_from(GAUSSIAN_SPLATTING)
    import render_orbit
    return render_orbit
