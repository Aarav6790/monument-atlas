"""Rebuild each monument's coverage frame (up axis, centre, azimuth basis, photo arc, selected photos) from the
public MegaScenes poses, with the same coverage.py / select_views.py code laptop A used for its dataset.json.
No images are downloaded. Output: data/coverage_meta/<Monument>.json and <Monument>_points.npz."""
import json, os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402
paths.import_from(paths.DATA_PREP)
import coverage as cov
import select_views as sv
from fetch_poses import fetch

SHORT = json.load(open(paths.RESULTS / "coverage" / "shortlist.json"))
OUT = str(paths.COVERAGE_META); os.makedirs(OUT, exist_ok=True)
CACHE = str(paths.POSES); os.makedirs(CACHE, exist_ok=True)
WANT = sys.argv[1:]

for s in SHORT:
    if not s.get("shortlisted"):
        continue
    name = s["label"].replace(",", "").replace("(", "").replace(")", "").replace("'", "_")
    name = {"Victoria_Memorial_Kolkata": "Victoria_Memorial_Kolkata", "Lotus_Mahal_Hampi": "Lotus_Mahal_Hampi",
            "Humayun_s_Tomb_Delhi": "Humayun_s_Tomb_Delhi", "Itmad-Ud-Daulah_s_Tomb": "Itmad-Ud-Daulah_s_Tomb",
            "Jama_Masjid_Delhi": "Jama_Masjid_Delhi", "Durga_Temple_Aihole": "Durga_Temple_Aihole"}.get(name, name)
    if WANT and name not in WANT:
        continue
    if os.path.exists(os.path.join(OUT, name + ".json")):
        print("have", name); continue
    npz, status = fetch(s["scene_id"], s["model"], CACHE)
    scene = cov.load_scene(npz)
    geo = cov.analyse(scene)
    sel = sv.select(scene, geo, target=350, aerial_share=0.22)
    idx = sel["indices"]
    frames = [{"qvec": [float(x) for x in scene["qvec"][i]], "tvec": [float(x) for x in scene["tvec"][i]],
               "elev": float(geo["elev"][i]), "az": float(geo["az"][i])} for i in idx]
    xyz = scene["pts_xyz"].astype(np.float64); tl = scene["pts_tracklen"]
    d = np.linalg.norm(xyz - geo["center"], axis=1)
    keep = (tl >= 3) & (d <= np.quantile(d, 0.95))
    np.savez_compressed(os.path.join(OUT, name + "_points.npz"), xyz=xyz[keep].astype(np.float32))
    meta = {"label": s["label"], "scene_id": s["scene_id"], "model": s["model"],
            "up": [float(x) for x in geo["up"]], "center": [float(x) for x in geo["center"]],
            "e1": [float(x) for x in geo["e1"]], "e2": [float(x) for x in geo["e2"]],
            "median_radius": float(sel["median_radius"]), "arc_start": float(sel["arc_start"]), "arc_deg": float(sel["arc_deg"]),
            "frames": frames}
    json.dump(meta, open(os.path.join(OUT, name + ".json"), "w"))
    print(f"{name:36s} {status}  selected {len(idx)}  arc {sel['arc_deg']:.0f} (shortlist {s['arc_deg']:.0f})", flush=True)
