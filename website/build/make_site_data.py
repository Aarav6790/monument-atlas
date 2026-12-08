"""Per-monument data for the site: place, coordinates, label placement, photo coverage, scores."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import paths  # noqa: E402
H = os.path.dirname(os.path.abspath(__file__))
idx = {r["monument"]: r for r in json.load(open(paths.RESULTS / "summary" / "gs_scores_native.json"))}
mc = {r["monument"]: r for r in json.load(open(paths.RESULTS / "summary" / "nerf_machine_A.json"))}
B = {"Victoria_Memorial_Kolkata": "Victoria_Memorial_Kolkata", "Taj_Mahal": "Taj_Mahal", "Hawa_Mahal": "Hawa_Mahal",
     "Itmad-Ud-Daulah_s_Tomb": "Itmad_Ud_Daulah_Tomb", "Humayun_s_Tomb_Delhi": "Humayuns_Tomb_Delhi", "Gateway_of_India": "Gateway_of_India",
     "Vittala_Temple": "Vittala_Temple", "Chennakesava_Temple_Belur": "Chennakesava_Temple_Belur",
     "Chennakesava_Temple_Somanathapura": "Chennakesava_Temple_Somanathapura", "Hoysaleswara_Temple": "Hoysaleswara_Temple"}
# key: (name, place, lat, lon, label side, label y, note)
M = {
 "Harmandir_Sahib": ("Harmandir Sahib", "Amritsar, Punjab", 31.6200, 74.8765, "L", 205, None),
 "Jama_Masjid_Delhi": ("Jama Masjid", "Delhi", 28.6507, 77.2334, "R", 246, None),
 "Humayun_s_Tomb_Delhi": ("Humayun's Tomb", "Delhi", 28.5933, 77.2507, "R", 288, None),
 "Qutb_Minar": ("Qutb Minar", "Delhi", 28.5245, 77.1855, "R", 330, None),
 "Taj_Mahal": ("Taj Mahal", "Agra, Uttar Pradesh", 27.1751, 78.0421, "R", 374, None),
 "Itmad-Ud-Daulah_s_Tomb": ("Itmad-ud-Daulah's Tomb", "Agra, Uttar Pradesh", 27.1925, 78.0311, "R", 416, None),
 "Amber_Fort": ("Amber Fort", "Jaipur, Rajasthan", 26.9855, 75.8513, "L", 350, "Most photos are of courtyard interiors; only 14% show the whole fort, so no method recovers it well."),
 "Hawa_Mahal": ("Hawa Mahal", "Jaipur, Rajasthan", 26.9239, 75.8267, "L", 396, None),
 "Victoria_Memorial_Kolkata": ("Victoria Memorial", "Kolkata, West Bengal", 22.5448, 88.3426, "R", 562, None),
 "Konark_Sun_Temple": ("Konark Sun Temple", "Konark, Odisha", 19.8876, 86.0945, "R", 650, None),
 "Gateway_of_India": ("Gateway of India", "Mumbai, Maharashtra", 18.9220, 72.8347, "L", 668, None),
 "Charminar": ("Charminar", "Hyderabad, Telangana", 17.3616, 78.4747, "R", 735, "Only 120 degrees of Charminar was ever photographed; the back is guesswork."),
 "Durga_Temple_Aihole": ("Durga Temple", "Aihole, Karnataka", 16.0213, 75.8822, "L", 744, None),
 "Vittala_Temple": ("Vittala Temple", "Hampi, Karnataka", 15.3422, 76.4746, "L", 788, "Visitors photograph it from inside the complex, so the orbit video from outside is mostly haze."),
 "Lotus_Mahal_Hampi": ("Lotus Mahal", "Hampi, Karnataka", 15.3196, 76.4710, "L", 832, None),
 "Chennakesava_Temple_Belur": ("Chennakesava Temple", "Belur, Karnataka", 13.1622, 75.8601, "L", 876, "Many photos are close-ups of carvings rather than the whole temple."),
 "Hoysaleswara_Temple": ("Hoysaleswara Temple", "Halebidu, Karnataka", 13.2130, 75.9945, "L", 920, "Photos are mostly close-ups of individual sculptures (26% show the building), so the structure cannot be recovered."),
 "Mysore_Palace": ("Mysore Palace", "Mysuru, Karnataka", 12.3052, 76.6552, "L", 964, None),
 "Chennakesava_Temple_Somanathapura": ("Chennakesava Temple", "Somanathapura, Karnataka", 12.2760, 76.8814, "L", 1008, "Many photos are close-ups of carvings rather than the whole temple."),
 "Shore_Temple": ("Shore Temple", "Mahabalipuram, Tamil Nadu", 12.6163, 80.1993, "R", 912, None),
}
out = []
for k, (name, place, lat, lon, side, ly, note) in M.items():
    info = json.load(open(paths.WEB / (k + ".json")))
    if info.get("aerial"):  # 3D view is laptop A's merged tourist+drone model; card stats stay those of the scored tourist model
        n3d = info["n"]; info = json.load(open(os.path.join(H, "taj_tourist_model_stats.json"))); info["n"] = n3d
    s = idx[k]
    d = {"key": k, "name": name, "place": place, "lat": lat, "lon": lon, "side": side, "ly": ly, "note": note,
         "arc": info["arc_deg"], "photos": info["n_photos"], "splats": info["n"],
         "gs_psnr": round(s["psnr"], 2), "gs_ssim": round(s["ssim"], 3), "gs_refit": s["source"] == "refit",
         "gs_video": (paths.WEB / (k + "_gs.mp4")).exists()}
    if k in B:
        mp = paths.RESULTS / "sites" / k / "nerf_metrics.json"
        if os.path.exists(mp):
            m = json.load(open(mp)); d["nerf_psnr"] = round(m["psnr"], 2); d["nerf_ssim"] = round(m["ssim"], 3); d["nerf_by"] = "machine B"
    elif k in mc:
        d["nerf_psnr"] = round(mc[k]["nerf_psnr"], 2); d["nerf_by"] = "machine A"
    out.append(d)
json.dump(out, open(paths.WEB / "monuments.json", "w"), indent=0)
print(len(out), "monuments;", sum("nerf_psnr" in d for d in out), "with NeRF scores")
