# -*- coding: utf-8 -*-
"""Extract the LCZ material table and per-site LCZ fractions of Sun et al. (2025) from the
authors' notebook (envdes/code_CESM_LCZ, 5_generate_LCZ_inputs/5.3_CESM_LCZ/CESM_LCZ.ipynb,
downloaded 2026-11-30 to literature/sun2025_lcz/) WITHOUT executing it: only list literals
are read with ast.literal_eval. NLEV_IMPROAD is taken from the published Table A3
(LCZ4 = 3, LCZ5 = 2), which differs from the notebook list for LCZ4 and LCZ5; both kept."""
import ast, hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "literature/sun2025_lcz/CESM_LCZ.ipynb"
raw = NB.read_bytes()
nb = json.loads(raw.decode("utf-8"))
lit = {}
for c in nb["cells"]:
    if c.get("cell_type") != "code":
        continue
    try:
        tree = ast.parse("".join(c["source"]))
    except SyntaxError:
        continue
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                lit[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
names = lit["GRIDNAME"]; frac = lit["lcz_type"]
SITEMAP = {"AU-Preston": "AU-Pre", "CA-Sunset": "CA-Sun", "FI-Kumpula": "FI-Kum", "FI-Torni": "FI-Tor",
           "FR-Capitole": "FR-Cap", "GR-HECKOR": "GR-HEC", "JP-Yoyogi": "JP-Yoy", "KR-Jungnang": "KR-Jun",
           "KR-Ochang": "KR-Och", "NL-Amsterdam": "NL-Ams", "PL-Lipowa": "PL-Lip", "PL-Narutowicza": "PL-Nar",
           "SG-TelokKurau06": "SG-Tel", "UK-KingsCollege": "UK-Kin", "UK-Swindon": "UK-Swi",
           "US-Baltimore": "US-Bal", "US-Minneapolis1": "US-Mi1", "US-Minneapolis2": "US-Mi2",
           "US-WestPhoenix": "US-Wes"}
sites = {}
for s, g in SITEMAP.items():
    f = frac[names.index(g)]
    dom = max(range(10), key=lambda k: f[k]) + 1
    srt = sorted(f, reverse=True)
    sites[s] = {"lcz_fractions_pct": f, "dominant_lcz": dom, "dominant_pct": srt[0], "second_pct": srt[1]}
tab = {"EM_ROOF": lit["er_cesm"], "EM_WALL": lit["ew_cesm"], "EM_IMPROAD": lit["ei_cesm"],
       "EM_PERROAD": lit["ep_cesm"], "TK_IMPROAD": lit["li_cesm"], "TK_ROOF": lit["lr_cesm"],
       "TK_WALL": lit["lw_cesm"], "CV_ROOF_MJ": lit["cr_cesm"], "CV_WALL_MJ": lit["cw_cesm"],
       "CV_IMPROAD_MJ": lit["ci_cesm"], "THICK_ROOF": lit["zr_cesm"], "THICK_WALL": lit["zw_cesm"],
       "T_BUILDING_MIN": lit["tmin_cesm"], "NLEV_IMPROAD_notebook": lit["nlev"],
       "NLEV_IMPROAD_tableA3": [3, 2, 2, 3, 2, 2, 2, 2, 2, 2]}
out = {"_source": {"notebook": str(NB.relative_to(ROOT)), "sha256": hashlib.sha256(raw).hexdigest(),
                   "repository": "https://github.com/envdes/code_CESM_LCZ (Sun and Zheng, 2025)",
                   "paper": "Sun et al. (2025), JAMES 17, e2025MS004934, Tables A1 and A3",
                   "index": "list position k = LCZ k+1 (LCZ 1-10)"},
       "table": tab, "sites": sites}
json.dump(out, open(Path(__file__).with_name("lcz_params_sun2025.json"), "w", encoding="utf-8"), indent=1)
for s, d in sites.items():
    print(f"{s:17s} LCZ{d['dominant_lcz']:<2d} {d['dominant_pct']:5.1f}% (next {d['second_pct']:.1f}%)")
