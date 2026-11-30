# -*- coding: utf-8 -*-
"""A3a evaluation: TEB baseline (precipitation zero) vs TEB with observed precipitation."""
import io, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = C.ROOT
base, rain = {}, {}
rows = {}
for s in C.SITES:
    b = C.teb_dtsa_from_file(ROOT / f"external/teb_runs/{s}/output/LWU_base.txt", s)
    r = C.teb_dtsa_from_file(ROOT / f"external/teb_rain19/{s}/output/LWU.txt", s)
    assert abs(b["dtsa_K"] - C.PS[s]["teb_dtsa"]) < 1e-9, (s, b["dtsa_K"], C.PS[s]["teb_dtsa"])
    base[s], rain[s] = b["dtsa_K"], r["dtsa_K"]
    rows[s] = dict(base_dtsa=b["dtsa_K"], rain_dtsa=r["dtsa_K"], d_dtsa=r["dtsa_K"] - b["dtsa_K"],
                   base_bias=b["bias_Wm2"], rain_bias=r["bias_Wm2"], n=r["n"])
    print(f"{s:18s} base {b['dtsa_K']:+.3f}  rain {r['dtsa_K']:+.3f}  d {r['dtsa_K']-b['dtsa_K']:+.3f} K")
d = np.array([rows[s]["d_dtsa"] for s in C.SITES])
out = {"_meta": {"script": "analysis/review9_2026-11-30/teb_rain_eval.py",
                 "baseline": "external/teb_runs/<SITE>/output/LWU_base.txt (precipitation zero)",
                 "rain": "external/teb_rain19/<SITE>/output/LWU.txt (metforcing Rainf/Snowf)",
                 "conventions": "r9common (review5 teb_eval, review5 paired bootstrap)"},
       "per_site": rows,
       "d_dtsa_summary": dict(min=float(d.min()), max=float(d.max()), mean=float(d.mean()),
                              mean_abs=float(np.abs(d).mean())),
       "baseline": C.all_variants(base), "rain": C.all_variants(rain)}
for vk in C.VARIANTS:
    for k in ("baseline", "rain"):
        b = out[k][vk]
        print(f"[{vk:11s}] {k:8s} sdr {b['sd_ratio']:.3f} r {b['r']:+.3f} beta {b['beta']:.3f} "
              f"{[round(x,3) for x in b['beta_ci95']]} P(beta>=lam {b['lambda_bound']:.3f})={b['P_beta_ge_lam_bound']:.4f} mbe {b['mbe']:+.3f}")
json.dump(out, open(ROOT / "results/review9_teb_rain.json", "w", encoding="utf-8"), indent=1)
print("wrote results/review9_teb_rain.json")
