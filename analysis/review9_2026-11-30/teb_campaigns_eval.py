# -*- coding: utf-8 -*-
"""Evaluate the review-9 TEB campaigns (LCZ materials, LCZ + observed albedo, LCZ + albedo +
precipitation, and the six uniform material perturbations at all 19 records) with the frozen
conventions (r9common). Baseline and albedo-constrained runs are re-evaluated for reference."""
import io, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = C.ROOT
CAMPS = {"baseline": "teb_runs/{s}/output/LWU_base.txt", "albedo": "teb_albedo19/{s}/LWU_alb.txt",
         "precip": "teb_rain19/{s}/output/LWU.txt", "lcz": "teb_r9lcz/{s}/output/LWU.txt",
         "lcz_alb": "teb_r9lczalb/{s}/output/LWU.txt", "lcz_alb_precip": "teb_r9best/{s}/output/LWU.txt",
         **{f"probe_{p}": f"teb_r9p_{p}/{{s}}/output/LWU.txt" for p in
            ("TC_half", "TC_double", "TI_half", "TI_double", "ROOF_light", "EMIS_low")}}
out = {"_meta": {"script": "analysis/review9_2026-11-30/teb_campaigns_eval.py", "sources": CAMPS}}
base = {s: C.PS[s]["teb_dtsa"] for s in C.SITES}
for name, pat in CAMPS.items():
    per, bias = {}, {}
    for s in C.SITES:
        r = C.teb_dtsa_from_file(ROOT / "external" / pat.format(s=s), s)
        per[s], bias[s] = r["dtsa_K"], r["bias_Wm2"]
    if name == "baseline":
        assert max(abs(per[s] - base[s]) for s in C.SITES) < 1e-9
    d = np.array([per[s] - base[s] for s in C.SITES])
    blk = {"per_site_dtsa": per, "per_site_lwup_bias": bias,
           "delta_vs_baseline": {"min": float(d.min()), "max": float(d.max()), "mean": float(d.mean())},
           "metrics": C.all_variants(per, ndraw=100_000)}
    out[name] = blk
    c = blk["metrics"]["core16"]; a = blk["metrics"]["all19"]
    print(f"{name:16s} d {d.min():+.2f}..{d.max():+.2f} | core sdr {c['sd_ratio']:.3f} r {c['r']:+.3f} beta {c['beta']:.3f} "
          f"CI {np.round(c['beta_ci95'],3)} P(b>=lam) {c['P_beta_ge_lam_bound']:.3f} mbe {c['mbe']:+.2f} | all19 beta {a['beta']:.3f} r {a['r']:+.3f}")
json.dump(out, open(ROOT / "results/review9_teb_campaigns.json", "w", encoding="utf-8"), indent=1)
print("wrote results/review9_teb_campaigns.json")
