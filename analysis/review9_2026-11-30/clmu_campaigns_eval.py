# -*- coding: utf-8 -*-
"""Evaluate the review-9 CLM-Urban campaigns with the frozen v11 alignment (clmu_post_v11.metrics).

Campaigns: r9precip (complete precipitation), r9lcz (LCZ materials), r9lczalb (LCZ + observed
albedo), r9best (LCZ + albedo + precipitation), r9cols (baseline re-run with a column tape;
its gridcell tape must reproduce the baseline), and r9p_* probes if present. Baseline, albedo
and spin-up values are read from the statistics package / v11 rebuild for reference.
Only records whose history file exists are evaluated; a campaign enters the cross-site
metrics only when all 19 records are present."""
import io, json, sys
from pathlib import Path
import numpy as np
import xarray as xr
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = C.ROOT
V11 = json.load(open(ROOT / "results/clmu_v11_rebuild.json", encoding="utf-8"))
CAMPS = ["r9precip", "r9lcz", "r9lczalb", "r9best", "r9cols",
         "r9p_TK_half", "r9p_TK_double", "r9p_CV_half", "r9p_CV_double", "r9p_EMIS_low"]


def grid_file(camp, s):
    d = ROOT / f"external/clmu_{camp}"
    single = d / f"{s}_{camp}.nc"
    if single.exists():
        return single
    for t in sorted(d.glob(f"{s}_{camp}_t*.nc")):
        ds = xr.open_dataset(t)
        is_cols = "column" in ds["FIRE"].dims
        ds.close()
        if not is_cols:
            return t
    return None


def main():
    out = {"_meta": {"script": "analysis/review9_2026-11-30/clmu_campaigns_eval.py",
                     "evaluation": "clmu_post_v11.metrics (exact Tair-echo alignment)"}}
    base = {s: C.PS[s]["clmu_dtsa"] for s in C.SITES}
    out["baseline"] = {"per_site_dtsa": base, "metrics": C.all_variants(base)}
    alb = {s: V11["campaigns"]["albedo"][s]["dTsa_model"] for s in C.SITES}
    out["albedo"] = {"per_site_dtsa": alb, "source": "results/clmu_v11_rebuild.json campaigns.albedo",
                     "metrics": C.all_variants(alb)}
    for camp in CAMPS:
        per, bias, miss = {}, {}, []
        for s in C.SITES:
            f = grid_file(camp, s)
            if f is None:
                miss.append(s); continue
            r = C.clmu_eval(s, f)
            per[s], bias[s] = r["dTsa_model"], r["lwup_bias"]
        if not per:
            continue
        blk = {"n_present": len(per), "missing": miss, "per_site_dtsa": per, "per_site_lwup_bias": bias}
        d = np.array([per[s] - base[s] for s in per])
        blk["delta_vs_baseline"] = {"min": float(d.min()), "max": float(d.max()), "mean": float(d.mean())}
        if camp == "r9cols":
            blk["baseline_reproduction_maxabs_K"] = float(np.max(np.abs(d)))
        if not miss:
            blk["metrics"] = C.all_variants(per)
            c = blk["metrics"]["core16"]
            print(f"{camp:14s} d {d.min():+.2f}..{d.max():+.2f} | core sdr {c['sd_ratio']:.3f} r {c['r']:+.3f} "
                  f"beta {c['beta']:.3f} CI {np.round(c['beta_ci95'], 3)} P(b>=lam) {c['P_beta_ge_lam_bound']:.3f} mbe {c['mbe']:+.2f}")
        else:
            print(f"{camp:14s} {len(per)}/19 present; missing {miss}")
        out[camp] = blk
    json.dump(out, open(ROOT / "results/review9_clmu_campaigns.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/review9_clmu_campaigns.json")


if __name__ == "__main__":
    main()
