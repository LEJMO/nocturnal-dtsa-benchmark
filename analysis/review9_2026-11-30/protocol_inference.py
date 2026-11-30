# -*- coding: utf-8 -*-
"""Restricted wild cluster bootstrap (WCR) of beta = lambda_bound for every protocol experiment
(TEB and CLM-Urban), in the core, 17, 18 (Minneapolis once) and 19-record sets.
Inputs: results/review9_teb_campaigns.json, results/review9_clmu_campaigns.json (per-site dTsa).
Uses the WCR implementation of a4_inference.py. Writes results/review9_protocol_inference.json."""
import io, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
import a4_inference as A
# stdout is already wrapped by a4_inference on import
ROOT = C.ROOT
SETS = dict(C.VARIANTS)
SETS["all18_mpls_once"] = [s for s in C.SITES if s not in C.MPLS] + ["US-Minneapolis"]


def site_vals(per):
    v = dict(per)
    v["US-Minneapolis"] = float(np.mean([per[s] for s in C.MPLS]))
    return v


def main():
    obs = site_vals(C.OBS)
    alb = site_vals(C.ALB)
    clus = dict(C.CLUSTER); clus["US-Minneapolis"] = "Minneapolis"
    out = {"_meta": {"script": "analysis/review9_2026-11-30/protocol_inference.py",
                     "test": "WCR, six-point weights, CR1 SEs, 99 999 draws, H0 beta = r^2(o, albedo)"}}
    for scheme, fn in (("TEB", "review9_teb_campaigns.json"), ("CLMU5", "review9_clmu_campaigns.json")):
        p = ROOT / "results" / fn
        if not p.exists():
            continue
        d = json.load(open(p, encoding="utf-8"))
        out[scheme] = {}
        for cfg, blk in d.items():
            if cfg.startswith("_") or "per_site_dtsa" not in blk or len(blk["per_site_dtsa"]) < 19:
                continue
            md = site_vals(blk["per_site_dtsa"])
            res = {}
            for vk, ss in SETS.items():
                o = np.array([obs[s] for s in ss]); a = np.array([alb[s] for s in ss])
                y = np.array([md[s] for s in ss]); g = np.array([clus[s] for s in ss])
                lam = float(np.corrcoef(o, a)[0, 1] ** 2)
                t = A.wcr_test(o, y, g, lam)
                res[vk] = {"lambda_bound": lam, "beta": t["beta"], "wcr_p_lower": t["p_lower"],
                           "wcr_ci95": A.wcr_ci(o, y, g)}
            out[scheme][cfg] = res
            r = res["core16"]
            print(f"{scheme:5s} {cfg:16s} core beta {r['beta']:.3f} WCR p {r['wcr_p_lower']:.3f} CI {r['wcr_ci95']} | "
                  f"all19 p {res['all19']['wcr_p_lower']:.3f} | all18 p {res['all18_mpls_once']['wcr_p_lower']:.3f}")
    json.dump(out, open(ROOT / "results/review9_protocol_inference.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/review9_protocol_inference.json")


if __name__ == "__main__":
    main()
