# -*- coding: utf-8 -*-
"""Review 10 (2026-12-10): carry the uncertainty of the perfect-model reference into the tests.

The data bound lambda_b = r^2(o, albedo) is itself estimated from the same 15-16 city clusters.
For every protocol experiment (TEB and CLM-Urban) and record set this script reports
  (1) P_joint: city-cluster bootstrap frequency of beta* >= r^2*(o, a) and of
      s_m*/s_o* >= sqrt(r^2*(o, a)), with r^2 recomputed inside the same draw
      (P_fixed, with lambda_b held fixed, is repeated for comparison);
  (2) the restricted wild cluster bootstrap (WCR) one-sided p of H0: beta = lambda at the data
      bound and at the central level of the explicit error budget (lambda_hat, Supplement S13).
Nothing in the frozen metric code is changed: metrics, clusters, seed and draw rule come from
r9common (city-cluster bootstrap) and a4_inference (WCR). Inputs: results/review9_teb_campaigns.json,
results/review9_clmu_campaigns.json, results/review9_a4_inference.json.
Writes results/review10_lambda_joint.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

R9 = Path(__file__).resolve().parents[1] / "review9_2026-11-30"
sys.path.insert(0, str(R9))
import r9common as C          # noqa: E402
import a4_inference as A      # noqa: E402

ROOT = C.ROOT
MPLS_ONE = "US-Minneapolis"
SETS = dict(C.VARIANTS)
SETS["all18_mpls_once"] = [s for s in C.SITES if s not in C.MPLS] + [MPLS_ONE]


def site_vals(per):
    v = dict(per)
    v[MPLS_ONE] = float(np.mean([per[s] for s in C.MPLS]))
    return v


OBS = site_vals(C.OBS)
ALB = site_vals(C.ALB)
CLUS = dict(C.CLUSTER)
CLUS[MPLS_ONE] = "Minneapolis"
A4 = json.load(open(ROOT / "results/review9_a4_inference.json", encoding="utf-8"))


_PICKS = {}


def picks(n_clusters, ndraw, seed):
    """Cluster picks of r9common.boot_block, one rng.choice call per draw (the same random stream)."""
    key = (n_clusters, ndraw, seed)
    if key not in _PICKS:
        rng = np.random.default_rng(seed)
        _PICKS[key] = np.array([rng.choice(n_clusters, size=n_clusters, replace=True) for _ in range(ndraw)])
    return _PICKS[key]


def wstats(W, x, y):
    """Sample mean-centred moments of x and y in every draw; W holds each record's multiplicity."""
    N = W.sum(1)
    mx = W @ x / N; my = W @ y / N
    dx = x[None, :] - mx[:, None]; dy = y[None, :] - my[:, None]
    vx = (W * dx * dx).sum(1) / (N - 1); vy = (W * dy * dy).sum(1) / (N - 1)
    cxy = (W * dx * dy).sum(1) / (N - 1)
    return vx, vy, cxy


def joint_boot(sites, model, ndraw=100_000, seed=C.SEED):
    """Same draws as r9common.boot_block (seed, cluster resampling, degenerate-draw rule), evaluated
    with record multiplicities instead of concatenated copies (identical statistics, vectorized)."""
    o = np.array([OBS[s] for s in sites]); a = np.array([ALB[s] for s in sites])
    m = np.array([model[s] for s in sites]); cl = np.array([CLUS[s] for s in sites])
    uc = sorted(set(cl.tolist()))
    lam_b = float(np.corrcoef(o, a)[0, 1] ** 2)
    P = picks(len(uc), ndraw, seed)                                  # ndraw x n_clusters
    member = np.array([[1.0 if cl[i] == u else 0.0 for i in range(len(sites))] for u in uc])
    counts = np.zeros((ndraw, len(uc)))
    np.add.at(counts, (np.arange(ndraw)[:, None], P), 1.0)
    W = counts @ member                                              # ndraw x n_records
    _, ogrp = np.unique(o, return_inverse=True)                      # degenerate rule: < 3 distinct o values
    G = np.zeros((len(sites), ogrp.max() + 1)); G[np.arange(len(sites)), ogrp] = 1.0
    keep = ((W @ G) > 0).sum(1) >= 3
    W = W[keep]
    vo, vm, com = wstats(W, o, m)
    va, _, coa = wstats(W, a, o)
    r = com / np.sqrt(vo * vm); q = np.sqrt(vm / vo)
    beta, sdr, lam = r * q, q, coa ** 2 / (va * vo)
    return {"n": len(sites), "n_clusters": len(uc), "draws_used": int(len(beta)),
            "lambda_bound": lam_b, "lambda_bound_ci95": C.ci(lam),
            "P_beta_ge_lam_fixed": float(np.mean(beta >= lam_b)),
            "P_beta_ge_lam_joint": float(np.mean(beta >= lam)),
            "P_sdr_ge_sqrt_lam_fixed": float(np.mean(sdr >= np.sqrt(lam_b))),
            "P_sdr_ge_sqrt_lam_joint": float(np.mean(sdr >= np.sqrt(lam)))}


def main():
    out = {"_meta": {"script": "analysis/review10_2026-12-10/lambda_joint_inference.py",
                     "bootstrap": "city-cluster, 100 000 draws, seed 20260916 (as r9common.boot_block)",
                     "wcr": "a4_inference.wcr_test: Webb six-point weights, CR1, 99 999 draws, one-sided H1 beta < lambda",
                     "lambda_central": "results/review9_a4_inference.json sets[*].lambda_budget.central.lambda_hat"}}
    for scheme, fn in (("TEB", "review9_teb_campaigns.json"), ("CLMU5", "review9_clmu_campaigns.json")):
        d = json.load(open(ROOT / "results" / fn, encoding="utf-8"))
        out[scheme] = {}
        for cfg, blk in d.items():
            if cfg.startswith("_") or "per_site_dtsa" not in blk or len(blk["per_site_dtsa"]) < 19:
                continue
            md = site_vals(blk["per_site_dtsa"])
            res = {}
            for vk, ss in SETS.items():
                jb = joint_boot(ss, md)
                o = np.array([OBS[s] for s in ss]); y = np.array([md[s] for s in ss])
                g = np.array([CLUS[s] for s in ss])
                lam_c = A4["sets"][vk]["lambda_budget"]["central"]["lambda_hat"]
                jb["beta"] = A.wcr_test(o, y, g, jb["lambda_bound"])["beta"]
                jb["wcr_p_lower_bound"] = A.wcr_test(o, y, g, jb["lambda_bound"])["p_lower"]
                jb["lambda_central"] = lam_c
                jb["wcr_p_lower_central"] = A.wcr_test(o, y, g, lam_c)["p_lower"] if lam_c > 0 else None
                res[vk] = jb
            out[scheme][cfg] = res
            r = res["core16"]
            print(f"{scheme:5s} {cfg:16s} core b {r['beta']:.3f} P fixed {r['P_beta_ge_lam_fixed']:.4f} "
                  f"joint {r['P_beta_ge_lam_joint']:.4f} | WCR bound {r['wcr_p_lower_bound']:.3f} "
                  f"central({r['lambda_central']:.2f}) {r['wcr_p_lower_central']:.3f} | "
                  f"17 joint {res['excl_mpls17']['P_beta_ge_lam_joint']:.3f} "
                  f"18 joint {res['all18_mpls_once']['P_beta_ge_lam_joint']:.3f} "
                  f"19 joint {res['all19']['P_beta_ge_lam_joint']:.3f}", flush=True)
    json.dump(out, open(ROOT / "results/review10_lambda_joint.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/review10_lambda_joint.json")


if __name__ == "__main__":
    main()
