# -*- coding: utf-8 -*-
"""Shared helpers for the review-9 analyses (2026-11-30).

Conventions are copied, not re-derived, from the frozen scripts:
  * TEB evaluation  = review5_constrained_experiments.teb_eval (row i -> corpus i+1,
    mask night & ~pre_spinup & finite(obs LWup, Tair, LWdown)).
  * CLM-Urban evaluation = clmu_post_v11.metrics (exact Tair-echo alignment).
  * Metrics and the city-cluster bootstrap = review5_scheme_ordering_paired
    (stats(), seed 20260916, resampling unit = city cluster, degenerate draws dropped).
Nothing here modifies the Category-D metric code; it imports or mirrors it.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
SCR = ROOT / "analysis/revalidation_2026-08/scripts"
SIG, EPS = 5.67e-8, 0.95
SEED = 20260916

_spec = importlib.util.spec_from_file_location("clmu_post_v11", SCR / "clmu_post_v11.py")
clmu_post_v11 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(clmu_post_v11)

STATS = json.load(open(ROOT / "results/paper_stats_v1.json", encoding="utf-8"))
PS = STATS["per_site"]
SITES = sorted(PS)
CLUSTER = {s: PS[s].get("cluster", s) for s in SITES}
OBS = {s: PS[s]["dtsa_std"] for s in SITES}
ALB = {s: PS[s]["albedo"] for s in SITES}
MPLS = ("US-Minneapolis1", "US-Minneapolis2")

VARIANTS = {
    "core16": [s for s in SITES if s not in MPLS and s != "PL-Lipowa"],
    "excl_mpls17": [s for s in SITES if s not in MPLS],
    "all19": list(SITES),
}


_CORPUS = {}


def corpus(site):
    """Corpus arrays for a site (cached; callers must not modify the arrays)."""
    if site in _CORPUS:
        return _CORPUS[site]
    ds = xr.open_dataset(ROOT / f"data/urban-plumber/corpus/{site}.nc")
    out = dict(night=ds["night_mask"].values.astype(bool),
               spin=ds["pre_spinup_flag"].values.astype(bool),
               olw=ds["obs_LWup"].values.astype(float),
               ta=ds["forcing_Tair"].values.astype(float),
               ld=ds["forcing_LWdown"].values.astype(float))
    ds.close()
    _CORPUS[site] = out
    return out


def teb_eval(model_lwup, site, tail=False, return_series=False):
    c = corpus(site)
    n = len(c["olw"])
    lw = np.asarray(model_lwup, float)
    if tail:
        lw = lw[-(n - 1):]
    if len(lw) < n - 1:
        return None
    m = (c["night"] & ~c["spin"] & np.isfinite(c["olw"]) & np.isfinite(c["ta"])
         & np.isfinite(c["ld"]))[1:n]
    model = lw[0:n - 1][m]
    obs = c["olw"][1:n][m]
    ld_ = c["ld"][1:n][m]
    ta_ = c["ta"][1:n][m]
    ts = ((model - (1 - EPS) * ld_) / (EPS * SIG)) ** 0.25
    out = {"bias_Wm2": float(np.mean(model - obs)), "dtsa_K": float(np.mean(ts - ta_)),
           "n": int(m.sum())}
    if return_series:
        out["mask_rows"] = m          # mask over model rows 0..n-2
    return out


def teb_dtsa_from_file(path, site):
    return teb_eval(np.loadtxt(path), site)


def clmu_eval(site, hist_path):
    return clmu_post_v11.metrics(site, str(hist_path))


def spearman(a, b):
    def rk(x):
        x = np.asarray(x, float); o = x.argsort(); r = np.empty(len(x)); r[o] = np.arange(len(x))
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        s = np.zeros(len(cnt)); np.add.at(s, inv, r); return (s / cnt)[inv]
    return float(np.corrcoef(rk(a), rk(b))[0, 1])


def stats(o, m):
    o = np.asarray(o, float); m = np.asarray(m, float)
    r = float(np.corrcoef(o, m)[0, 1])
    sdr = float(m.std(ddof=1) / o.std(ddof=1))
    return dict(r=r, rho=spearman(o, m), sd_ratio=sdr, beta=r * sdr,
                mbe=float(np.mean(m - o)))


def ci(v, lo=2.5, hi=97.5):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [float(np.percentile(v, lo)), float(np.percentile(v, hi))]


def boot_block(sites, model, ndraw=100_000, seed=SEED, lam=None):
    """Point metrics + city-cluster bootstrap (as review5_scheme_ordering_paired).
    model: dict site -> modelled record mean. lam: perfect-model reference(s)."""
    o = np.array([OBS[s] for s in sites]); m = np.array([model[s] for s in sites])
    cl = np.array([CLUSTER[s] for s in sites]); uc = sorted(set(cl.tolist()))
    idx = {u: np.where(cl == u)[0] for u in uc}
    pt = stats(o, m)
    rng = np.random.default_rng(seed)
    keys = ["r", "sd_ratio", "beta"]
    bt = {k: [] for k in keys}
    for _ in range(ndraw):
        pick = rng.choice(len(uc), size=len(uc), replace=True)
        ii = np.concatenate([idx[uc[p]] for p in pick])
        if len(np.unique(o[ii])) < 3:
            continue
        oo, mm = o[ii], m[ii]
        so, sm = oo.std(ddof=1), mm.std(ddof=1)
        rr = float(np.corrcoef(oo, mm)[0, 1])
        bt["r"].append(rr); bt["sd_ratio"].append(sm / so); bt["beta"].append(rr * sm / so)
    blk = {"n": len(sites), "n_clusters": len(uc), "draws_used": len(bt["r"]), **pt}
    for k in keys:
        blk[f"{k}_ci95"] = ci(bt[k])
    blk["P_r_le_0"] = float(np.mean(np.asarray(bt["r"]) <= 0))
    blk["P_beta_ge_1"] = float(np.mean(np.asarray(bt["beta"]) >= 1))
    if lam is not None:
        for name, L in lam.items():
            blk[f"P_beta_ge_{name}"] = float(np.mean(np.asarray(bt["beta"]) >= L))
            blk[f"P_sdr_ge_sqrt_{name}"] = float(np.mean(np.asarray(bt["sd_ratio"]) >= np.sqrt(L)))
    return blk


def lambda_bound(sites):
    """Data-derived lower bound of the perfect-model reference: r^2(o, albedo)."""
    o = np.array([OBS[s] for s in sites]); a = np.array([ALB[s] for s in sites])
    return float(np.corrcoef(o, a)[0, 1] ** 2)


def all_variants(model, ndraw=100_000):
    out = {}
    for vk, ss in VARIANTS.items():
        lam = {"lam_bound": lambda_bound(ss)}
        out[vk] = boot_block(ss, model, ndraw=ndraw, lam=lam)
        out[vk]["lambda_bound"] = lam["lam_bound"]
    return out
