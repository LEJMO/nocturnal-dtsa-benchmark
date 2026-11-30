# -*- coding: utf-8 -*-
"""A4: perfect-model reference from an explicit observation-error budget, inference against it,
Minneapolis counted once, and a few-cluster wild-cluster bootstrap test of the slope.

(1) Per-record random error budget of the observed record-mean offset (1 sigma, K):
    sampling   SE of the record mean from nightly means, inflated for lag-1 autocorrelation
               of consecutive nights: SE = sd/sqrt(n) * sqrt((1+rho)/(1-rho)).
    calib      pyrgeometer calibration as a fraction of the record's own mean nocturnal
               LW_up (multiplicative, as manufacturer and CIMO statements are given):
               low 1.5 W m-2 absolute (Philipona et al. 2001, field-calibrated, night),
               central 1 % of reading (CIMO night agreement within 2 % read as a 2-sigma
               bound), high 2 % of reading (CIMO figure read as 1 sigma).
    emis       record-to-record variation of the true bulk emissivity about 0.95:
               sigma_eps = 0.01 / 0.02 / 0.03, converted with each record's own
               d(offset)/d(eps) from the inversion.
    tair       air-temperature sensor: 0.1 / 0.2 / 0.3 K (assumption, stated as such).
    placement  optional: the Adderley et al. (2015) height-dependent placement scenario
               (per-record sigma already in the statistics package, capped at 11.2 W m-2).
    lambda_hat = 1 - mean_i(sigma_i^2) / s_o^2   (s_o^2 = sample variance of the record means).
(2) P(beta >= lambda) and P(s_m/s_o >= sqrt(lambda)) from the city-cluster bootstrap
    (100 000 draws, as review5_scheme_ordering_paired), for lambda = data bound r^2(o, albedo)
    and the budget estimates.
(3) 'all18': the two Minneapolis records (one shared radiometer) replaced by their mean.
(4) Wild-cluster restricted bootstrap (WCR; Webb six-point weights; CR1 standard errors) of
    H0: beta = lambda against H1: beta < lambda, and a 95 % interval by test inversion.
Writes results/review9_a4_inference.json.
"""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = C.ROOT
SIG, EPS = C.SIG, C.EPS
K_PER_WM2 = 1.0 / (4 * EPS * SIG * 285.0 ** 3)
OU = C.STATS["review5_additions"]["obs_uncertainty_v11"]
MEAN_LWUP = OU["literature_error_budget"]["multiplicative_to_additive"]["corpus_nocturnal_mean_LWup_Wm2"]["per_record"]
PLACE_K = OU["adderley_placement"]["per_record_sigma_K"]["capped_at_11p2"]


def record_series(site, eps=EPS):
    ds = xr.open_dataset(ROOT / f"data/urban-plumber/corpus/{site}.nc")
    t = pd.DatetimeIndex(ds["time"].values)
    night = ds["night_mask"].values.astype(bool); spin = ds["pre_spinup_flag"].values.astype(bool)
    olw = ds["obs_LWup"].values.astype(float); ta = ds["forcing_Tair"].values.astype(float)
    ld = ds["forcing_LWdown"].values.astype(float)
    ds.close()
    m = night & ~spin & np.isfinite(olw) & np.isfinite(ta) & np.isfinite(ld)
    ts = ((olw[m] - (1 - eps) * ld[m]) / (eps * SIG)) ** 0.25
    return t[m], ts - ta[m]


def sampling_se(site):
    t, d = record_series(site)
    key = (t - pd.Timedelta(hours=12)).normalize()
    nm = pd.Series(d).groupby(np.asarray(key)).mean()
    x = nm.values
    rho = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) > 3 else 0.0
    rho = max(0.0, min(rho, 0.95))
    se = float(x.std(ddof=1) / np.sqrt(len(x)) * np.sqrt((1 + rho) / (1 - rho)))
    return dict(n_nights=int(len(x)), sd_nightly=float(x.std(ddof=1)), rho1=rho, se_K=se,
                record_mean=float(d.mean()))


def d_offset_d_eps(site):
    _, a = record_series(site, 0.94); _, b = record_series(site, 0.96)
    return float((b.mean() - a.mean()) / 0.02)


LEVELS = {"low": dict(cal=("abs", 1.5), eps=0.01, tair=0.1),
          "central": dict(cal=("pct", 1.0), eps=0.02, tair=0.2),
          "high": dict(cal=("pct", 2.0), eps=0.03, tair=0.3)}


def budget_sigma(site, lev, comp, with_place):
    L = LEVELS[lev]
    kind, val = L["cal"]
    cal_K = (val if kind == "abs" else val / 100 * MEAN_LWUP[site]) * K_PER_WM2
    parts = dict(sampling=comp[site]["se_K"], calib=cal_K,
                 emis=abs(comp[site]["dTdeps"]) * L["eps"], tair=L["tair"])
    if with_place:
        parts["placement"] = PLACE_K[site]
    return parts, float(np.sqrt(sum(v * v for v in parts.values())))


def lambda_hat(sites, lev, comp, with_place, obs):
    o = np.array([obs[s] for s in sites])
    var_e = np.mean([budget_sigma(s, lev, comp, with_place)[1] ** 2 for s in sites])
    return float(1 - var_e / o.var(ddof=1)), float(var_e), float(o.var(ddof=1))


# ---------------------------------------------------------------- WCR bootstrap
WEBB = np.array([-np.sqrt(1.5), -1.0, -np.sqrt(0.5), np.sqrt(0.5), 1.0, np.sqrt(1.5)])


def cr1_slope(x, y, g):
    X = np.column_stack([np.ones_like(x), x])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    G = np.unique(g); N = len(y); k = 2
    meat = np.zeros((2, 2))
    for gg in G:
        s = X[g == gg].T @ u[g == gg]
        meat += np.outer(s, s)
    V = XtXi @ meat @ XtXi * (len(G) / (len(G) - 1)) * ((N - 1) / (N - k))
    return float(b[1]), float(np.sqrt(V[1, 1]))


def wcr_test(x, y, g, beta0, B=99_999, seed=C.SEED):
    """Vectorized WCR: restricted residuals under H0, Webb weights per cluster, CR1 t."""
    b, se = cr1_slope(x, y, g)
    t_obs = (b - beta0) / se
    X = np.column_stack([np.ones_like(x), x]); XtXi = np.linalg.inv(X.T @ X)
    a0 = float(np.mean(y - beta0 * x)); u0 = y - a0 - beta0 * x
    G = np.unique(g); gi = np.searchsorted(G, g); N = len(y)
    fac = (len(G) / (len(G) - 1)) * ((N - 1) / (N - 2))
    rng = np.random.default_rng(seed)
    W = WEBB[rng.integers(0, 6, size=(B, len(G)))]          # B x G
    Ys = (a0 + beta0 * x)[None, :] + W[:, gi] * u0[None, :]  # B x N
    Bs = Ys @ (X @ XtXi.T)                                   # B x 2 : OLS coefficients
    U = Ys - Bs @ X.T                                        # B x N residuals
    c = XtXi[1]
    V = np.zeros(B)
    for k in range(len(G)):
        idx = gi == k
        sg = U[:, idx] @ X[idx]                              # B x 2 cluster scores
        V += (sg @ c) ** 2
    tstar = (Bs[:, 1] - beta0) / np.sqrt(V * fac)
    return dict(beta=b, se_cr1=se, t=t_obs, p_lower=float((1 + np.sum(tstar <= t_obs)) / (B + 1)),
                p_two=float((1 + np.sum(np.abs(tstar) >= abs(t_obs))) / (B + 1)))


def wcr_ci(x, y, g, B=19_999):
    grid = np.round(np.arange(-0.6, 1.21, 0.01), 2)
    keep = [b0 for b0 in grid if wcr_test(x, y, g, b0, B=B)["p_two"] > 0.05]
    return [float(min(keep)), float(max(keep))] if keep else None


def main():
    comp = {}
    for s in C.SITES:
        comp[s] = sampling_se(s)
        comp[s]["dTdeps"] = d_offset_d_eps(s)
        assert abs(comp[s]["record_mean"] - C.OBS[s]) < 1e-6, s
    sets = dict(C.VARIANTS)
    obs = dict(C.OBS)
    # all18: Minneapolis pair -> one record (mean of the two)
    s18 = [s for s in C.SITES if s not in C.MPLS] + ["US-Minneapolis"]
    obs["US-Minneapolis"] = float(np.mean([C.OBS[s] for s in C.MPLS]))
    C.OBS["US-Minneapolis"] = obs["US-Minneapolis"]
    C.CLUSTER["US-Minneapolis"] = "Minneapolis"
    C.ALB["US-Minneapolis"] = float(np.mean([C.ALB[s] for s in C.MPLS]))
    comp["US-Minneapolis"] = {k: comp["US-Minneapolis1"][k] for k in comp["US-Minneapolis1"]}
    MEAN_LWUP["US-Minneapolis"] = MEAN_LWUP["US-Minneapolis1"]
    PLACE_K["US-Minneapolis"] = PLACE_K["US-Minneapolis1"]
    sets["all18_mpls_once"] = s18
    models = {"TEB": {s: C.PS[s]["teb_dtsa"] for s in C.SITES},
              "CLMU5": {s: C.PS[s]["clmu_dtsa"] for s in C.SITES}}
    for m in models.values():
        m["US-Minneapolis"] = float(np.mean([m[s] for s in C.MPLS]))
    out = {"_meta": {"script": "analysis/review9_2026-11-30/a4_inference.py",
                     "levels": {k: {"calib": v["cal"], "sigma_eps": v["eps"], "tair_K": v["tair"]}
                                for k, v in LEVELS.items()},
                     "K_per_Wm2": K_PER_WM2},
           "per_record_components": {}, "sets": {}}
    for s in C.SITES:
        out["per_record_components"][s] = {
            **comp[s], "calib_central_K": 0.01 * MEAN_LWUP[s] * K_PER_WM2,
            "placement_K": PLACE_K[s],
            "total_central_K": budget_sigma(s, "central", comp, False)[1],
            "total_central_with_placement_K": budget_sigma(s, "central", comp, True)[1]}
    for vk, ss in sets.items():
        o = np.array([obs[s] for s in ss]); a = np.array([C.ALB[s] for s in ss])
        lam_b = float(np.corrcoef(o, a)[0, 1] ** 2)
        lam = {"bound": lam_b}
        lh = {}
        for lev in LEVELS:
            for wp in (False, True):
                key = f"{lev}{'_place' if wp else ''}"
                L, ve, vo = lambda_hat(ss, lev, comp, wp, obs)
                lh[key] = dict(lambda_hat=L, var_e=ve, var_o=vo, admissible=bool(L >= lam_b))
                if not wp:
                    lam[f"budget_{lev}"] = L
        blk = {"n": len(ss), "s_o": float(o.std(ddof=1)), "lambda_bound": lam_b,
               "lambda_budget": lh, "max_var_e_allowed_by_bound": float((1 - lam_b) * o.var(ddof=1)),
               "models": {}}
        g = np.array([C.CLUSTER[s] for s in ss])
        for mn, md in models.items():
            mb = C.boot_block(ss, md, ndraw=100_000, lam={k: v for k, v in lam.items() if v > 0})
            x = o; y = np.array([md[s] for s in ss])
            tests = {}
            for name, L in lam.items():
                if L > 0:
                    tests[name] = {"lambda": L, **wcr_test(x, y, g, L)}
            mb["wcr_tests_H0_beta_eq_lambda"] = tests
            mb["wcr_ci95_beta"] = wcr_ci(x, y, g)
            blk["models"][mn] = mb
            print(f"[{vk:15s}] {mn:5s} beta {mb['beta']:.3f} pct-CI {np.round(mb['beta_ci95'],3)} "
                  f"WCR-CI {mb['wcr_ci95_beta']}  lam_b {lam_b:.3f} "
                  f"P(b>=lam_b) {mb['P_beta_ge_bound']:.4f} WCR p_lower {tests['bound']['p_lower']:.4f}")
        out["sets"][vk] = blk
        print(f"[{vk:15s}] s_o {blk['s_o']:.3f} lam_bound {lam_b:.3f} budgets " +
              " ".join(f"{k}={v['lambda_hat']:.3f}" for k, v in lh.items()))
    json.dump(out, open(ROOT / "results/review9_a4_inference.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/review9_a4_inference.json")


if __name__ == "__main__":
    main()
