# -*- coding: utf-8 -*-
"""A6: radiometer-view reconstruction of modelled LW_up (review 9, 2026-11-30).

A downward-facing hemispheric (cosine-response) pyrgeometer at height z above an infinitely
long 2-D street-canyon array (each scheme's own geometry: building height H, canyon width W,
roof width R with R/(R+W) = roof plan fraction) sees the plane z = H as alternating roof and
canyon-opening strips. With u = sin(phi) (phi = cross-canyon nadir angle) the cosine-weighted
view fraction of a strip is half its extent in u (Reifsnyder 1967; Schmid et al. 1991; the
2-D reduction of the contour-integral view factor of Soux et al. 2004). The roof share of
the view w(x0, z) depends on the horizontal sensor position x0; its average over x0 equals
the plan fraction at every height, so the tile flux a scheme writes is the position-averaged
radiometer reading, and the departure of any one position is a view-composition error.

Each scheme's nocturnal LW_up is split into a roof part and a canyon-top part:
  TEB:       L_roof = eps_roof sigma T_ROOF1^4 + (1 - eps_roof) LW_dn;
             L_can  = (LWU - f_bld L_roof) / (1 - f_bld)      (garden and road inside the canyon)
  CLM-Urban: column-level FIRE of the roof column and of the canyon columns (COLS tape of the
             baseline re-run, which reproduces the gridcell output).
The radiometer-equivalent flux at position x0 is L(x0) = w L_roof + (1 - w) L_can, inverted with
Eq. (1) like every other flux. Treating the canyon opening as a uniform emitter neglects the
angular structure inside the canyon (directional anisotropy < 1 K at night, Adderley et al. 2015).
Records whose radiometer is at or below roof level (the Minneapolis pair, 2 m) are not computed.
Writes results/review9_a6_view.json.
"""
import io, json, sys
from itertools import product
from pathlib import Path
import numpy as np
import xarray as xr
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = C.ROOT
SIG, EPS = C.SIG, C.EPS
OU = C.STATS["review5_additions"]["obs_uncertainty_v11"]
ZR_OVER_H = OU["adderley_placement"]["z_rad_over_H"]
BSTAR = 0.97
SURF_EM_ROOF = 0.9          # EM_ROOF of the medium-density class in the default surface dataset
SIG_EXACT = 5.67e-8         # CLM's Stefan-Boltzmann constant (SHR_CONST_STEBOL)
U = (np.arange(40000) + 0.5) / 40000 * 2 - 1          # u = sin(phi), midpoint grid
NX = 200
HEIGHTS = [1.5, 2.0, 3.0, 4.0, 6.0, 8.0]              # z/H sweep


def sitedata(site):
    import csv
    vals = {}
    for row in csv.DictReader(open(ROOT / f"data/urban-plumber/FullCollection/{site}/{site}_sitedata_v1.csv",
                                   encoding="utf-8")):
        try:
            vals[row["parameter"]] = float(row["value"])
        except Exception:
            pass
    return vals


def roof_view(R, W, d, x0):
    """Cosine-weighted roof share of the view at height d above roof level, position x0."""
    P = R + W
    x = x0 + d * U / np.sqrt(1 - U * U)
    return float(np.mean(np.mod(x, P) < R))


def teb_parts(site):
    import re
    nml = (ROOT / f"external/teb_runs/{site}/input.nml").read_text()
    g = lambda k: float(re.search(rf"^\s*{k}\s*=\s*([-+.\deE]+)", nml, flags=re.M).group(1))
    fb, H, woh, er = g("ZBLD"), g("ZBLD_HEIGHT"), g("ZWALL_O_HOR"), g("ZEMIS_ROOF")
    o = ROOT / f"external/teb_runs/{site}/output"
    lwu = np.loadtxt(o / "LWU_base.txt"); lwd = np.loadtxt(o / "LWD.txt"); tr = np.loadtxt(o / "T_ROOF1.txt")
    Lr = er * SIG * tr ** 4 + (1 - er) * lwd
    Lc = (lwu - fb * Lr) / (1 - fb)
    hw = 0.5 * woh / (1 - fb)
    W = H / hw; R = W * fb / (1 - fb)
    return dict(lwu=lwu, Lr=Lr, Lc=Lc, fb=fb, H=H, R=R, W=W, hw=hw)


def teb_offset(site, L):
    return C.teb_eval(L, site)["dtsa_K"]


def clmu_parts(site):
    tapes = sorted((ROOT / "external/clmu_r9cols").glob(f"{site}_r9cols_t*.nc"))
    cols = grid = None
    for t in tapes:
        ds = xr.open_dataset(t)
        if "column" in ds["FIRE"].dims:
            cols = t
        else:
            grid = t
        ds.close()
    if cols is None:
        return None
    ds = xr.open_dataset(cols)
    ity = ds["cols1d_itype_col"].values; wt = ds["cols1d_wtgcell"].values
    fire = ds["FIRE"].values                     # time x column
    tg = ds["TG"].values
    flds_c = ds["FLDS"].values
    ds.close()
    gd = xr.open_dataset(grid)
    fire_g = np.asarray(gd["FIRE"].values).reshape(-1)
    gd.close()
    assert len(fire_g) == fire.shape[0]
    roof = np.where(ity == 71)[0][0]
    # The column FIRE of the wall and road columns is not per unit canyon plan area (their
    # weighted sum does not reproduce the gridcell FIRE), so only the roof column is used: it is
    # per unit roof area. The canyon-top flux is the residual of the gridcell flux, as for TEB.
    Lr = fire[:, roof]
    fb = float(wt[roof] / wt[ity > 70].sum())
    Lc = (fire_g - fb * Lr) / (1 - fb)
    em = SURF_EM_ROOF
    fl = flds_c[:, roof] if flds_c.ndim == 2 else flds_c
    chk = Lr - (em * SIG_EXACT * tg[:, roof] ** 4 + (1 - em) * fl)
    sd = sitedata(site)
    H = sd["building_mean_height"]; hw = sd["canyon_height_width_ratio"]
    W = H / hw; R = W * fb / (1 - fb)
    return dict(Lr=Lr, Lc=Lc, fb=fb, H=H, R=R, W=W, hw=hw, cols=cols, grid=grid,
                roof_fire_vs_emission_median_abs=float(np.nanmedian(np.abs(chk))))


_ALIGN = {}


def clmu_offset(site, L, gridfile):
    """dTsa of a CLM-Urban flux series L (gridcell time axis of the GRID tape), with exactly the
    window, alignment and mask of clmu_post_v11.metrics (checked against it for the tile flux)."""
    if site not in _ALIGN:
        h = xr.open_dataset(gridfile)
        flds = np.asarray(h["FLDS"].values).reshape(-1)
        tair_m = np.asarray(h["Tair"].values).reshape(-1) if "Tair" in h else np.asarray(h["TBOT"].values).reshape(-1)
        h.close()
        c = C.clmu_post_v11.corpus(site)
        n = len(c["olw"])
        off, m, _ = C.clmu_post_v11.align(tair_m, c["ta"], n)
        _ALIGN[site] = (off, m, flds[off:off + m], (c["night"] & ~c["presp"])[:m], c["ta"][:m])
    off, m, ld, msk, ta = _ALIGN[site]
    lw = np.asarray(L, float).reshape(-1)[off:off + m]
    okd = msk & np.isfinite(lw) & np.isfinite(ld) & np.isfinite(ta)
    ts = ((lw[okd] - (1 - EPS) * ld[okd]) / (EPS * SIG)) ** 0.25
    return float(np.mean(ts - ta[okd]))


def quick_beta(o, m):
    om = o - o.mean(); mm = m - m.mean()
    return float((om @ mm) / (om @ om))


def analyse(site, parts, offset_fn, zr):
    H, R, W, fb = parts["H"], parts["R"], parts["W"], parts["fb"]
    d = zr - H
    out = dict(H=H, R=R, W=W, hw=parts["hw"], f_roof=fb, z_rad=zr, z_over_H=zr / H)
    if d <= 0:
        out["status"] = "sensor at or below roof level: not computed"
        return out
    x0 = (np.arange(NX) + 0.5) / NX * (R + W)
    w = np.array([roof_view(R, W, d, x) for x in x0])
    off_tile = offset_fn(parts["Lr"] * fb + parts["Lc"] * (1 - fb))
    off_roof = offset_fn(parts["Lr"]); off_can = offset_fn(parts["Lc"])
    # offsets are monotone in w; evaluate on a w-grid and interpolate (exact at the grid)
    wg = np.linspace(0, 1, 21)
    og = np.array([offset_fn(parts["Lr"] * a + parts["Lc"] * (1 - a)) for a in wg])
    dlt = np.interp(w, wg, og) - off_tile
    out.update(status="ok", offset_tile=off_tile, offset_roof_only=off_roof, offset_canyon_only=off_can,
               roof_minus_canyon_K=off_roof - off_can,
               w_min=float(w.min()), w_max=float(w.max()), w_mean=float(w.mean()),
               delta_min_K=float(dlt.min()), delta_max_K=float(dlt.max()),
               delta_rms_K=float(np.sqrt(np.mean(dlt ** 2))),
               dw_needed_for_Bstar=float(BSTAR / abs(off_roof - off_can)) if off_roof != off_can else None)
    sweep = {}
    for zh in HEIGHTS:
        dd = zh * H - H
        ww = np.array([roof_view(R, W, dd, x) for x in x0])
        dd_ = np.interp(ww, wg, og) - off_tile
        sweep[f"{zh:g}"] = dict(w_min=float(ww.min()), w_max=float(ww.max()),
                                delta_rms_K=float(np.sqrt(np.mean(dd_ ** 2))),
                                delta_min_K=float(dd_.min()), delta_max_K=float(dd_.max()))
    out["height_sweep"] = sweep
    out["_dlt"] = dlt.tolist()
    return out


def cross_site(per, model_key):
    res = {}
    for vk, ss in C.VARIANTS.items():
        ok = [s for s in ss if per[s].get("status") == "ok"]
        base = {s: C.PS[s][model_key] for s in ss}
        o = np.array([C.OBS[s] for s in ss])
        m0 = np.array([base[s] for s in ss])
        st0 = C.stats(o, m0)
        idx = [ss.index(s) for s in ok]
        rng = np.random.default_rng(C.SEED)
        draws = []
        for _ in range(20000):
            m = m0.copy()
            for i, s in zip(idx, ok):
                m[i] += per[s]["_dlt"][rng.integers(0, NX)]
            draws.append(quick_beta(o, m))
        draws = np.array(draws)
        # adversarial: each record at its minimum or maximum view error, exhaustive
        lo = np.array([per[s]["delta_min_K"] for s in ok]); hi = np.array([per[s]["delta_max_K"] for s in ok])
        best = -np.inf; worst = np.inf
        for bits in product((0, 1), repeat=len(ok)):
            m = m0.copy()
            b = np.array(bits)
            m[idx] += np.where(b == 1, hi, lo)
            beta = quick_beta(o, m)
            best = max(best, beta); worst = min(worst, beta)
        res[vk] = dict(n=len(ss), n_view_computed=len(ok), beta_tile=st0["beta"], r_tile=st0["r"],
                       sdr_tile=st0["sd_ratio"], beta_random_position_ci95=C.ci(draws),
                       beta_random_position_median=float(np.median(draws)),
                       beta_adversarial_max=float(best), beta_adversarial_min=float(worst),
                       lambda_bound=C.lambda_bound(ss))
    return res


def main():
    out = {"_meta": {"script": "analysis/review9_2026-11-30/a6_view_reconstruction.py", "Bstar_K": BSTAR,
                     "positions": NX, "u_grid": len(U), "heights_z_over_H": HEIGHTS}}
    sd_all = {s: sitedata(s) for s in C.SITES}
    for model in ("TEB", "CLMU5"):
        per = {}
        for s in C.SITES:
            zr = ZR_OVER_H[s] * sd_all[s]["building_mean_height"]
            if model == "TEB":
                p = teb_parts(s)
                per[s] = analyse(s, p, lambda L, s=s: teb_offset(s, L), zr)
                per[s]["tile_reproduces_eval"] = abs(per[s].get("offset_tile", C.PS[s]["teb_dtsa"]) - C.PS[s]["teb_dtsa"]) < 1e-6 if per[s]["status"] == "ok" else None
            else:
                p = clmu_parts(s)
                if p is None:
                    per[s] = {"status": "COLS output missing"}; continue
                per[s] = analyse(s, p, lambda L, s=s, g=p["grid"]: clmu_offset(s, L, g), zr)
                if per[s]["status"] == "ok":
                    ref = C.clmu_eval(s, p["grid"])["dTsa_model"]
                    per[s]["tile_vs_grid_tape_K"] = per[s]["offset_tile"] - ref
                    per[s]["grid_tape_vs_baseline_K"] = ref - C.PS[s]["clmu_dtsa"]
                per[s]["roof_fire_vs_emission_median_abs_Wm2"] = p["roof_fire_vs_emission_median_abs"]
            q = per[s]
            if q["status"] == "ok":
                print(f"{model:5s} {s:17s} z/H {q['z_over_H']:.2f} w {q['w_min']:.3f}-{q['w_max']:.3f} (f {q['f_roof']:.3f}) "
                      f"roof-can {q['roof_minus_canyon_K']:+.2f} K  delta {q['delta_min_K']:+.3f}..{q['delta_max_K']:+.3f} rms {q['delta_rms_K']:.3f} K")
            else:
                print(f"{model:5s} {s:17s} {q['status']}")
        if all(per[s].get("status") in ("ok", "sensor at or below roof level: not computed") for s in C.SITES):
            out[model] = {"per_record": per, "cross_site": cross_site(per, "teb_dtsa" if model == "TEB" else "clmu_dtsa")}
            for vk, b in out[model]["cross_site"].items():
                print(f"  [{vk}] beta tile {b['beta_tile']:.3f} random-position CI {np.round(b['beta_random_position_ci95'],3)} "
                      f"adversarial {b['beta_adversarial_min']:.3f}..{b['beta_adversarial_max']:.3f} (lambda {b['lambda_bound']:.3f})")
        else:
            out[model] = {"per_record": per, "cross_site": None}
    for m in ("TEB", "CLMU5"):
        for s, q in out[m]["per_record"].items():
            q.pop("_dlt", None)
    json.dump(out, open(ROOT / "results/review9_a6_view.json", "w", encoding="utf-8"), indent=1)
    print("wrote results/review9_a6_view.json")


if __name__ == "__main__":
    main()
