"""Review-9 modifications of a freshly built CLM-Urban single-point input (run in the WSL venv).

Usage: clmu_mod_r9.py <SITE> <input_dir> <spec>
<spec> is a '+'-joined list of tokens, applied to the medium-density urban class (UT=2, the
only populated class) of <input_dir>/surfdata.nc, or to <input_dir>/forcing.nc:
  lcz       facet materials of the site's dominant LCZ (Sun et al. 2025, Table A3):
            THICK_ROOF, THICK_WALL, NLEV_IMPROAD (Table A3), EM_ROOF/WALL/IMPROAD/PERROAD,
            TK_ROOF/TK_WALL (all 10 layers), CV_ROOF/CV_WALL (all 10 layers),
            TK_IMPROAD/CV_IMPROAD (first NLEV_IMPROAD layers; deeper layers stay 0 = soil).
            Geometry and albedo are NOT changed (as in Sun et al.'s CESM_LCZ runs).
  alb       all eight urban albedo fields = observed midday albedo (as campaign A).
  precip    forcing Prectmms = metforcing Rainf + Snowf aligned to the corpus axis
            (hourly-native records forward-filled), same prepend/pad as clmu_build.py.
  TK_half, TK_double, CV_half, CV_double   TK_/CV_{ROOF,WALL,IMPROAD}[:, UT] x0.5 / x2
  EMIS_low  EM_{ROOF,WALL,IMPROAD,PERROAD}[UT] - 0.03
Edits are made in place with netCDF4 (all other variables untouched) and read back.
A JSON log of every changed value is written to <input_dir>/r9_mod.json."""
import json
import sys

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr

ROOT = str(__import__("pathlib").Path(__file__).resolve().parents[2])
R9 = f"{ROOT}/analysis/review9_2026-11-30"
FULL = f"{ROOT}/data/urban-plumber/FullCollection"
UT = 2

site, indir, spec = sys.argv[1:4]
tokens = spec.split("+")
log = {"site": site, "spec": spec, "surf": {}, "forcing": {}}
stats = json.load(open(f"{ROOT}/results/paper_stats_v1.json", encoding="utf-8"))
lczp = json.load(open(f"{R9}/lcz_params_sun2025.json", encoding="utf-8"))


def setv(nc, name, idx, new):
    v = nc.variables[name]
    old = np.array(v[idx], dtype=float)
    v[idx] = np.asarray(new, dtype=v.dtype) if np.ndim(new) else np.array(new).astype(v.dtype)
    log["surf"].setdefault(name, []).append({"idx": str(idx), "old": np.round(old, 6).tolist(),
                                             "new": np.round(np.array(v[idx], float), 6).tolist()})


surf_tokens = [t for t in tokens if t != "precip"]
if surf_tokens:
    nc = netCDF4.Dataset(f"{indir}/surfdata.nc", "r+")
    for t in surf_tokens:
        if t == "lcz":
            k = lczp["sites"][site]["dominant_lcz"] - 1
            T = lczp["table"]
            nlev = int(T["NLEV_IMPROAD_tableA3"][k])
            log["lcz"] = {"dominant_lcz": k + 1, "nlev_improad": nlev}
            setv(nc, "THICK_ROOF", (UT, 0, 0), T["THICK_ROOF"][k])
            setv(nc, "THICK_WALL", (UT, 0, 0), T["THICK_WALL"][k])
            setv(nc, "NLEV_IMPROAD", (UT, 0, 0), nlev)
            for f in ("ROOF", "WALL", "IMPROAD", "PERROAD"):
                setv(nc, f"EM_{f}", (UT, 0, 0), T[f"EM_{f}"][k])
            nl = nc.variables["TK_ROOF"].shape[0]
            setv(nc, "TK_ROOF", (slice(None), UT, 0, 0), np.full(nl, T["TK_ROOF"][k]))
            setv(nc, "TK_WALL", (slice(None), UT, 0, 0), np.full(nl, T["TK_WALL"][k]))
            setv(nc, "CV_ROOF", (slice(None), UT, 0, 0), np.full(nl, T["CV_ROOF_MJ"][k] * 1e6))
            setv(nc, "CV_WALL", (slice(None), UT, 0, 0), np.full(nl, T["CV_WALL_MJ"][k] * 1e6))
            tki = np.zeros(nl); tki[:nlev] = T["TK_IMPROAD"][k]
            cvi = np.zeros(nl); cvi[:nlev] = T["CV_IMPROAD_MJ"][k] * 1e6
            setv(nc, "TK_IMPROAD", (slice(None), UT, 0, 0), tki)
            setv(nc, "CV_IMPROAD", (slice(None), UT, 0, 0), cvi)
        elif t == "alb":
            a = float(stats["per_site"][site]["albedo"])
            for v in ("ALB_ROOF_DIR", "ALB_ROOF_DIF", "ALB_IMPROAD_DIR", "ALB_IMPROAD_DIF",
                      "ALB_PERROAD_DIR", "ALB_PERROAD_DIF", "ALB_WALL_DIR", "ALB_WALL_DIF"):
                setv(nc, v, (slice(None), UT, 0, 0), np.full(nc.variables[v].shape[0], a))
        elif t in ("TK_half", "TK_double", "CV_half", "CV_double"):
            fac = 0.5 if t.endswith("half") else 2.0
            for f in ("ROOF", "WALL", "IMPROAD"):
                v = f"{t[:2]}_{f}"
                setv(nc, v, (slice(None), UT, 0, 0), np.array(nc.variables[v][:, UT, 0, 0], float) * fac)
        elif t == "EMIS_low":
            for f in ("ROOF", "WALL", "IMPROAD", "PERROAD"):
                v = f"EM_{f}"
                setv(nc, v, (UT, 0, 0), float(nc.variables[v][UT, 0, 0]) - 0.03)
        else:
            raise SystemExit(f"unknown token {t}")
    nc.close()

if "precip" in tokens:
    meta = np.load(f"{indir}/meta.npz")
    t = pd.DatetimeIndex(meta["time"])
    params = json.load(open(f"{indir}/run_params.json"))
    nsp = int(params["n_spin"])
    mf = xr.open_dataset(f"{FULL}/{site}/timeseries/{site}_metforcing_v1.nc").squeeze(drop=True)
    mt = pd.DatetimeIndex(mf["time"].values)
    native = int(np.median(np.diff(mt.values).astype("timedelta64[s]").astype(int)))
    pr = {}
    for v in ("Rainf", "Snowf"):
        ser = pd.Series(np.asarray(mf[v].values, float), index=mt)
        if native != 1800:
            ser = ser.reindex(ser.index.union(t)).ffill()
        pr[v] = np.clip(np.nan_to_num(ser.reindex(t).values, nan=0.0), 0.0, None)
    mf.close()
    p = pr["Rainf"] + pr["Snowf"]
    full = np.concatenate([p[:nsp], p, p[-96:]])
    nc = netCDF4.Dataset(f"{indir}/forcing.nc", "r+")
    var = nc.variables["Prectmms"]
    assert var.shape[0] == len(full), (var.shape, len(full))
    old = np.array(var[:], float).reshape(-1)
    var[:] = full.reshape(var.shape)
    nc.close()
    yr = len(t) * 1800 / (365.25 * 86400)
    log["forcing"] = {"native_step_s": native, "n_spin": nsp,
                      "old_mm_per_yr_record": float(old[nsp:nsp + len(t)].sum() * 1800 / yr),
                      "new_mm_per_yr_record": float(p.sum() * 1800 / yr),
                      "snow_mm_per_yr": float(pr["Snowf"].sum() * 1800 / yr)}

json.dump(log, open(f"{indir}/r9_mod.json", "w"), indent=1)
print(json.dumps({k: v for k, v in log.items() if k != "surf"}), "changed:", sorted(log["surf"]))
