"""G1 run harness: build site df_state from supy sample defaults, set ONLY the
pre-registered site-specific inputs, run, extract prognostic-surface LWup + QH,
evaluate nocturnal bias vs corpus obs with frozen night mask.
"""
from __future__ import annotations
import warnings, logging, sys
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)
import supy
from g1_pipeline import (build_forcing, add_spinup, read_sitedata,
                         land_cover_fractions, SURF)

SIG = 5.67e-8
EPS_RECON = 0.95  # frozen K-equivalent emissivity (pre-registration)
UTC_OFFSET = {'KR-Ochang': 9.0, 'US-Minneapolis1': -6.0, 'US-Minneapolis2': -6.0,
              'US-WestPhoenix': -7.0, 'PL-Lipowa': 1.0, 'FR-Capitole': 1.0}

_SAMPLE = None
def sample_state():
    global _SAMPLE
    if _SAMPLE is None:
        _SAMPLE, _ = supy.load_sample_data()
    return _SAMPLE.copy()


def build_state(site, netradiationmethod=3, storageheatmethod=1, qf_off=True):
    sd = read_sitedata(site)
    lc = land_cover_fractions(sd)
    st = sample_state()
    # --- site-specific ONLY ---
    st['lat'] = sd['latitude']
    st['lng'] = sd['longitude']
    st['alt'] = sd['ground_height']
    st['z'] = sd['measurement_height_above_ground']
    # Corpus forcing timestamps are UTC (verified: SWdown peak aligns to local
    # noon only after applying local_utc_offset). SUEWS timezone = timezone of
    # the forcing data = 0 (UTC); solar position derived from lat/lng. Uniform.
    st['timezone'] = 0.0
    sfr = np.array([lc[s] for s in SURF], float)
    for i in range(7):
        st[('sfr_surf', f'({i},)')] = sfr[i]
    st['bldgh'] = sd['building_mean_height']
    st['dectreeh'] = sd['tree_mean_height']
    st['evetreeh'] = sd['tree_mean_height']
    # --- model physics (identical across sites) ---
    st['netradiationmethod'] = netradiationmethod
    st['storageheatmethod'] = storageheatmethod
    if qf_off:
        st['emissionsmethod'] = 0  # QF taken from forcing (we set qf=0) -> QF off
    return st, sfr, lc, sd


def run_site(site, netradiationmethod=3, storageheatmethod=1, qf_off=True,
             use_spinup=True):
    df, meta = build_forcing(site)
    if qf_off:
        df['qf'] = 0.0
    if use_spinup:
        full, nsp = add_spinup(df)
    else:
        full, nsp = df, 0
    st, sfr, lc, sd = build_state(site, netradiationmethod, storageheatmethod, qf_off)
    out, final = supy.run_supy(full, st, check_input=False)
    g = out['SUEWS']
    # drop spin-up rows -> align to obs period (obs = last meta['n'] rows)
    g = g.iloc[nsp:]
    assert len(g) == meta['n'], f"len mismatch {len(g)} vs {meta['n']}"
    return g, meta, sfr, lc, sd, full, nsp


def area_weighted_facet_Ts(g, sfr):
    cols = ['Ts_Paved','Ts_Bldgs','Ts_EveTr','Ts_DecTr','Ts_Grass','Ts_BSoil','Ts_Water']
    M = np.vstack([g[c].values for c in cols]).T  # (n,7)
    w = sfr / sfr.sum()
    # ignore facets with zero fraction (their Ts may be nan)
    Tw = np.zeros(M.shape[0]); wsum = np.zeros(M.shape[0])
    for j in range(7):
        if w[j] > 0:
            col = M[:, j]
            good = np.isfinite(col)
            Tw[good] += w[j]*col[good]; wsum[good] += w[j]
    return np.where(wsum>0, Tw/np.where(wsum==0,1,wsum), np.nan)


def evaluate(site, g, meta, sfr, tsurf_source='bulk'):
    """Return dict with nocturnal bias (recon LWup and packaged Lup), Tsurf-Tair, QH."""
    night = meta['night']; presp = meta['presp']
    obs_LWup = meta['obs_LWup']; obs_Qh = meta['obs_Qh']
    nmask = night & (~presp)
    Tair_C = np.asarray(g['Tair'].values) if 'Tair' in g else None
    # forcing Tair (C) is in g via output? use meta not present; reload from forcing
    # We'll pass Tair separately; here reconstruct via g['Tsurf'] and ldown from meta
    return None


if __name__ == '__main__':
    site = sys.argv[1] if len(sys.argv) > 1 else 'KR-Ochang'
    nr = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    sh = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    df, meta = build_forcing(site)
    Tair_C = df['Tair'].values; Ldown = df['ldown'].values
    try:
        g, meta, sfr, lc, sd, full, nsp = run_site(site, nr, sh)
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f'RUN FAILED nr={nr} sh={sh}: {repr(e)[:200]}'); sys.exit(1)
    nmask = meta['night'] & (~meta['presp'])
    Tsurf = g['Tsurf'].values
    Lup_pkg = g['Lup'].values
    Ts_fac = area_weighted_facet_Ts(g, sfr)
    TsK = Tsurf + 273.15
    Lup_recon_bulk = EPS_RECON*SIG*TsK**4 + (1-EPS_RECON)*Ldown
    Lup_recon_fac = EPS_RECON*SIG*(Ts_fac+273.15)**4 + (1-EPS_RECON)*Ldown
    QH = g['QH'].values
    obs = meta['obs_LWup']; obsQh = meta['obs_Qh']
    m = nmask & np.isfinite(obs) & np.isfinite(Tsurf) & np.isfinite(Lup_pkg)
    mf = nmask & np.isfinite(obs) & np.isfinite(Ts_fac)
    mq = nmask & np.isfinite(obsQh) & np.isfinite(QH)
    print(f'=== {site} nr={nr} sh={sh} n_night={m.sum()} ===')
    print(f'  finite: Tsurf {np.isfinite(Tsurf).sum()}/{len(Tsurf)}  QH {np.isfinite(QH).sum()}  Lup {np.isfinite(Lup_pkg).sum()}')
    print(f'  noct (Tsurf_bulk - Tair)  = {np.nanmean((Tsurf-Tair_C)[nmask]):+.3f} K')
    print(f'  noct (Ts_facet  - Tair)   = {np.nanmean((Ts_fac-Tair_C)[nmask]):+.3f} K')
    print(f'  LWup bias recon_bulk (model-obs) = {np.mean((Lup_recon_bulk-obs)[m]):+.2f} W/m2')
    print(f'  LWup bias recon_facet            = {np.mean((Lup_recon_fac-obs)[mf]):+.2f} W/m2')
    print(f'  LWup bias packaged Lup           = {np.mean((Lup_pkg-obs)[m]):+.2f} W/m2')
    print(f'  QH bias (model-obs)              = {np.mean((QH-obsQh)[mq]):+.2f} W/m2 (n={mq.sum()})')
