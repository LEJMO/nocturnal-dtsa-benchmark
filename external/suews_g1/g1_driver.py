"""G1 multi-site driver: run all 6 pre-registered sites under one uniform config
template, compute nocturnal LWup bias (frozen protocol) + QH bias, save all
artifacts under external/suews_g1/<SITE>/.

Config template (identical across sites): storage_heat, net_radiation, QF set at
top; site-specific inputs limited to land cover, morphology, location, z.
"""
from __future__ import annotations
import warnings, logging, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings('ignore'); logging.disable(logging.CRITICAL)
import supy
from g1_pipeline import build_forcing, add_spinup, read_sitedata, land_cover_fractions, SURF
from g1_run import build_state, area_weighted_facet_Ts, SIG, EPS_RECON, UTC_OFFSET

OUT = Path(__file__).resolve().parent
SITES = ['US-Minneapolis1','US-Minneapolis2','KR-Ochang','US-WestPhoenix','PL-Lipowa','FR-Capitole']

# ---- CONFIG TEMPLATE (identical across sites) ----
NETRAD = int(sys.argv[1]) if len(sys.argv) > 1 else 3
STORAGE = int(sys.argv[2]) if len(sys.argv) > 2 else 1
PRIMARY = sys.argv[3] if len(sys.argv) > 3 else 'facet'  # 'facet' or 'bulk'


def run_one(site):
    df, meta = build_forcing(site)
    df['qf'] = 0.0  # QF OFF, identical across sites
    Tair_C = df['Tair'].values.copy(); Ldown = df['ldown'].values.copy()
    full, nsp = add_spinup(df)
    st, sfr, lc, sd = build_state(site, NETRAD, STORAGE, qf_off=True)
    out, final = supy.run_supy(full, st, check_input=False)
    g = out['SUEWS'].iloc[nsp:].reset_index(drop=True)
    n = meta['n']; assert len(g) == n
    nmask = meta['night'] & (~meta['presp'])
    obs = meta['obs_LWup']; obsQh = meta['obs_Qh']
    Tsurf = g['Tsurf'].values
    Lup_pkg = g['Lup'].values
    QH = g['QH'].values
    Ts_fac = area_weighted_facet_Ts(g, sfr)
    TsK_bulk = Tsurf + 273.15; TsK_fac = Ts_fac + 273.15
    Lup_bulk = EPS_RECON*SIG*TsK_bulk**4 + (1-EPS_RECON)*Ldown
    Lup_fac = EPS_RECON*SIG*TsK_fac**4 + (1-EPS_RECON)*Ldown

    def bias(model, obsv, extra=None):
        m = nmask & np.isfinite(model) & np.isfinite(obsv)
        if extra is not None: m = m & extra
        return (float(np.mean((model-obsv)[m])), int(m.sum())) if m.sum() >= 50 else (float('nan'), int(m.sum()))

    b_bulk, n_bulk = bias(Lup_bulk, obs)
    b_fac, n_fac = bias(Lup_fac, obs)
    b_pkg, n_pkg = bias(Lup_pkg, obs)
    b_qh, n_qh = bias(QH, obsQh)
    dTs_bulk = float(np.nanmean((Tsurf-Tair_C)[nmask]))
    dTs_fac = float(np.nanmean((Ts_fac-Tair_C)[nmask]))

    res = dict(site=site, netradiationmethod=NETRAD, storageheatmethod=STORAGE,
               n_night=n_fac if PRIMARY=='facet' else n_bulk,
               lwup_bias_facet_recon=b_fac, n_facet=n_fac,
               lwup_bias_bulk_recon=b_bulk, n_bulk=n_bulk,
               lwup_bias_packaged=b_pkg, n_pkg=n_pkg,
               qh_bias=b_qh, n_qh=n_qh,
               noct_Tsurf_bulk_minus_Tair=dTs_bulk,
               noct_Ts_facet_minus_Tair=dTs_fac,
               land_cover={k: float(v) for k, v in lc.items()},
               building_height=float(sd['building_mean_height']),
               tree_height=float(sd['tree_mean_height']),
               lat=float(sd['latitude']), lon=float(sd['longitude']),
               alt=float(sd['ground_height']), z_meas=float(sd['measurement_height_above_ground']),
               timezone=0.0, local_utc_offset=UTC_OFFSET[site], n_obs_steps=int(n), n_spinup_steps=int(nsp),
               obs_span=[str(meta['time'][0]), str(meta['time'][-1])],
               supy_version=supy.__version__,
               finite_Tsurf=int(np.isfinite(Tsurf).sum()), finite_QH=int(np.isfinite(QH).sum()))

    # save artifacts
    sdir = OUT / site; sdir.mkdir(parents=True, exist_ok=True)
    with open(sdir / 'result.json', 'w') as f:
        json.dump(res, f, indent=2)
    # compact output (night-relevant columns) for obs period
    save_cols = ['Tsurf','Ts','Lup','QH','QS','QE','QN',
                 'Ts_Paved','Ts_Bldgs','Ts_EveTr','Ts_DecTr','Ts_Grass','Ts_BSoil','Ts_Water']
    gc = g[[c for c in save_cols if c in g.columns]].copy()
    gc.insert(0, 'time', meta['time'])
    gc['Tair_forcing'] = Tair_C; gc['Ldown_forcing'] = Ldown
    gc['obs_LWup'] = obs; gc['obs_Qh'] = obsQh
    gc['night'] = meta['night']; gc['pre_spinup'] = meta['presp']
    gc['Lup_recon_facet'] = Lup_fac; gc['Lup_recon_bulk'] = Lup_bulk
    gc.to_parquet(sdir / 'output_obs_period.parquet')
    # config json
    cfg = dict(supy_version=supy.__version__, netradiationmethod=NETRAD,
               storageheatmethod=STORAGE, emissionsmethod=0, qf='OFF (qf=0, identical)',
               snowuse=int(st['snowuse'].values.ravel()[0]),
               eps_recon=EPS_RECON, primary_surface_temp=PRIMARY,
               sfr_surf=[float(x) for x in sfr], emis_surf=[float(x) for x in st['emis'].values.ravel()],
               site_specific=dict(lat=res['lat'], lon=res['lon'], alt=res['alt'], z=res['z_meas'],
                                  timezone=res['timezone'], bldgh=res['building_height'],
                                  treeh=res['tree_height'], land_cover=res['land_cover']),
               alignment='SUEWS output END-of-interval, aligned by timestamp equality to corpus steps (no TEB row-offset)',
               spinup='1 recycled year prepended and discarded (whole record recycled once if <1yr)')
    with open(sdir / 'config.json', 'w') as f:
        json.dump(cfg, f, indent=2)
    return res


if __name__ == '__main__':
    print(f'CONFIG TEMPLATE: netrad={NETRAD} storage={STORAGE} primary={PRIMARY} supy={supy.__version__}')
    rows = []
    for site in SITES:
        try:
            r = run_one(site)
            rows.append(r)
            print(f"{site:16s} LWup_facet={r['lwup_bias_facet_recon']:+7.2f} bulk={r['lwup_bias_bulk_recon']:+7.2f} pkg={r['lwup_bias_packaged']:+7.2f} | dTs_fac={r['noct_Ts_facet_minus_Tair']:+.2f} dTs_bulk={r['noct_Tsurf_bulk_minus_Tair']:+.2f} | QH={r['qh_bias']:+6.2f} n={r['n_night']}")
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"{site:16s} FAILED: {repr(e)[:160]}")
    # concordance summary
    TEB = {'US-Minneapolis1':18.74,'US-Minneapolis2':18.78,'KR-Ochang':21.48,
           'US-WestPhoenix':18.26,'PL-Lipowa':-14.51,'FR-Capitole':2.63}
    key = 'lwup_bias_facet_recon' if PRIMARY=='facet' else 'lwup_bias_bulk_recon'
    b_teb = np.array([TEB[r['site']] for r in rows])
    b_su = np.array([r[key] for r in rows])
    sites = [r['site'] for r in rows]
    print('\n--- concordance (', key, ') ---')
    for s,t,u in zip(sites,b_teb,b_su):
        print(f'  {s:16s} TEB={t:+7.2f} SUEWS={u:+7.2f} sign_match={np.sign(t)==np.sign(u)}')
    big = np.abs(b_teb) >= 3
    sign_agree = int(np.sum(np.sign(b_teb[big])==np.sign(b_su[big])))
    if len(b_su) >= 2 and np.std(b_su) > 0:
        r_p = float(np.corrcoef(b_teb, b_su)[0,1])
    else:
        r_p = float('nan')
    print(f'  sign concordance (|TEB|>=3): {sign_agree}/{int(big.sum())}')
    print(f'  Pearson r(TEB,SUEWS) over {len(b_su)} sites: {r_p:.3f}')
