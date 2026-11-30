"""Post-process saved SUEWS G1 outputs: compute per-facet emission-sum LWup
(physically-correct surface-state reconstruction) + single-Ts variant + bulk +
packaged, evaluate nocturnal bias with frozen mask, print concordance.
Reads external/suews_g1/<SITE>/output_obs_period.parquet + result.json.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SITES = ['US-Minneapolis1','US-Minneapolis2','KR-Ochang','US-WestPhoenix','PL-Lipowa','FR-Capitole']
SIG = 5.67e-8
EMIS = np.array([0.95, 0.91, 0.98, 0.98, 0.93, 0.94, 0.95])  # supy default, uniform
FACCOLS = ['Ts_Paved','Ts_Bldgs','Ts_EveTr','Ts_DecTr','Ts_Grass','Ts_BSoil','Ts_Water']
SURF = ['paved','bldgs','evetr','dectr','grass','bsoil','water']
TEB = {'US-Minneapolis1':18.74,'US-Minneapolis2':18.78,'KR-Ochang':21.48,
       'US-WestPhoenix':18.26,'PL-Lipowa':-14.51,'FR-Capitole':2.63}


def facet_emission_lwup(df, sfr):
    Ld = df['Ldown_forcing'].values
    n = len(df)
    lw = np.zeros(n); wsum = np.zeros(n)
    f = np.array(sfr); f = f / f.sum()
    for j, c in enumerate(FACCOLS):
        if f[j] <= 0:
            continue
        Ts = df[c].values + 273.15
        emiss = EMIS[j]*SIG*Ts**4 + (1-EMIS[j])*Ld
        good = np.isfinite(emiss)
        lw[good] += f[j]*emiss[good]; wsum[good] += f[j]*good[good]
    return np.where(wsum > 0, lw/np.where(wsum == 0, 1, wsum), np.nan)


rows = []
for site in SITES:
    d = OUT / site
    if not (d / 'output_obs_period.parquet').exists():
        print(f'{site}: MISSING output'); continue
    df = pd.read_parquet(d / 'output_obs_period.parquet')
    res = json.load(open(d / 'result.json'))
    sfr = [res['land_cover'][s] for s in SURF]
    night = df['night'].values.astype(bool) & (~df['pre_spinup'].values.astype(bool))
    obs = df['obs_LWup'].values
    obsQh = df['obs_Qh'].values
    Ld = df['Ldown_forcing'].values
    Tair = df['Tair_forcing'].values
    # reconstructions
    lw_facsum = facet_emission_lwup(df, sfr)              # PRIMARY
    lw_bulk = df['Lup_recon_bulk'].values                  # void reference (Tsurf~Tair)
    lw_pkg = df['Lup'].values                              # packaged NARP
    QH = df['QH'].values
    Tsurf = df['Tsurf'].values

    def bias(model, o):
        m = night & np.isfinite(model) & np.isfinite(o)
        return (float(np.mean((model-o)[m])), int(m.sum())) if m.sum() >= 50 else (float('nan'), int(m.sum()))

    b_facsum, n = bias(lw_facsum, obs)
    b_bulk, _ = bias(lw_bulk, obs)
    b_pkg, _ = bias(lw_pkg, obs)
    b_qh, nqh = bias(QH, obsQh)
    # facet-mean Ts - Tair for independence
    fmask = night
    # area-weighted facet Ts
    fT = np.zeros(len(df)); w = np.zeros(len(df)); f = np.array(sfr)/np.sum(sfr)
    for j,c in enumerate(FACCOLS):
        if f[j]>0:
            v=df[c].values; g=np.isfinite(v); fT[g]+=f[j]*v[g]; w[g]+=f[j]*g[g]
    fTs = np.where(w>0, fT/np.where(w==0,1,w), np.nan)
    dTsfac = float(np.nanmean((fTs - Tair)[night]))
    dTsbulk = float(np.nanmean((Tsurf - Tair)[night]))
    rows.append(dict(site=site, b_facsum=b_facsum, n=n, b_bulk=b_bulk, b_pkg=b_pkg,
                     b_qh=b_qh, nqh=nqh, dTsfac=dTsfac, dTsbulk=dTsbulk))
    # persist enriched result
    res['lwup_bias_facet_emission_sum'] = [b_facsum, n]
    res['noct_Ts_facet_minus_Tair'] = dTsfac
    json.dump(res, open(d / 'result.json','w'), indent=2)

print(f"{'site':16s} {'TEB':>7s} {'facSUM':>8s} {'bulk(void)':>10s} {'pkgNARP':>8s} {'dTs_fac':>8s} {'dTs_blk':>8s} {'QH':>7s} {'n':>6s}")
for r in rows:
    print(f"{r['site']:16s} {TEB[r['site']]:+7.2f} {r['b_facsum']:+8.2f} {r['b_bulk']:+10.2f} {r['b_pkg']:+8.2f} {r['dTsfac']:+8.3f} {r['dTsbulk']:+8.3f} {r['b_qh']:+7.2f} {r['n']:6d}")

b_teb = np.array([TEB[r['site']] for r in rows])
for key,label in [('b_facsum','FACET-EMISSION-SUM (primary)'), ('b_pkg','PACKAGED NARP (void ref)')]:
    b_su = np.array([r[key] for r in rows])
    big = np.abs(b_teb)>=3
    sa = int(np.sum(np.sign(b_teb[big])==np.sign(b_su[big])))
    rp = float(np.corrcoef(b_teb,b_su)[0,1]) if np.std(b_su)>0 else float('nan')
    print(f'\n[{label}] sign concordance |TEB|>=3: {sa}/{int(big.sum())}  Pearson r: {rp:.3f}')
    print('  PL-Lipowa sign reproduced:', np.sign(TEB['PL-Lipowa'])==np.sign([r[key] for r in rows if r['site']=='PL-Lipowa'][0]))
