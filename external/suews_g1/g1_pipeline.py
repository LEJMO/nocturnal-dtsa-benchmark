"""G1 SUEWS pipeline: forcing + config builder (frozen protocol).

Builds supy forcing from data/urban-plumber/corpus/<SITE>.nc (forcing_* vars),
Rainf from FullCollection metforcing aligned by timestamp; site-specific inputs
only from FullCollection sitedata CSV. Everything else = supy sample defaults,
identical across sites.
"""
from __future__ import annotations
import warnings, csv
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parents[2]
CORP = ROOT / 'data' / 'urban-plumber' / 'corpus'
FULL = ROOT / 'data' / 'urban-plumber' / 'FullCollection'

# 7-surface supy order
SURF = ['paved', 'bldgs', 'evetr', 'dectr', 'grass', 'bsoil', 'water']


def esat_Pa(T_K):
    Tc = T_K - 273.15
    return 611.2 * np.exp(17.67 * Tc / (Tc + 243.5))  # Bolton 1980


def rh_from_q(q, P_Pa, T_K):
    # q specific humidity kg/kg; vapor pressure e = q*P/(0.622+0.378*q)
    e = q * P_Pa / (0.622 + 0.378 * q)
    rh = 100.0 * e / esat_Pa(T_K)
    return np.clip(rh, 1.0, 100.0)


def read_sitedata(site):
    """Return dict of sitedata parameter->float."""
    csvp = FULL / site / f'{site}_sitedata_v1.csv'
    d = {}
    with open(csvp, newline='') as f:
        for row in csv.reader(f):
            if len(row) >= 3 and row[1] and row[1] not in ('parameter',):
                try:
                    d[row[1]] = float(row[2])
                except ValueError:
                    pass
    return d


def land_cover_fractions(sd):
    """Per frozen protocol mapping; normalise to sum 1."""
    bldgs = sd['roof_area_fraction']
    paved = sd['impervious_area_fraction'] - sd['roof_area_fraction']
    grass = sd['grass_area_fraction']
    dectr = sd['tree_area_fraction']      # all trees deciduous (documented)
    evetr = 0.0
    bsoil = sd['bare_soil_area_fraction']
    water = sd['water_area_fraction']
    frac = np.array([paved, bldgs, evetr, dectr, grass, bsoil, water], float)
    frac = np.clip(frac, 0.0, None)
    frac = frac / frac.sum()
    return dict(zip(SURF, frac))


def build_forcing(site):
    """Build 1800s supy forcing DataFrame (obs period), plus companion arrays.

    Returns (df_forcing, meta) where meta holds night_mask, pre_spinup_flag,
    obs_LWup, obs_Qh, time index (all length n_obs) for evaluation.
    """
    ds = xr.open_dataset(CORP / f'{site}.nc')
    t = pd.to_datetime(ds['time'].values)
    SW = ds['forcing_SWdown'].values.astype(float)
    LW = ds['forcing_LWdown'].values.astype(float)
    Tair_K = ds['forcing_Tair'].values.astype(float)
    q = ds['forcing_Qair'].values.astype(float)
    P = ds['forcing_PSurf'].values.astype(float)
    WN = ds['forcing_Wind_N'].values.astype(float)
    WE = ds['forcing_Wind_E'].values.astype(float)
    night = np.asarray(ds['night_mask'].values, bool)
    presp = np.asarray(ds['pre_spinup_flag'].values, bool)
    obs_LWup = ds['obs_LWup'].values.astype(float)
    obs_Qh = ds['obs_Qh'].values.astype(float)
    ds.close()

    # Rainf from metforcing aligned by timestamp
    mf = xr.open_dataset(FULL / site / 'timeseries' / f'{site}_metforcing_v1.nc')
    mt = pd.to_datetime(mf['time'].values)
    rainf = mf['Rainf'].values.squeeze().astype(float)  # kg/m2/s
    mf.close()
    rain_series = pd.Series(rainf, index=mt)
    rain_mm = rain_series.reindex(t).values * 1800.0  # mm per 30-min step
    rain_mm = np.nan_to_num(rain_mm, nan=0.0)

    U = np.hypot(WN, WE)
    RH = rh_from_q(q, P, Tair_K)
    Tair_C = Tair_K - 273.15
    pres_kPa = P / 1000.0

    n = len(t)
    df = pd.DataFrame(index=t)
    df.index.name = None
    df['iy'] = t.year
    df['id'] = t.dayofyear
    df['it'] = t.hour
    df['imin'] = t.minute
    df['isec'] = 0
    df['qn'] = -999.0
    df['qh'] = -999.0
    df['qe'] = -999.0
    df['qs'] = -999.0
    df['qf'] = -999.0
    df['U'] = U
    df['RH'] = RH
    df['Tair'] = Tair_C
    df['pres'] = pres_kPa
    df['rain'] = rain_mm
    df['kdown'] = np.clip(SW, 0.0, None)
    df['snow'] = -999.0
    df['ldown'] = LW
    df['fcld'] = -999.0
    df['Wuh'] = -999.0
    df['xsmd'] = -999.0
    df['lai'] = -999.0
    df['kdiff'] = -999.0
    df['kdir'] = -999.0
    df['wdir'] = -999.0
    # dtypes
    for c in ['iy', 'id', 'it', 'imin']:
        df[c] = df[c].astype('int64')
    df['isec'] = df['isec'].astype('int32')

    meta = dict(time=t, night=night, presp=presp,
                obs_LWup=obs_LWup, obs_Qh=obs_Qh, n=n)
    return df, meta


def add_spinup(df, n_year_steps=None):
    """Prepend one recycled year (or whole record if <1yr) discarded later."""
    steps_per_year = int(round(365 * 24 * 3600 / 1800))  # 17520
    if len(df) >= steps_per_year:
        spin = df.iloc[:steps_per_year].copy()
    else:
        spin = df.copy()  # recycle whole record once
    # shift spin timestamps to precede df
    dt = pd.Timedelta('1800s')
    start = df.index[0]
    new_idx = pd.date_range(end=start - dt, periods=len(spin), freq='1800s')
    spin.index = new_idx
    spin['iy'] = new_idx.year
    spin['id'] = new_idx.dayofyear
    spin['it'] = new_idx.hour
    spin['imin'] = new_idx.minute
    full = pd.concat([spin, df])
    for c in ['iy', 'id', 'it', 'imin']:
        full[c] = full[c].astype('int64')
    full['isec'] = full['isec'].astype('int32')
    return full, len(spin)


if __name__ == '__main__':
    import sys
    site = sys.argv[1] if len(sys.argv) > 1 else 'KR-Ochang'
    df, meta = build_forcing(site)
    sd = read_sitedata(site)
    lc = land_cover_fractions(sd)
    print(f'=== {site} ===')
    print('n_obs steps:', meta['n'], 'span', df.index[0], '->', df.index[-1])
    print('land cover:', {k: round(v, 4) for k, v in lc.items()}, 'sum', round(sum(lc.values()), 6))
    print('bldg_h', sd.get('building_mean_height'), 'tree_h', sd.get('tree_mean_height'),
          'z', sd.get('measurement_height_above_ground'), 'lat', sd.get('latitude'),
          'lon', sd.get('longitude'), 'alt', sd.get('ground_height'))
    for c in ['kdown', 'ldown', 'Tair', 'RH', 'pres', 'U', 'rain']:
        v = df[c].values
        print(f'  {c}: min{np.nanmin(v):.2f} max{np.nanmax(v):.2f} mean{np.nanmean(v):.2f} nan{np.isnan(v).sum()}')
    full, nsp = add_spinup(df)
    print('with spinup:', len(full), 'spin steps', nsp, 'start', full.index[0])
