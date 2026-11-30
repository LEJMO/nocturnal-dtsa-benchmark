# -*- coding: utf-8 -*-
"""A3a: TEB baseline with OBSERVED precipitation (review 9, 2026-11-30).

Copies each external/teb_runs/<SITE>/ (namelist + forcing, unchanged) to
external/teb_rain19/<SITE>/ and replaces ONLY Forc_RAIN.txt and Forc_SNOW.txt
with the Urban-PLUMBER metforcing Rainf / Snowf (kg m-2 s-1, the unit the TEB
driver expects), aligned to the corpus time axis by timestamp. Hourly-native
metforcing is forward-filled to the half-hourly axis (a rate, so totals are
preserved). Alignment is verified by the metforcing Tair echo against the
corpus forcing_Tair. Writes rain_build_report.json next to this script.
"""
import io, json, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "external/teb_runs"
OUT = ROOT / "external/teb_rain19"
FULL = ROOT / "data/urban-plumber/FullCollection"
SITES = sorted(json.load(open(ROOT / "results/paper_stats_v1.json", encoding="utf-8"))["per_site"])


def write_col(path, arr):
    with open(path, "w", newline="\n") as f:
        for v in arr:
            f.write(f"{v:20.10e}\n")


def main():
    rep = {}
    OUT.mkdir(exist_ok=True)
    for s in SITES:
        co = xr.open_dataset(ROOT / f"data/urban-plumber/corpus/{s}.nc")
        t = pd.DatetimeIndex(co["time"].values)
        cta = co["forcing_Tair"].values.astype(float)
        co.close()
        mf = xr.open_dataset(FULL / s / "timeseries" / f"{s}_metforcing_v1.nc").squeeze(drop=True)
        mt = pd.DatetimeIndex(mf["time"].values)
        native = int(np.median(np.diff(mt.values).astype("timedelta64[s]").astype(int)))
        def al(v):
            ser = pd.Series(np.asarray(mf[v].values, float), index=mt)
            if native == 1800:
                return ser.reindex(t).values
            return ser.reindex(ser.index.union(t)).ffill().reindex(t).values
        rain, snow, mta = al("Rainf"), al("Snowf"), al("Tair")
        mf.close()
        echo = float(np.nanmax(np.abs(mta - cta)))
        nan_r, nan_s = int(np.isnan(rain).sum()), int(np.isnan(snow).sum())
        rain = np.clip(np.nan_to_num(rain, nan=0.0), 0, None)
        snow = np.clip(np.nan_to_num(snow, nan=0.0), 0, None)
        wd = OUT / s
        if wd.exists():
            shutil.rmtree(wd)
        (wd / "input").mkdir(parents=True)
        (wd / "output").mkdir()
        shutil.copy2(SRC / s / "input.nml", wd / "input.nml")
        for f in (SRC / s / "input").glob("Forc_*.txt"):
            shutil.copy2(f, wd / "input" / f.name)
        n_forc = sum(1 for _ in open(wd / "input" / "Forc_TA.txt"))
        assert n_forc == len(t), (s, n_forc, len(t))
        write_col(wd / "input" / "Forc_RAIN.txt", rain)
        write_col(wd / "input" / "Forc_SNOW.txt", snow)
        yrs = len(t) * 1800 / (365.25 * 86400)
        rep[s] = dict(native_step_s=native, n=len(t), tair_echo_maxabs_K=echo,
                      nan_rain=nan_r, nan_snow=nan_s,
                      rain_mm_per_yr=float(rain.sum() * 1800 / yrs),
                      snow_mm_per_yr=float(snow.sum() * 1800 / yrs))
        print(f"{s:18s} step={native:5d}s echo={echo:.2e} rain={rep[s]['rain_mm_per_yr']:7.1f} "
              f"snow={rep[s]['snow_mm_per_yr']:6.1f} mm/yr nan={nan_r}/{nan_s}")
    json.dump(rep, open(Path(__file__).with_name("rain_build_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
