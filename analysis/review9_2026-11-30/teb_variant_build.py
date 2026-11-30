# -*- coding: utf-8 -*-
"""Build review-9 TEB variant run directories from the baseline decks.

Usage: teb_variant_build.py <campaign> <spec>
Copies external/teb_runs/<SITE>/{input.nml,input/} to external/teb_<campaign>/<SITE>/ and
applies the '+'-joined tokens of <spec> to the namelist (or forcing):
  lcz        facet materials of the site's dominant LCZ (Sun et al. 2025, Table A3), mapped to
             TEB's five-layer facets: roof/wall conductivity and heat capacity uniform over the
             five layers, total roof/wall thickness = THICK_ROOF/THICK_WALL with the default
             layer proportions kept; road conductivity/heat capacity = TK_IMPROAD/CV_IMPROAD in
             the top NLEV_IMPROAD layers (Table A3), deeper road layers unchanged; emissivities
             ZEMIS_ROOF = EM_ROOF, ZEMIS_WALL = EM_WALL, ZEMIS_ROAD = EM_IMPROAD. Albedo and
             geometry unchanged.
  alb        ZALB_ROOF = ZALB_ROAD = ZALB_WALL = VEG_ALB = observed midday albedo (campaign A).
  precip     Forc_RAIN/Forc_SNOW from external/teb_rain19 (observed precipitation).
  TC_half, TC_double, TI_half, TI_double   ZTC_ / ZHC_{ROOF,WALL,ROAD}(1,1..5) x0.5 / x2
  ROOF_light ZHC_ROOF(1,k) = 300000, ZTC_ROOF(1,k) = 0.5 (k = 1..5)
  EMIS_low   ZEMIS_{ROOF,WALL,ROAD} - 0.03
These are the perturbations of the five-site probe (probe_invocation_notes.md), now at all
19 records. Every edited line is logged to <campaign_dir>/<SITE>/r9_mod.json."""
import io, json, re, shutil, sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
R9 = Path(__file__).resolve().parent
STATS = json.load(open(ROOT / "results/paper_stats_v1.json", encoding="utf-8"))
SITES = sorted(STATS["per_site"])
LCZ = json.load(open(R9 / "lcz_params_sun2025.json", encoding="utf-8"))
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?"


def getv(nml, key):
    m = re.search(rf"^\s*{re.escape(key)}\s*=\s*({NUM})", nml, flags=re.M)
    if not m:
        raise KeyError(key)
    return float(m.group(1).replace("d", "e").replace("D", "e"))


def setv(nml, key, val, log):
    pat = re.compile(rf"^(\s*{re.escape(key)}\s*=\s*)({NUM})", re.M)
    old = getv(nml, key)
    new, n = pat.subn(lambda m: m.group(1) + f"{val:.10g}", nml, count=1)
    if n != 1:
        raise KeyError(key)
    log.append({"key": key, "old": old, "new": float(val)})
    return new


def apply(nml, site, tokens, log, wd):
    L = [1, 2, 3, 4, 5]
    for t in tokens:
        if t == "lcz":
            k = LCZ["sites"][site]["dominant_lcz"] - 1
            T = LCZ["table"]
            nlev = int(T["NLEV_IMPROAD_tableA3"][k])
            for fac, tk, cv, thick in (("ROOF", T["TK_ROOF"][k], T["CV_ROOF_MJ"][k], T["THICK_ROOF"][k]),
                                       ("WALL", T["TK_WALL"][k], T["CV_WALL_MJ"][k], T["THICK_WALL"][k])):
                d0 = [getv(nml, f"ZD_{fac}(1,{i})") for i in L]
                for i in L:
                    nml = setv(nml, f"ZTC_{fac}(1,{i})", tk, log)
                    nml = setv(nml, f"ZHC_{fac}(1,{i})", cv * 1e6, log)
                    nml = setv(nml, f"ZD_{fac}(1,{i})", thick * d0[i - 1] / sum(d0), log)
            for i in range(1, nlev + 1):
                nml = setv(nml, f"ZTC_ROAD(1,{i})", T["TK_IMPROAD"][k], log)
                nml = setv(nml, f"ZHC_ROAD(1,{i})", T["CV_IMPROAD_MJ"][k] * 1e6, log)
            nml = setv(nml, "ZEMIS_ROOF", T["EM_ROOF"][k], log)
            nml = setv(nml, "ZEMIS_WALL", T["EM_WALL"][k], log)
            nml = setv(nml, "ZEMIS_ROAD", T["EM_IMPROAD"][k], log)
            log.append({"lcz": k + 1, "nlev_improad": nlev})
        elif t == "alb":
            a = float(STATS["per_site"][site]["albedo"])
            for key in ("ZALB_ROOF", "ZALB_ROAD", "ZALB_WALL", "VEG_ALB"):
                nml = setv(nml, key, a, log)
        elif t == "precip":
            for f in ("Forc_RAIN.txt", "Forc_SNOW.txt"):
                shutil.copy2(ROOT / f"external/teb_rain19/{site}/input/{f}", wd / "input" / f)
            log.append({"precip": "Forc_RAIN/Forc_SNOW from external/teb_rain19"})
        elif t in ("TC_half", "TC_double", "TI_half", "TI_double"):
            fac = 0.5 if t.endswith("half") else 2.0
            pre = "ZTC" if t.startswith("TC") else "ZHC"
            for f in ("ROOF", "WALL", "ROAD"):
                for i in L:
                    key = f"{pre}_{f}(1,{i})"
                    nml = setv(nml, key, getv(nml, key) * fac, log)
        elif t == "ROOF_light":
            for i in L:
                nml = setv(nml, f"ZHC_ROOF(1,{i})", 300000.0, log)
                nml = setv(nml, f"ZTC_ROOF(1,{i})", 0.5, log)
        elif t == "EMIS_low":
            for key in ("ZEMIS_ROOF", "ZEMIS_WALL", "ZEMIS_ROAD"):
                nml = setv(nml, key, getv(nml, key) - 0.03, log)
        else:
            raise SystemExit(f"unknown token {t}")
    return nml


def main():
    camp, spec = sys.argv[1], sys.argv[2]
    tokens = spec.split("+")
    out = ROOT / f"external/teb_{camp}"
    out.mkdir(exist_ok=True)
    for s in SITES:
        src = ROOT / f"external/teb_runs/{s}"
        wd = out / s
        if wd.exists():
            shutil.rmtree(wd)
        (wd / "input").mkdir(parents=True)
        (wd / "output").mkdir()
        for f in (src / "input").glob("Forc_*.txt"):
            shutil.copy2(f, wd / "input" / f.name)
        nml = (src / "input.nml").read_text()
        log = []
        nml = apply(nml, s, tokens, log, wd)
        (wd / "input.nml").write_text(nml, newline="\n")
        json.dump({"site": s, "spec": spec, "edits": log}, open(wd / "r9_mod.json", "w"), indent=1)
        print(f"{camp} {s}: {len([e for e in log if 'key' in e])} edits")


if __name__ == "__main__":
    main()
