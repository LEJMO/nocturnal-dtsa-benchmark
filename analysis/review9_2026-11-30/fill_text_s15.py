# -*- coding: utf-8 -*-
"""Fill text_s15.tmpl (Supplement S15) from results/review9_a6_view.json and
results/review9_clmu_campaigns.json; writes text_s15.tex and prints the values."""
import json, re, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "results"
A = json.load(open(R / "review9_a6_view.json", encoding="utf-8"))
CC = json.load(open(R / "review9_clmu_campaigns.json", encoding="utf-8"))


def ok(model):
    return {s: v for s, v in A[model]["per_record"].items() if v.get("status") == "ok"}


def f2(x):
    return f"{x:.2f}"


T, Cm = ok("TEB"), ok("CLMU5")
assert len(T) == 17 and len(Cm) == 17, (len(T), len(Cm))
V = {}
rc = lambda d: [-v["roof_minus_canyon_K"] for v in d.values()]
assert all(v["roof_minus_canyon_K"] < 0 for v in list(T.values()) + list(Cm.values())), "a roof warmer than canyon"
V["TEB_RC_MIN"], V["TEB_RC_MAX"] = f2(min(rc(T))), f2(max(rc(T)))
V["CLM_RC_MIN"], V["CLM_RC_MAX"] = f2(min(rc(Cm))), f2(max(rc(Cm)))
dev = {s: max(v["w_max"] - v["f_roof"], v["f_roof"] - v["w_min"]) for s, v in T.items()}
assert max(dev, key=dev.get) == "GR-HECKOR"
V["TEB_DW_MAX"] = f2(max(dev.values()))
dl = {s: max(abs(v["delta_min_K"]), abs(v["delta_max_K"])) for s, v in T.items()}
V["TEB_N_SMALL"] = str(sum(1 for x in dl.values() if x < 0.06))
assert max(dl, key=dl.get) == "GR-HECKOR"
V["TEB_DMAX"] = f2(dl["GR-HECKOR"]); V["TEB_D2"] = f2(dl["SG-TelokKurau06"])
assert sorted(dl.values())[-2] == dl["SG-TelokKurau06"]
dlc = [max(abs(v["delta_min_K"]), abs(v["delta_max_K"])) for v in Cm.values()]
V["CLM_DMAX"] = f2(max(dlc))
sw = {s: v["height_sweep"] for s, v in T.items()}
V["TEB_RMS15"] = f2(st.median(sw[s]["1.5"]["delta_rms_K"] for s in sw))
V["TEB_RMS2"] = f2(st.median(sw[s]["2"]["delta_rms_K"] for s in sw))
assert max(st.median(sw[s][h]["delta_rms_K"] for s in sw) for h in ("3", "4", "6", "8")) < 0.02
cs = lambda m: A[m]["cross_site"]["core16"]
V["TEB_RAND"] = f"{f2(cs('TEB')['beta_random_position_ci95'][0])}--{f2(cs('TEB')['beta_random_position_ci95'][1])}"
V["CLM_RAND"] = f"{f2(cs('CLMU5')['beta_random_position_ci95'][0])}--{f2(cs('CLMU5')['beta_random_position_ci95'][1])}"
V["TEB_ADVMAX"] = f2(cs("TEB")["beta_adversarial_max"]); V["CLM_ADVMAX"] = f2(cs("CLMU5")["beta_adversarial_max"])
dw = [v["dw_needed_for_Bstar"] for v in list(T.values()) + list(Cm.values())]
V["DW_BSTAR_MIN"] = f2(min(dw))
n_over = sum(1 for x in dw if x > 0.29)
assert n_over > len(dw) / 2, n_over
rep = CC.get("r9cols", {}).get("baseline_reproduction_maxabs_K")
V["CLM_REPRO"] = ("to within " + f"{rep:.0e}".replace("e-0", "\\times10^{-") + "}~K") if rep and rep > 0 else "exactly"
if rep and rep > 0:
    V["CLM_REPRO"] = "to within $" + f"{rep:.1e}".replace("e-0", "\\times10^{-").replace("e-", "\\times10^{-") + "}$~K"
txt = (HERE / "text_s15.tmpl").read_text(encoding="utf-8")
for k, v in V.items():
    txt = txt.replace(f"«{k}»", v)
left = re.findall("«([A-Z0-9_]+)»", txt)
(HERE / "text_s15.tex").write_text(txt, encoding="utf-8", newline="\n")
for k, v in V.items():
    print(f"{k:14s} {v}")
print(f"dw>0.29 at {n_over} of {len(dw)} scheme-records")
print("UNFILLED:", left if left else "none")
