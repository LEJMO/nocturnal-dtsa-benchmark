# -*- coding: utf-8 -*-
"""Fill text_disc.tmpl (abstract, Sect. 5.3, limitations, conclusion 2) from the result files.
Writes text_disc.filled and prints the values."""
import json, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
R = HERE.parents[1] / "results"
T = json.load(open(R / "review9_teb_campaigns.json", encoding="utf-8"))
C = json.load(open(R / "review9_clmu_campaigns.json", encoding="utf-8"))
P = json.load(open(R / "review9_protocol_inference.json", encoding="utf-8"))
A = json.load(open(R / "review9_a6_view.json", encoding="utf-8"))
f2 = lambda x: f"{x:.2f}"
core = lambda blk, k: blk["metrics"]["core16"][k]
V = {}
V["TEB_B_BASE"] = f2(core(T["baseline"], "beta")); V["TEB_B_LCZ"] = f2(core(T["lcz"], "beta"))
cb, cl = core(C["baseline"], "beta"), core(C["r9lcz"], "beta")
mb, ml = core(C["baseline"], "mbe"), core(C["r9lcz"], "mbe")
sg = lambda x: (f"$+{x:.2f}$" if x >= 0 else f"$-{abs(x):.2f}$")
V["CLM_ABS_PHRASE"] = (f"lowers CLM-Urban's to {f2(cl)} while moving its mean offset from "
                       f"{sg(mb)} to {sg(ml)}~K")
V["CLM_DESIGN_PHRASE"] = (f"lowers CLM-Urban's from {f2(cb)} to {f2(cl)} while moving its mean offset "
                          f"from {sg(mb)} to {sg(ml)}~K")
V["CLM_CONCL_PHRASE"] = (f"and move CLM-Urban's mean offset from {sg(mb)} to {sg(ml)}~K while lowering its "
                         f"slope to {f2(cl)}, resolved below the reference")
assert P["CLMU5"]["r9lcz"]["core16"]["wcr_p_lower"] < 0.05
for k in ("lcz", "lcz_alb", "lcz_alb_precip"):
    assert T[k]["metrics"]["all19"]["beta"] < T[k]["metrics"]["all19"]["lambda_bound"]
assert C["r9lcz"]["metrics"]["all19"]["beta"] < C["r9lcz"]["metrics"]["all19"]["lambda_bound"]
V["CLM_MBE_BASE"], V["CLM_MBE_LCZ"], V["CLM_B_LCZ"] = sg(mb), sg(ml), f2(cl)
mat = ["baseline", "r9lcz", "r9lczalb", "r9best"] + [k for k in C if k.startswith("r9p_")]
cbs = [core(C[k], "beta") for k in mat]
V["CLM_ALLMAT_MIN"], V["CLM_ALLMAT_MAX"] = f2(min(cbs)), f2(max(cbs))
cs = lambda m: A[m]["cross_site"]["core16"]["beta_random_position_ci95"]
V["TEB_RAND"] = f"{f2(cs('TEB')[0])}--{f2(cs('TEB')[1])}"
V["CLM_RAND"] = f"{f2(cs('CLMU5')[0])}--{f2(cs('CLMU5')[1])}"
dw = [v["dw_needed_for_Bstar"] for m in ("TEB", "CLMU5") for v in A[m]["per_record"].values()
      if v.get("status") == "ok"]
V["DW_BSTAR_MIN"] = f2(min(dw))
txt = (HERE / "text_disc.tmpl").read_text(encoding="utf-8")
for k, v in V.items():
    txt = txt.replace(f"«{k}»", v)
left = re.findall("«([A-Z0-9_]+)»", txt)
(HERE / "text_disc.filled").write_text(txt, encoding="utf-8", newline="\n")
for k, v in V.items():
    print(f"{k:18s} {v}")
print("UNFILLED:", left if left else "none")
