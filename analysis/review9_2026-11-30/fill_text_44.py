# -*- coding: utf-8 -*-
"""Fill text_44.tmpl (main-text Sect. 4.4) from the result files; every number in the
section is computed here, none typed. Usage: fill_text_44.py "<CLM_LCZ_PHRASE>"
Writes text_44.tex and prints the value table for the derivation ledger."""
import json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R = ROOT / "results"
T = json.load(open(R / "review9_teb_campaigns.json", encoding="utf-8"))
C = json.load(open(R / "review9_clmu_campaigns.json", encoding="utf-8"))
P = json.load(open(R / "review9_protocol_inference.json", encoding="utf-8"))


def f2(x):
    return f"{x:.2f}".replace("-", "$-$") if x < 0 else f"{x:.2f}"


def core(blk, k):
    return blk["metrics"]["core16"][k]


def rng(vals, fmt=f2, sep="--"):
    lo, hi = min(vals), max(vals)
    return fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}{sep}{fmt(hi)}"


probes = [k for k in T if k.startswith("probe_")]
V = {}
V["TEB_PR_DMAX"] = f"{max(max(abs(T[k]['delta_vs_baseline']['min']), abs(T[k]['delta_vs_baseline']['max'])) for k in probes):.1f}"
V["TEB_PR_BMIN"] = f2(min(core(T[k], "beta") for k in probes))
V["TEB_PR_BMAX"] = f2(max(core(T[k], "beta") for k in probes))
V["TEB_B_BASE"] = f2(core(T["baseline"], "beta"))
V["TEB_B_ALB"] = f2(core(T["albedo"], "beta"))
V["CLM_B_BASE"] = f2(core(C["baseline"], "beta"))
V["CLM_B_ALB"] = f2(core(C["albedo"], "beta"))
dp = [T["precip"]["per_site_dtsa"][s] - T["baseline"]["per_site_dtsa"][s] for s in T["baseline"]["per_site_dtsa"]]
assert max(dp) < 0, "TEB precipitation does not lower every record"
V["TEB_P_DMIN"] = f2(min(abs(x) for x in dp)); V["TEB_P_DMAX"] = f2(max(abs(x) for x in dp))
dc = [C["r9precip"]["per_site_dtsa"][s] - C["baseline"]["per_site_dtsa"][s] for s in C["baseline"]["per_site_dtsa"]]
V["CLM_P_DMAXABS"] = f2(max(abs(x) for x in dc))
V["TEB_B_P"] = f2(core(T["precip"], "beta")); V["CLM_B_P"] = f2(core(C["r9precip"], "beta"))
V["TEB_B_LCZ"] = f2(core(T["lcz"], "beta"))
V["TEB_LCZ_LO"], V["TEB_LCZ_HI"] = f2(core(T["lcz"], "beta_ci95")[0]), f2(core(T["lcz"], "beta_ci95")[1])
V["TEB_R_BASE"] = f2(core(T["baseline"], "r")); V["TEB_R_LCZ"] = f2(core(T["lcz"], "r"))
V["TEB_B_LCZALB"] = f2(core(T["lcz_alb"], "beta")); V["TEB_S_LCZALB"] = f2(core(T["lcz_alb"], "sd_ratio"))
V["TEB_B_BEST"] = f2(core(T["lcz_alb_precip"], "beta"))
V["CLM_B_LCZ"] = f2(core(C["r9lcz"], "beta"))
V["CLM_LCZ_LO"], V["CLM_LCZ_HI"] = f2(core(C["r9lcz"], "beta_ci95")[0]), f2(core(C["r9lcz"], "beta_ci95")[1])
V["CLM_B_LCZALB"] = f2(core(C["r9lczalb"], "beta")); V["CLM_B_BEST"] = f2(core(C["r9best"], "beta"))
lczk = ["lcz", "lcz_alb", "lcz_alb_precip"]
V["TEB_WCR_LCZ_RANGE"] = rng([P["TEB"][k]["core16"]["wcr_p_lower"] for k in lczk])
V["TEB_B19_LCZ_RANGE"] = rng([T[k]["metrics"]["all19"]["beta"] for k in lczk])
V["TEB_WCR19_LCZ_RANGE"] = rng([P["TEB"][k]["all19"]["wcr_p_lower"] for k in lczk])
V["TEB_WCR18_LCZ_RANGE"] = rng([P["TEB"][k]["all18_mpls_once"]["wcr_p_lower"] for k in lczk])
V["TEB_WCR17_LCZ_RANGE"] = rng([P["TEB"][k]["excl_mpls17"]["wcr_p_lower"] for k in lczk])
assert max(P["TEB"][k]["all19"]["wcr_p_lower"] for k in lczk) < 0.05
assert min(P["TEB"][k]["excl_mpls17"]["wcr_p_lower"] for k in lczk) > 0.05
mb = [core(T[k], "mbe") for k in lczk]
V["TEB_MBE_LCZ_RANGE"] = f"$+{min(mb):.1f}$ to $+{max(mb):.1f}$"
for k in lczk:
    assert min(T[k]["per_site_dtsa"].values()) > 0, k
PD = json.load(open(R / "review9_paired_config_diff.json", encoding="utf-8"))
low = ["probe_TC_half", "probe_TI_half", "probe_ROOF_light"]
V["TEB_PRL_RMIN"] = f2(min(core(T[k], "r") for k in low)); V["TEB_PRL_RMAX"] = f2(max(core(T[k], "r") for k in low))
V["TEB_B_RL"] = f2(core(T["probe_ROOF_light"], "beta"))
prl = P["TEB"]["probe_ROOF_light"]["core16"]["wcr_p_lower"]
assert prl > 0.05
V["TEB_WCR_RL"] = f2(prl)
drl = PD["TEB"]["probe_ROOF_light"]["core16"]["beta"]
assert drl["ci95"][0] < 0 < drl["ci95"][1]
sgn2 = lambda x: (f"+{x:.2f}" if x >= 0 else f"$-${abs(x):.2f}")
V["TEB_DB_RL"], V["TEB_DB_RL_LO"], V["TEB_DB_RL_HI"] = sgn2(drl["point"]), f2(drl["ci95"][0]), f2(drl["ci95"][1])
for vk in ("core16", "excl_mpls17", "all19"):
    assert PD["TEB"]["lcz"][vk]["beta"]["ci95"][0] > 0, vk
dlz = PD["TEB"]["lcz"]["core16"]["beta"]
V["TEB_DB_LCZ"], V["TEB_DB_LCZ_LO"], V["TEB_DB_LCZ_HI"] = sgn2(dlz["point"]), f2(dlz["ci95"][0]), f2(dlz["ci95"][1])
dcl = PD["CLMU5"]["r9lcz"]["core16"]["beta"]
assert dcl["ci95"][0] < 0 < dcl["ci95"][1]
V["CLM_DB_LCZ"], V["CLM_DB_LCZ_LO"], V["CLM_DB_LCZ_HI"] = sgn2(dcl["point"]), f2(dcl["ci95"][0]), f2(dcl["ci95"][1])
cpk = [k for k in C if k.startswith("r9p_") and "metrics" in C[k]]
if len(cpk) == 5:
    cb = [core(C[k], "beta") for k in cpk]
    V["CLM_PROBE_SENT"] = (" The five analogous changes of CLM-Urban's default materials at all 19"
                           f" records leave its core slope between {f2(min(cb))} and {f2(max(cb))}"
                           f" (default {f2(core(C['baseline'], 'beta'))}).")
else:
    V["CLM_PROBE_SENT"] = ""
dl = [C["r9lcz"]["per_site_dtsa"][s] - C["baseline"]["per_site_dtsa"][s] for s in C["baseline"]["per_site_dtsa"]]
assert min(dl) > 0, "CLM LCZ does not warm every record"
V["CLM_L_DMIN"], V["CLM_L_DMAX"] = f2(min(dl)), f2(max(dl))
sgn = lambda x: (f"$+{x:.2f}$" if x >= 0 else f"$-{abs(x):.2f}$")
V["CLM_MBE_BASE"] = sgn(core(C["baseline"], "mbe")); V["CLM_MBE_LCZ"] = sgn(core(C["r9lcz"], "mbe"))
V["CLM_S_BASE"] = f2(core(C["baseline"], "sd_ratio")); V["CLM_S_LCZ"] = f2(core(C["r9lcz"], "sd_ratio"))
assert core(C["r9lcz"], "P_beta_ge_lam_bound") < core(C["baseline"], "P_beta_ge_lam_bound")
pl = P["CLMU5"]["r9lcz"]["core16"]
V["CLM_WCR_LCZ"] = f"{pl['wcr_p_lower']:.3f}"
V["CLM_WCRCI_LO"], V["CLM_WCRCI_HI"] = f2(pl["wcr_ci95"][0]), f2(pl["wcr_ci95"][1])
assert pl["wcr_ci95"][1] < pl["lambda_bound"], "CLM LCZ WCR interval reaches the bound"
SP = json.load(open(R / "paper_stats_v1.json", encoding="utf-8"))["per_site"]
core_s = [s for s in SP if not s.startswith("US-Minneapolis") and s != "PL-Lipowa"]
bb = {s: SP[s]["clmu_lwup_bias"] for s in core_s}; lb = {s: C["r9lcz"]["per_site_lwup_bias"][s] for s in core_s}
V["CLM_MAB_BASE"] = f"{sum(abs(v) for v in bb.values()) / 16:.1f}"
V["CLM_MAB_LCZ"] = f"{sum(abs(v) for v in lb.values()) / 16:.1f}"
V["CLM_N_IMPR"] = str(sum(abs(lb[s]) < abs(bb[s]) for s in core_s))
txt = (HERE / "text_44.tmpl").read_text(encoding="utf-8")
for k, v in V.items():
    txt = txt.replace(f"«{k}»", v)
left = re.findall("«([A-Z0-9_]+)»", txt)
(HERE / "text_44.tex").write_text(txt, encoding="utf-8", newline="\n")
for k, v in V.items():
    print(f"{k:22s} {v}")
print("UNFILLED:", left if left else "none")
