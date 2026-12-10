# -*- coding: utf-8 -*-
"""Table S9: slope tests against the perfect-model reference with its own uncertainty, for every
protocol experiment. Reads results/review10_lambda_joint.json (lambda_joint_inference.py); writes
paper/manuscript_gmd/tables/tableS9_lambda_joint.tex."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "results/review10_lambda_joint.json", encoding="utf-8"))
LAB = {
    "TEB": [("baseline", "Default materials"), ("albedo", "Observed albedo"), ("precip", "Complete precipitation"),
            ("lcz", "LCZ materials"), ("lcz_alb", "LCZ + albedo"), ("lcz_alb_precip", "LCZ + albedo + precipitation"),
            ("probe_TC_half", "Conductivity $\\times0.5$"), ("probe_TC_double", "Conductivity $\\times2$"),
            ("probe_TI_half", "Heat capacity $\\times0.5$"), ("probe_TI_double", "Heat capacity $\\times2$"),
            ("probe_ROOF_light", "Lightweight roof"), ("probe_EMIS_low", "Emissivity $-0.03$")],
    "CLMU5": [("baseline", "Default materials"), ("albedo", "Observed albedo"), ("r9precip", "Complete precipitation"),
              ("r9lcz", "LCZ materials"), ("r9lczalb", "LCZ + albedo"), ("r9best", "LCZ + albedo + precipitation"),
              ("r9p_TK_half", "Conductivity $\\times0.5$"), ("r9p_TK_double", "Conductivity $\\times2$"),
              ("r9p_CV_half", "Heat capacity $\\times0.5$"), ("r9p_CV_double", "Heat capacity $\\times2$"),
              ("r9p_EMIS_low", "Emissivity $-0.03$")],
}


def f(x, nd=3):
    s = f"{x:.{nd}f}"
    return s.replace("-", "$-$")


def p(x):
    return "$<$0.001" if x < 0.0005 else f(x)


core, a19 = d["TEB"]["baseline"]["core16"], d["TEB"]["baseline"]["all19"]
rows = []
for sch, name in (("TEB", "TEB"), ("CLMU5", "CLM-Urban")):
    rows.append(f"\\multicolumn{{11}}{{l}}{{\\emph{{{name}}}}} \\\\")
    for key, lab in LAB[sch]:
        c, a = d[sch][key]["core16"], d[sch][key]["all19"]
        rows.append(" & ".join([lab, f(c["beta"], 2), p(c["P_beta_ge_lam_fixed"]), p(c["P_beta_ge_lam_joint"]),
                                p(c["wcr_p_lower_bound"]), p(c["wcr_p_lower_central"]),
                                f(a["beta"], 2), p(a["P_beta_ge_lam_fixed"]), p(a["P_beta_ge_lam_joint"]),
                                p(a["wcr_p_lower_bound"]), p(a["wcr_p_lower_central"])]) + " \\\\")
lc, la = core["lambda_bound_ci95"], a19["lambda_bound_ci95"]
tex = r"""\begin{table}[!tbp]
\centering
\caption{Slope of every protocol experiment tested against the perfect-model reference, with the reference's own sampling uncertainty.}
\label{tab:lambdajoint}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccccccccc}
\toprule
 & \multicolumn{5}{c}{Conservative core (16 records)} & \multicolumn{5}{c}{All 19 records} \\
Configuration & $\hat\beta_{m|o}$ & $P$ & $P_{\mathrm{joint}}$ & $p_{\mathrm{bound}}$ & $p_{\mathrm{central}}$ & $\hat\beta_{m|o}$ & $P$ & $P_{\mathrm{joint}}$ & $p_{\mathrm{bound}}$ & $p_{\mathrm{central}}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\raggedright
""" + (f"$P$: city-cluster bootstrap frequency (100\\,000 draws) of $\\hat\\beta_{{m|o}}\\ge r^2(o,a)$ with the bound fixed at "
       f"its point estimate ({core['lambda_bound']:.2f} in the core, {a19['lambda_bound']:.2f} on all 19 records); "
       f"$P_{{\\mathrm{{joint}}}}$: the same with $r^2(o,a)$ recomputed in every resample (95\\,\\% interval of the bound "
       f"[{lc[0]:.2f}, {lc[1]:.2f}] in the core, [{la[0]:.2f}, {la[1]:.2f}] on all 19 records); $p_{{\\mathrm{{bound}}}}$ and "
       f"$p_{{\\mathrm{{central}}}}$: one-sided restricted wild cluster bootstrap $p$ for $\\hat\\beta_{{m|o}}<\\lambda$ at the "
       f"bound and at the central level of the error budget ($\\hat\\lambda={core['lambda_central']:.2f}$ in the core, "
       f"{a19['lambda_central']:.2f} on all 19 records; Table~\\ref{{tab:budget}}). The 17- and 18-record sets are in the "
       f"archived results file.") + "\n\\end{table}\n"
(ROOT / "paper/manuscript_gmd/tables/tableS9_lambda_joint.tex").write_text(tex, encoding="utf-8", newline="\n")
print("wrote tableS9_lambda_joint.tex,", len(rows), "rows")
