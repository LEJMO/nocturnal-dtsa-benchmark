# -*- coding: utf-8 -*-
"""Write the review-9 LaTeX tables from the result files (no number is typed by hand).

  tableS5_error_budget.tex   per-record random error budget + lambda estimates   (Supp. S13)
  tableS6_lcz.tex            dominant LCZ and the material values assigned       (Supp. S14)
  tableS7_protocol_records.tex  per-record offsets under the protocol experiments (Supp. S14)
  tableS8_view.tex           radiometer-view reconstruction per record           (Supp. S15)
  table7_protocol.tex        cross-site metrics under every protocol experiment   (main text)
Run after a4_inference.py, teb_campaigns_eval.py, clmu_campaigns_eval.py, a6_view_reconstruction.py.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TAB = ROOT / "paper/manuscript_gmd/tables"
R = ROOT / "results"


def m(x, nd=2, plus=False):
    """Number with a typographic minus."""
    if round(x, nd) == 0:
        x = 0.0
    s = f"{x:+.{nd}f}" if plus else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def table_s5():
    d = json.load(open(R / "review9_a4_inference.json", encoding="utf-8"))
    pc = d["per_record_components"]
    order = sorted(pc, key=lambda s: s)
    rows = []
    for s in order:
        v = pc[s]
        rows.append(f"{s} & {v['n_nights']} & {v['rho1']:.2f} & {v['se_K']:.2f} & {v['calib_central_K']:.2f} & "
                    f"{m(v['dTdeps'], 1)} & {v['total_central_K']:.2f} & {v['placement_K']:.2f} \\\\")
    lam = []
    for vk, lab in (("core16", "Core (16)"), ("excl_mpls17", "17 records"), ("all18_mpls_once", "18 records$^{c}$"),
                    ("all19", "19 records")):
        b = d["sets"][vk]
        lb = b["lambda_budget"]
        lam.append(f"{lab} & {b['s_o']:.2f} & {b['lambda_bound']:.2f} & {m(lb['low']['lambda_hat'])} & "
                   f"{m(lb['central']['lambda_hat'])} & {m(lb['high']['lambda_hat'])} & {m(lb['central_place']['lambda_hat'])} \\\\")
    wrows = []
    for vk, lab in (("core16", "Core (16)"), ("excl_mpls17", "17 records"), ("all18_mpls_once", "18 records$^{c}$"),
                    ("all19", "19 records")):
        b = d["sets"][vk]
        for sch, nm in (("TEB", "TEB"), ("CLMU5", "CLM-Urban")):
            q = b["models"][sch]
            t = q["wcr_tests_H0_beta_eq_lambda"]["bound"]
            pc_ = q["beta_ci95"]; wc = q["wcr_ci95_beta"]
            wrows.append(f"{lab if sch == 'TEB' else ''} & {nm} & {q['beta']:.2f} & [{m(pc_[0])}, {m(pc_[1])}] & "
                         f"[{m(wc[0])}, {m(wc[1])}] & {q['P_beta_ge_bound']:.3f} & {t['p_lower']:.3f} & "
                         f"{q['P_sdr_ge_sqrt_bound']:.2f} \\\\")
    wtab = r"""(c) Slope against the bound: pairs city-cluster bootstrap and restricted wild cluster bootstrap (WCR)\\[2pt]
\begin{tabular}{llrcccrr}
\toprule
Record set & Scheme & $\hat\beta_{m|o}$ & Pairs 95\,\% CI & WCR 95\,\% CI & $P(\hat\beta\ge\lambda)$ & WCR $p$ & $P(s_m/s_o\ge\sqrt{\lambda})$ \\
\midrule
""" + "\n".join(wrows) + r"""
\bottomrule
\end{tabular}
"""
    tex = r"""\begin{table}[!tbp]
\centering\footnotesize
\caption{Random error budget of the observed record means, the perfect-model reference it implies, and the slope tested against the reference.}
\label{tab:budget}
\setlength{\tabcolsep}{3pt}
(a) Per-record components (1$\sigma$, K, central level)\\[2pt]
\begin{tabular}{lrrrrrrr}
\toprule
Record & Nights & $\rho_1$ & Sampling & Calibration & $\partial\overline{\Delta T_{s-a}}/\partial\varepsilon$ & Total & Placement$^{a}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}\\[6pt]
(b) Perfect-model reference $\hat\lambda=1-\overline{\sigma_i^{2}}/s_o^{2}$ by budget level$^{b}$\\[2pt]
\begin{tabular}{lrrrrrr}
\toprule
Record set & $s_o$ (K) & Bound $r^2(o,a)$ & Low & Central & High & Central + placement \\
\midrule
""" + "\n".join(lam) + r"""
\bottomrule
\end{tabular}\\[6pt]
""" + wtab + r"""
\par\smallskip\raggedright\scriptsize
Sampling: standard error of the record mean from nightly means, inflated by $\sqrt{(1+\rho_1)/(1-\rho_1)}$ for the lag-1 autocorrelation $\rho_1$ of consecutive nights. Calibration: 1\,\% of the record's mean nocturnal LW$_{\uparrow}$ (central level). $\partial\overline{\Delta T_{s-a}}/\partial\varepsilon$: change of the record-mean offset per unit emissivity (K), multiplied by $\sigma_\varepsilon$. Total: root sum of squares of sampling, calibration, emissivity ($\sigma_\varepsilon=0.02$) and air-temperature (0.2~K) terms.
$^{a}$~Horizontal-placement scenario of Sect.~S5 (Adderley et al., 2015), not part of the central total.
$^{b}$~Low: calibration 1.5~W\,m$^{-2}$, $\sigma_\varepsilon=0.01$, 0.1~K; central: 1\,\% of reading, 0.02, 0.2~K; high: 2\,\% of reading, 0.03, 0.3~K. A value below the bound is not admissible (Sect.~S13).
$^{c}$~The two Minneapolis records, which share one radiometer, averaged into one.
In (c), $\lambda$ is the bound of (b); pairs: 100\,000 city-cluster draws; WCR: six-point weights, cluster-robust standard errors, 99\,999 draws, one-sided $p$ for $\hat\beta<\lambda$, interval by inversion of the two-sided test on a 0.01 grid.
\end{table}
"""
    (TAB / "tableS5_error_budget.tex").write_text(tex, encoding="utf-8", newline="\n")


def table_s6():
    d = json.load(open(ROOT / "analysis/review9_2026-11-30/lcz_params_sun2025.json", encoding="utf-8"))
    T = d["table"]
    names = {1: "compact high-rise", 2: "compact mid-rise", 3: "compact low-rise", 5: "open mid-rise",
             6: "open low-rise", 8: "large low-rise"}
    by = {}
    for s, v in d["sites"].items():
        by.setdefault(v["dominant_lcz"], []).append((s, v["dominant_pct"]))
    rows = []
    # 2026-12-09: the site lists are wrapped at three records per line; one line per class ran
    # up to 272 pt past the text width and pushed the last column off the page.
    PER_LINE = 3
    for k in sorted(by):
        i = k - 1
        items = [f"{s} ({p:.0f}\\,\\%)" for s, p in sorted(by[k])]
        chunks = [items[j:j + PER_LINE] for j in range(0, len(items), PER_LINE)]
        site_rows = "\n".join(
            f"\\multicolumn{{9}}{{l}}{{\\quad {', '.join(c)}{',' if n < len(chunks) - 1 else ''}}} \\\\"
            for n, c in enumerate(chunks))
        rows.append(f"LCZ {k} ({names[k]}) & {T['TK_ROOF'][i]:.2f} & {T['CV_ROOF_MJ'][i]:.2f} & {T['THICK_ROOF'][i]:.2f} & "
                    f"{T['TK_WALL'][i]:.2f} & {T['CV_WALL_MJ'][i]:.2f} & {T['THICK_WALL'][i]:.2f} & "
                    f"{T['EM_ROOF'][i]:.2f}/{T['EM_WALL'][i]:.2f}/{T['EM_IMPROAD'][i]:.2f} & {T['NLEV_IMPROAD_tableA3'][i]} \\\\\n"
                    + site_rows)
    tex = r"""\begin{table}[!tbp]
\centering\footnotesize
\caption{Dominant local climate zone of each record and the facet materials assigned in the site-specific-material experiment.}
\label{tab:lcz}
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lrrrrrrcc}
\toprule
 & \multicolumn{3}{c}{Roof} & \multicolumn{3}{c}{Wall} & $\varepsilon$ & Road \\
LCZ & $k$ & $C$ & $d$ & $k$ & $C$ & $d$ & roof/wall/road & layers \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\raggedright\scriptsize
$k$: thermal conductivity (W\,m$^{-1}$\,K$^{-1}$); $C$: volumetric heat capacity (MJ\,m$^{-3}$\,K$^{-1}$); $d$: total thickness (m). Impervious road: $k=0.80$, $C=1.80$ in every class, applied to the number of road layers listed. Values from Table~A3 of Sun et al.\ (2025) as hard-coded in the authors' notebook (envdes/code\_CESM\_LCZ; the notebook gives three road layers for LCZ~5 where the published table gives two, and we follow the table). The percentage after each record is the dominant class's share of the 500~m circle (Sun et al., 2025, Table~A1).
\end{table}
"""
    (TAB / "tableS6_lcz.tex").write_text(tex, encoding="utf-8", newline="\n")


def table_s7():
    d = json.load(open(R / "review9_a6_view.json", encoding="utf-8"))
    rows = []
    for s in sorted(d["TEB"]["per_record"]):
        t = d["TEB"]["per_record"][s]
        c = d.get("CLMU5", {}).get("per_record", {}).get(s, {})
        if t.get("status") != "ok":
            rows.append(f"{s} & {t['z_over_H']:.2f} & \\multicolumn{{7}}{{l}}{{radiometer below roof level; not reconstructed}} \\\\")
            continue
        def blk(q):
            if q.get("status") != "ok":
                return "-- & -- & --"
            return f"{q['w_min']:.2f}--{q['w_max']:.2f} & {m(q['roof_minus_canyon_K'], 1, True)} & {m(q['delta_min_K'])}/{m(q['delta_max_K'], 2, True)}"
        rows.append(f"{s} & {t['z_over_H']:.2f} & {t['f_roof']:.2f} & {blk(t)} & {blk(c)} \\\\")
    tex = r"""\begin{table}[!tbp]
\centering\footnotesize
\caption{Radiometer-view reconstruction of the modelled nocturnal offset at each record's radiometer height.}
\label{tab:view}
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{lrrcccccc}
\toprule
 & & & \multicolumn{3}{c}{TEB} & \multicolumn{3}{c}{CLM-Urban} \\
\cmidrule(lr){4-6}\cmidrule(lr){7-9}
 & & & $w$ & Roof$-$canyon & $\Delta$ & $w$ & Roof$-$canyon & $\Delta$ \\
Record & $z/H$ & $f_{\mathrm{roof}}$ & range & (K) & (K) & range & (K) & (K) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\raggedright\scriptsize
$z/H$: radiometer height over mean building height, the air-temperature height except at the two records where the radiometer height is documented (Sect.~S5); $f_{\mathrm{roof}}$: TEB roof plan fraction; $w$: cosine-weighted roof share of the radiometer view over all horizontal positions in the scheme's 2-D canyon geometry (its position average equals the plan fraction); Roof$-$canyon: record-mean offset of the roof-only minus the canyon-only flux; $\Delta$: smallest and largest departure of the radiometer-equivalent record-mean offset from the tile value.
\end{table}
"""
    (TAB / "tableS8_view.tex").write_text(tex, encoding="utf-8", newline="\n")


def table_s7p():
    teb = json.load(open(R / "review9_teb_campaigns.json", encoding="utf-8"))
    clm = json.load(open(R / "review9_clmu_campaigns.json", encoding="utf-8"))
    sp = json.load(open(R / "paper_stats_v1.json", encoding="utf-8"))["per_site"]
    lcz = json.load(open(ROOT / "analysis/review9_2026-11-30/lcz_params_sun2025.json", encoding="utf-8"))["sites"]
    tk = ["baseline", "precip", "lcz", "lcz_alb", "lcz_alb_precip"]
    ck = ["baseline", "r9precip", "r9lcz", "r9lczalb", "r9best"]
    rows = []
    for s_ in sorted(sp, key=lambda x: sp[x]["dtsa_std"]):
        t = [m(teb[k]["per_site_dtsa"][s_], 2, True) for k in tk]
        c = [m(clm[k]["per_site_dtsa"][s_], 2, True) if k in clm and s_ in clm[k]["per_site_dtsa"] else "--" for k in ck]
        rows.append(f"{s_} & {lcz[s_]['dominant_lcz']} & {m(sp[s_]['dtsa_std'], 2, True)} & " + " & ".join(t) + " & " + " & ".join(c) + " \\\\")
    tex = r"""\begin{table*}[!tbp]
\centering
\caption{Record-mean nocturnal offset (K) of both schemes under the protocol experiments, records ordered by the observed offset.}
\label{tab:protorec}
\scriptsize
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{lcr|rrrrr|rrrrr}
\toprule
 & & & \multicolumn{5}{c|}{TEB} & \multicolumn{5}{c}{CLM-Urban} \\
Record & LCZ & Obs. & Base & Precip. & LCZ & +alb. & +alb.+P & Base & Precip. & LCZ & +alb. & +alb.+P \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\raggedright
Base: default materials; Precip.: complete observed precipitation; LCZ: facet materials of the dominant local climate zone (Table~S6); +alb.: with the observed albedo; +alb.+P: with the observed albedo and complete precipitation.
\end{table*}
"""
    (TAB / "tableS7_protocol_records.tex").write_text(tex, encoding="utf-8", newline="\n")


CFG = [("baseline", "Baseline (default materials)"), ("albedo", "Observed albedo"),
       ("precip", "Complete precipitation"), ("lcz", "LCZ materials"),
       ("lcz_alb", "LCZ materials + albedo"), ("lcz_alb_precip", "LCZ + albedo + precipitation")]
CLM_KEY = {"baseline": "baseline", "albedo": "albedo", "precip": "r9precip", "lcz": "r9lcz",
           "lcz_alb": "r9lczalb", "lcz_alb_precip": "r9best"}


def table7():
    teb = json.load(open(R / "review9_teb_campaigns.json", encoding="utf-8"))
    clm = json.load(open(R / "review9_clmu_campaigns.json", encoding="utf-8"))
    pinf = json.load(open(R / "review9_protocol_inference.json", encoding="utf-8"))

    def cells(blk, inf):
        if blk is None or "metrics" not in blk:
            return "\\multicolumn{5}{c}{not run}"
        c = blk["metrics"]["core16"]; a = blk["metrics"]["all19"]
        p = inf["core16"]["wcr_p_lower"] if inf else float("nan")
        return (f"{c['sd_ratio']:.2f} & {m(c['r'])} & {c['beta']:.2f} [{m(c['beta_ci95'][0])}, {m(c['beta_ci95'][1])}] & "
                f"{c['P_beta_ge_lam_bound']:.2f}/{p:.2f} & {a['beta']:.2f}")
    rows = []
    for k, lab in CFG:
        tb = teb.get(k); cb = clm.get(CLM_KEY[k])
        ti = pinf.get("TEB", {}).get(k); ci_ = pinf.get("CLMU5", {}).get(CLM_KEY[k])
        rows.append(f"{lab} & {cells(tb, ti)} & {cells(cb, ci_)} \\\\")
    # uniform TEB perturbations: range over the six
    pr = [teb[k]["metrics"]["core16"]["beta"] for k in teb if k.startswith("probe_")]
    pr19 = [teb[k]["metrics"]["all19"]["beta"] for k in teb if k.startswith("probe_")]
    cp = [k for k in clm if k.startswith("r9p_") and "metrics" in clm[k]]
    if cp:
        c16 = [clm[k]["metrics"]["core16"]["beta"] for k in cp]
        c19 = [clm[k]["metrics"]["all19"]["beta"] for k in cp]
        ccell = f"\\multicolumn{{2}}{{c}}{{}} & {min(c16):.2f}--{max(c16):.2f} & & {min(c19):.2f}--{max(c19):.2f}"
    else:
        ccell = "\\multicolumn{5}{c}{five-site probe only}"
    rows.append(f"Uniform perturbations ({len(pr)}/{len(cp) if cp else 0}) & \\multicolumn{{2}}{{c}}{{}} & {min(pr):.2f}--{max(pr):.2f} & & "
                f"{min(pr19):.2f}--{max(pr19):.2f} & {ccell} \\\\")
    lam_c = teb["baseline"]["metrics"]["core16"]["lambda_bound"]
    lam_a = teb["baseline"]["metrics"]["all19"]["lambda_bound"]
    tex = r"""\begin{table*}[!tbp]
\centering
\caption{Cross-site metrics of both schemes under the protocol experiments of Sect.~\ref{sec:constrained}.}
\label{tab:protocol}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lccccc|ccccc}
\toprule
 & \multicolumn{5}{c|}{TEB} & \multicolumn{5}{c}{CLM-Urban} \\
Configuration & $s_m/s_o$ & $r$ & $\hat\beta_{m|o}$ [95\,\% CI] & $P$/WCR $p$ & $\hat\beta_{19}$ & $s_m/s_o$ & $r$ & $\hat\beta_{m|o}$ [95\,\% CI] & $P$/WCR $p$ & $\hat\beta_{19}$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\raggedright
Metrics of Eq.~(\ref{eq:metrics}) in the conservative core (16 records) with city-cluster bootstrap 95\,\% CIs (100\,000 draws); $P$: bootstrap frequency of $\hat\beta_{m|o}\ge\lambda$ for the perfect-model bound $\lambda=""" + f"{lam_c:.2f}" + r"""$; WCR $p$: one-sided restricted wild cluster bootstrap $p$ for $\hat\beta_{m|o}<\lambda$ (Sect.~\ref{sec:stats}); $\hat\beta_{19}$: slope on all 19 records (bound $""" + f"{lam_a:.2f}" + r"""$). LCZ: facet materials of each record's dominant local climate zone (Supplement Table~S6). Uniform perturbations: range of the core and 19-record slopes over the one-at-a-time changes of the default materials applied at all records, six in TEB and five in CLM-Urban (Sect.~\ref{sec:constrained}).
\end{table*}
"""
    (TAB / "table7_protocol.tex").write_text(tex, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    which = sys.argv[1:] or ["s5", "s6", "s7"]
    if "t7" in which: table7()
    if "s7p" in which: table_s7p()
    if "s5" in which: table_s5()
    if "s6" in which: table_s6()
    if "s7" in which: table_s7()
    print("tables written:", which)
