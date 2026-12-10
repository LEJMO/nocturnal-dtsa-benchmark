"""Deterministic generator for the GMD manuscript figures (derived from the v29 generator).

GMD changes (review 9, 2026-11-30): panels carry "(a)", "(b)" labels as the Copernicus
manuscript-preparation rules require ("Labels of panels must be included with brackets around
letters being lower case"); the second scheme is labelled CLM-Urban throughout; Fig. 3 shows
the core-16 least-squares fits and the perfect-model reference; Fig. 7 shows the reference.

ONE script, ONE style module (scripts/pubstyle.py), ONE data source
(results/paper_stats_v1.json + paper/manuscript_dtsa/tables/site_master_table.csv).

INVARIANTS enforced here:
  * Every plotted number is a DIRECT READ from paper_stats_v1.json (or the
    site_master_table.csv, which is itself derived from the same run). No
    statistic (r, slope, span, envelope, LOO R2) is recomputed in this script.
    The only in-script arithmetic is geometric line placement: an OLS line is
    drawn through the data centroid (mean albedo, mean dTsa) using the slope
    that is READ from the stats file, and the slope-CI fan uses the READ CI
    bounds. Means are a plotting convenience, not a re-estimated statistic.
  * NO titles are drawn inside any image; captions live in LaTeX. Panel letters are
    drawn because the journal requires them (this overrides the project figure rule
    for the GMD submission only).
    figures_README.md maps every panel to its intended caption bullets.
  * The word "first" never appears. US-Minneapolis1/2 carry the HEIGHT-MISMATCH
    flag (radiometer 2 m vs Tair 40 m) and are visually flagged everywhere.
  * PL-Lipowa (+6.1 K, roof-canyon FOV composition caveat) is annotated, never folded
    into an unqualified headline span.

Output: F1..F7 as {stem}.pdf and {stem}.png at 300+ dpi into this directory.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve()
FIGDIR = HERE.parent                       # paper/manuscript_dtsa/figures
ROOT = HERE.parents[3]                     # project root
sys.path.insert(0, str(ROOT / "scripts"))
import pubstyle as ps                       # noqa: E402
import matplotlib.pyplot as _plt
_plt.rcParams.update({"font.size":8.0,"axes.labelsize":8.0,"xtick.labelsize":7.2,"ytick.labelsize":7.2,"legend.fontsize":7.0})

STATS_PATH = ROOT / "results" / "paper_stats_v1.json"

# ----------------------------------------------------------------------------
# Load the single source of truth
# ----------------------------------------------------------------------------
with open(STATS_PATH, "r", encoding="utf-8") as fh:
    S = json.load(fh)

PS = S["per_site"]
META = S["meta"]
HMISS = set(META["height_mismatch_sites"])          # {US-Minneapolis1, US-Minneapolis2}
K_PER_WM2 = META["K_per_Wm2"]

# Deterministic site ordering helpers -----------------------------------------
SITES = list(PS.keys())


def sorted_by(key, reverse=False):
    return sorted(SITES, key=lambda s: PS[s][key], reverse=reverse)


def short(site: str) -> str:
    """Compact axis label; keep country-code so sites stay identifiable."""
    return site


def panel(ax, letter, x=-0.13, y=1.02):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=8.5,
            va="bottom", ha="left", color="black")


def save(fig, stem: str):
    for ext in ("pdf", "png"):
        # 2026-12-10: no creation date in the PDF, so a re-run gives the same bytes
        fig.savefig(FIGDIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)


ps.apply()
# GMD figure rules (2026-12-09 figure check): one font family per figure, so the math text is set in
# Arial as well (pubstyle keeps DejaVu math for the other manuscripts). No fallback font: a glyph
# missing from Arial must fail loudly rather than pull a second family into the PDF.
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.fallback": None})

C = ps.C
COL_OBS = C["dark"]
COL_TEB = C["hero"]        # TEB always hero blue
COL_CLMU = C["orange"]     # CLMU5 always orange
COL_BAND = C["light"]
COL_FLAG = C["verm"]       # flag accent (Minneapolis / thresholds)


# ============================================================================
# F1 - per-site nocturnal dTsa, ranked (19 sites)
# ============================================================================
def fig1():
    order = sorted_by("dtsa_std")                 # ascending: coolest surface first
    vals = [PS[s]["dtsa_std"] for s in order]
    y = np.arange(len(order))

    core = S["headline_obs"]["variants"]["excl_mpls_lipowa"]
    core_lo, core_hi = core["span_min"], core["span_max"]   # -2.17 .. +1.19 K

    fig, ax = plt.subplots(figsize=(ps.W_DOUBLE, 5.0))

    # conservative-core span band (excl. both Minneapolis + Lipowa, n=16)
    ax.axvspan(core_lo, core_hi, color=COL_BAND, zorder=0)
    ax.axvline(0.0, color=C["dark"], lw=0.6, zorder=1)

    for yi, s in zip(y, order):
        v = PS[s]["dtsa_std"]
        flagged = s in HMISS
        ax.barh(yi, v, height=0.68,
                color=("none" if flagged else COL_TEB),
                edgecolor=(COL_FLAG if flagged else COL_TEB),
                hatch=("////" if flagged else None),
                linewidth=(0.9 if flagged else 0.0), zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([short(s) for s in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("Nocturnal surface–air temperature offset "
                  r"$\overline{\Delta T_{s-a}}$ (K)")

    # annotations (2026-12-09: placed in the empty right-hand field so no text crosses a bar)
    li = order.index("PL-Lipowa")
    ax.annotate("PL-Lipowa: radiometer view is a\nroof–canyon composite",
                xy=(PS["PL-Lipowa"]["dtsa_std"], li),
                xytext=(3.1, li - 2.4), fontsize=7.2, va="center", color=C["dark"],
                arrowprops=dict(arrowstyle="-", color=C["dark"], lw=0.5))
    m1, m2 = order.index("US-Minneapolis1"), order.index("US-Minneapolis2")
    ym = (m1 + m2) / 2
    ax.annotate("Minneapolis pair: radiometer at 2 m,\n$T_a$ at 40 m (height-mismatch flag)",
                xy=(0.06, ym), xytext=(1.45, ym), fontsize=7.2, va="center", ha="left",
                color=COL_FLAG, arrowprops=dict(arrowstyle="-", color=COL_FLAG, lw=0.6))
    ax.text(3.1, len(order) * 0.45,
            f"Shaded: conservative core\n(16 records), {core_lo:+.2f} to {core_hi:+.2f} K".replace("-", "−"),
            fontsize=7.2, va="center", ha="left", color=C["dark"])

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "f02_dtsa_ranked")


# ============================================================================
# F2 - CORE: obs dTsa vs midday albedo, all-19 and excl-Mpls
# ============================================================================
def _fan(ax, xs, ys, slope0p1, ci0p1, color):
    """Draw OLS line (slope READ from stats, per 0.1 albedo) through the
    centroid, plus a slope-CI fan using the READ CI bounds."""
    xbar, ybar = float(np.mean(xs)), float(np.mean(ys))
    xg = np.linspace(min(xs) - 0.01, max(xs) + 0.01, 50)

    def line(sl_per_0p1):
        m = sl_per_0p1 / 0.1
        return ybar + m * (xg - xbar)

    lo, hi = line(ci0p1[0]), line(ci0p1[1])
    ax.fill_between(xg, lo, hi, color=color, alpha=0.15, lw=0, zorder=1)
    ax.plot(xg, line(slope0p1), color=color, lw=1.4, zorder=4)


def fig2():
    fig, axes = plt.subplots(1, 2, figsize=(ps.W_DOUBLE, 2.7), sharey=True)

    # 2026-12-10 (review 10, R3): panel (a) is the conservative core of 16 records whose statistics
    # the text quotes (r = -0.77, -2.7 K per 0.1 albedo); panel (b) is all 19 records with the flags.
    variants = [
        ("excl_mpls_lipowa", axes[0], [s for s in SITES if s not in HMISS and s != "PL-Lipowa"]),
        ("all", axes[1], SITES),
    ]
    for vkey, ax, site_list in variants:
        V = S["headline_obs"]["variants"][vkey]
        xs = np.array([PS[s]["albedo"] for s in site_list])
        ys = np.array([PS[s]["dtsa_std"] for s in site_list])
        _fan(ax, xs, ys,
             V["slope_K_per_0p1_albedo"], V["slope_ci95"], COL_TEB)

        for s in site_list:
            x, yv = PS[s]["albedo"], PS[s]["dtsa_std"]
            if s in HMISS:
                ax.scatter(x, yv, s=34, facecolors="none",
                           edgecolors=COL_FLAG, linewidths=1.1, zorder=5)
                if s == "US-Minneapolis1":
                    ax.annotate("×2", xy=(x, yv), xytext=(4, -2),
                                textcoords="offset points", fontsize=7.0,
                                color=COL_FLAG, va="top")
            elif s == "PL-Lipowa":
                ax.scatter(x, yv, s=30, facecolors="none",
                           edgecolors=C["dark"], linewidths=1.0, zorder=5)
            else:
                ax.scatter(x, yv, s=26, color=C["dark"], zorder=5)

        ax.axhline(0.0, color=C["dark"], lw=0.5, zorder=2)
        ax.set_xlabel("Observed midday albedo")
        r = V["pearson_r"]
        pperm = S["cluster_permutation"].get(vkey, {}).get("p_perm")
        txt = f"$r$ = {r:+.2f}"
        if pperm is not None:
            txt += f"\n$p_{{perm}}$ = {pperm:.1e}"
        txt += f"\nslope {V['slope_K_per_0p1_albedo']:.2f} K per 0.1 albedo"
        ax.text(0.96, 0.96, txt.replace("-", "−"), transform=ax.transAxes, fontsize=7.4,
                va="top", ha="right", color=C["dark"])
        n = V["n_sites"]
        cl = V["n_clusters"]
        ax.text(0.04, 0.04, f"n = {n} records, {cl} city clusters",
                transform=ax.transAxes, fontsize=7.2, va="bottom", ha="left",
                color=C["grey"])
        ax.set_xlim(0.068, 0.232)          # same albedo range in both panels
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    axes[0].set_ylabel(r"$\overline{\Delta T_{s-a}}$ (K)")
    # legend for markers (shared)
    handles = [
        plt.Line2D([], [], marker="o", ls="none", color=C["dark"], ms=5,
                   label="Unflagged record"),
        plt.Line2D([], [], marker="o", ls="none", mfc="none",
                   mec=COL_FLAG, mew=1.1, ms=5,
                   label="Minneapolis pair, height-mismatch flag"),
        plt.Line2D([], [], marker="o", ls="none", mfc="none",
                   mec=C["dark"], mew=1.0, ms=5, label="PL-Lipowa, roof–canyon radiometer view"),
    ]
    # 2026-12-09: figure-level legend above both panels (an axes legend widened the layout)
    fig.legend(handles=handles, loc="upper left", fontsize=7.0, ncol=2, frameon=False,
               bbox_to_anchor=(0.07, 1.0), columnspacing=1.6)
    panel(axes[0], "a", x=-0.20, y=1.0); panel(axes[1], "b", x=-0.06, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "f03_core_albedo")


# ============================================================================
# F3 - model vs obs dTsa (1:1), TEB + CLMU5 clouds
# ============================================================================
def fig3():
    # 2026-12-09: the slope table and the legend sit beside the square scatter (they used to sit inside
    # and below it in a monospace font), so the figure prints at full text width with one font family.
    FW, FH = 5.9, 3.15
    fig = plt.figure(figsize=(FW, FH))
    side = 2.45                                            # inches, square data area
    ax = fig.add_axes([0.50 / FW, 0.42 / FH, side / FW, side / FH])
    axT = fig.add_axes([3.25 / FW, 0.08 / FH, (FW - 3.30) / FW, (FH - 0.16) / FH])
    axT.axis("off"); axT.set_xlim(0, 1); axT.set_ylim(0, 1)

    obs = np.array([PS[s]["dtsa_std"] for s in SITES])
    teb = np.array([PS[s]["teb_dtsa"] for s in SITES])
    clmu = np.array([PS[s]["clmu_dtsa"] for s in SITES])

    lims = [-3.6, 6.6]
    ax.plot(lims, lims, ls="--", color=C["grey"], lw=0.9, zorder=1)

    # flagged records (Minneapolis height mismatch, Lipowa FOV) = open markers;
    # marker shape distinguishes the schemes in addition to colour
    for arr, col, mk in ((teb, COL_TEB, "o"), (clmu, COL_CLMU, "^")):
        for s, xv, yv in zip(SITES, obs, arr):
            flagged = (s in HMISS) or (s == "PL-Lipowa")
            ax.scatter(xv, yv, s=30, marker=mk,
                       facecolors=("none" if flagged else col),
                       edgecolors=col, linewidths=(1.0 if flagged else 0.0),
                       zorder=4)
    # legend proxies
    # v29 (supervisor): the flagged records are drawn as open markers in each
    # scheme's own colour, so the legend shows exactly those markers.
    ax.scatter([], [], s=30, marker="o", color=COL_TEB, label="TEB")
    ax.scatter([], [], s=30, marker="^", color=COL_CLMU, label="CLM-Urban")
    ax.scatter([], [], s=30, marker="o", facecolors="none",
               edgecolors=COL_TEB, linewidths=1.0,
               label="TEB, flagged record")
    ax.scatter([], [], s=30, marker="^", facecolors="none",
               edgecolors=COL_CLMU, linewidths=1.0,
               label="CLM-Urban, flagged record")

    # Report the slope in ALL THREE record sets, not just the full sample: the
    # full-sample CLM-Urban value is the one driven by the flagged Minneapolis
    # pair, and foregrounding it alone overstates the scheme difference.
    # v27: the conservative core leads (supervisor A-5); SUEWS removed (A-4).
    AOD = S["amplitude_ordering_decomposition"]
    HV = S["headline_obs"]["variants"]
    # table beside the scatter: three rules, proportional Arial, columns right-aligned
    fs = 6.8
    xL, xT, xC, xR = 0.0, 0.585, 0.805, 1.0
    yy = 0.985
    axT.text(xL, yy, "Observed-aligned slope ($r$)", fontsize=fs, va="top", ha="left", color=C["dark"], transform=axT.transAxes)
    yy -= 0.085
    axT.plot([0, 1], [yy, yy], color=C["dark"], lw=0.6, transform=axT.transAxes, clip_on=False)
    yy -= 0.02
    for x_, s_, ha_ in ((xT, "TEB", "right"), (xC, "CLM-Urban", "right"), (xR, "$r$²($o$, $a$)", "right")):
        axT.text(x_, yy, s_, fontsize=fs, va="top", ha=ha_, color=C["dark"], transform=axT.transAxes)
    yy -= 0.075
    axT.plot([0, 1], [yy, yy], color=C["dark"], lw=0.4, transform=axT.transAxes, clip_on=False)
    for lab, key, hk in (("Core (16)", "core16", "excl_mpls_lipowa"),
                         ("Excl. Minneapolis (17)", "excl_mpls17", "excl_mpls"),
                         ("All 19", "all19", "all")):
        t, c = AOD[key]["TEB"], AOD[key]["CLMU5"]
        yy -= 0.02
        axT.text(xL, yy, lab, fontsize=fs, va="top", ha="left", color=C["dark"], transform=axT.transAxes)
        axT.text(xT, yy, f"{t['slope']:.2f} ({t['r']:.2f})", fontsize=fs, va="top", ha="right", color=C["dark"], transform=axT.transAxes)
        axT.text(xC, yy, f"{c['slope']:.2f} ({c['r']:.2f})", fontsize=fs, va="top", ha="right", color=C["dark"], transform=axT.transAxes)
        axT.text(xR, yy, f"{HV[hk]['pearson_r']**2:.2f}", fontsize=fs, va="top", ha="right", color=C["dark"], transform=axT.transAxes)
        yy -= 0.062
    yy -= 0.012
    axT.plot([0, 1], [yy, yy], color=C["dark"], lw=0.6, transform=axT.transAxes, clip_on=False)
    y_table_bottom = yy
    core = [s for s in SITES if s not in HMISS and s != "PL-Lipowa"]
    oc = np.array([PS[s]["dtsa_std"] for s in core])
    xg = np.linspace(oc.min(), oc.max(), 20)
    for key, fld, col in (("TEB", "teb_dtsa", COL_TEB), ("CLMU5", "clmu_dtsa", COL_CLMU)):
        mc = np.array([PS[s][fld] for s in core])
        ax.plot(xg, mc.mean() + AOD["core16"][key]["slope"] * (xg - oc.mean()),
                color=col, lw=1.3, zorder=3)
    lam = HV["excl_mpls_lipowa"]["pearson_r"] ** 2
    ax.plot(xg, oc.mean() + lam * (xg - oc.mean()), color=C["dark"], lw=1.0, ls=":", zorder=3)
    ax.plot([], [], color=COL_TEB, lw=1.3, label="TEB, core-16 fit")
    ax.plot([], [], color=COL_CLMU, lw=1.3, label="CLM-Urban, core-16 fit")
    ax.plot([], [], color=C["dark"], lw=1.0, ls=":", label=f"Perfect-model reference, core (slope {lam:.2f})")
    ax.plot([], [], color=C["grey"], lw=0.9, ls="--", label="1:1")

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"Observed $\overline{\Delta T_{s-a}}$ (K)")
    ax.set_ylabel(r"Modelled $\overline{\Delta T_{s-a}}$ (K)")
    hnd, lab = ax.get_legend_handles_labels()
    axT.legend(hnd, lab, loc="upper left", bbox_to_anchor=(0.0, y_table_bottom - 0.04), ncol=1,
               fontsize=fs, handlelength=2.2, borderaxespad=0.0, labelspacing=0.55)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    save(fig, "f04_model_vs_obs")


# ============================================================================
# F4 - per-site nocturnal LWup bias, TEB vs CLMU5 paired, ordered by TEB bias
# ============================================================================
def fig4():
    order = sorted_by("teb_lwup_bias")           # ascending TEB bias
    y = np.arange(len(order))
    h = 0.38

    fig, ax = plt.subplots(figsize=(ps.W_DOUBLE, 5.0))
    ax.axvline(0.0, color=C["dark"], lw=0.6, zorder=2)
    for yi, s in zip(y, order):
        flag = s in HMISS
        fov = (s == "PL-Lipowa")
        edge = COL_FLAG if flag else (C["dark"] if fov else "none")
        lw = 0.9 if (flag or fov) else 0.0
        ax.barh(yi + h / 2, PS[s]["teb_lwup_bias"], height=h,
                color=COL_TEB, edgecolor=edge, linewidth=lw,
                hatch=("////" if flag else None), zorder=3)
        ax.barh(yi - h / 2, PS[s]["clmu_lwup_bias"], height=h,
                color=COL_CLMU, edgecolor=edge, linewidth=lw,
                hatch=("////" if flag else None), zorder=3)

    ax.set_yticks(y)
    ax.set_yticklabels([short(s) for s in order])
    ax.set_ylim(-0.8, len(order) - 0.2)
    ax.set_xlabel(r"Nocturnal LW$_\uparrow$ bias (model $-$ observation, $\mathrm{W\,m^{-2}}$)")
    handles = [
        mpatches.Patch(color=COL_TEB, label="TEB"),
        mpatches.Patch(color=COL_CLMU, label="CLM-Urban"),
        mpatches.Patch(facecolor="white", edgecolor=COL_FLAG, hatch="////",
                       label="Minneapolis pair, height-mismatch flag"),
        mpatches.Patch(facecolor="white", edgecolor=C["dark"],
                       label="PL-Lipowa, roof–canyon radiometer view"),
    ]
    # 2026-12-09: legend below the axis so it cannot cover any bar
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=7.2, frameon=False,
               bbox_to_anchor=(0.55, 0.0), columnspacing=1.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout(rect=(0, 0.075, 1, 1))
    save(fig, "f05_lwup_bias")


# ============================================================================
# F5 - elimination: material envelopes (both models) + structural surgery
# ============================================================================
def fig5():
    """GMD (review 9): protocol experiments. (a) core-16 observed-aligned slope with its 95 %
    city-cluster CI for each configuration and both schemes, against the perfect-model bound and
    unity; (b) per-record change of the record-mean offset under site-specific (LCZ) materials
    against the observed offset. All values READ from results/review9_*_campaigns.json."""
    T = json.load(open(ROOT / "results" / "review9_teb_campaigns.json", encoding="utf-8"))
    Cl = json.load(open(ROOT / "results" / "review9_clmu_campaigns.json", encoding="utf-8"))
    cfg = [("baseline", "baseline", "Baseline (default materials)"),
           ("albedo", "albedo", "Observed albedo"),
           ("precip", "r9precip", "Complete precipitation"),
           ("lcz", "r9lcz", "LCZ materials"),
           ("lcz_alb", "r9lczalb", "LCZ materials + albedo"),
           ("lcz_alb_precip", "r9best", "LCZ + albedo + precipitation")]
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(ps.W_DOUBLE, 3.1),
                                   gridspec_kw={"width_ratios": [1.25, 1.0]})
    y = np.arange(len(cfg))[::-1]
    for yi, (kt, kc, lab) in zip(y, cfg):
        for blk, col, mk, off in ((T.get(kt), COL_TEB, "o", 0.14), (Cl.get(kc), COL_CLMU, "^", -0.14)):
            if not blk or "metrics" not in blk:
                continue
            c = blk["metrics"]["core16"]
            axA.plot(c["beta_ci95"], [yi + off] * 2, color=col, lw=1.1, zorder=3)
            axA.scatter(c["beta"], yi + off, s=24, marker=mk, color=col, zorder=4)
    pr = [T[k]["metrics"]["core16"]["beta"] for k in T if k.startswith("probe_")]
    axA.plot([min(pr), max(pr)], [-0.72, -0.72], color=COL_TEB, lw=3.0, alpha=0.5, solid_capstyle="butt")
    cpr = [Cl[k]["metrics"]["core16"]["beta"] for k in Cl if k.startswith("r9p_") and "metrics" in Cl[k]]
    if cpr:
        axA.plot([min(cpr), max(cpr)], [-1.0, -1.0], color=COL_CLMU, lw=3.0, alpha=0.5, solid_capstyle="butt")
    lam = T["baseline"]["metrics"]["core16"]["lambda_bound"]
    axA.axvline(lam, color=C["dark"], lw=0.9, ls=":", zorder=1)
    axA.axvline(1.0, color=C["grey"], lw=0.9, ls="--", zorder=1)
    axA.axvline(0.0, color=C["dark"], lw=0.5, zorder=1)
    axA.set_yticks(list(y) + [-0.86])
    axA.set_yticklabels([c[2] for c in cfg] + ["Uniform perturbations (range)"])
    axA.set_ylim(-1.4, len(cfg) + 0.25)
    axA.set_xlabel(r"Observed-aligned slope $\hat\beta_{m|o}$, core (16 records)")
    axA.text(lam - 0.02, len(cfg) - 0.62, f"Perfect-model\nreference {lam:.2f}", fontsize=6.8,
             color=C["dark"], va="bottom", ha="right")
    axA.text(1.0 - 0.02, len(cfg) - 0.62, "1:1", fontsize=6.8, color=C["grey"], va="bottom", ha="right")
    # (b) per-record change under LCZ materials
    core = [s for s in SITES if s not in HMISS and s != "PL-Lipowa"]
    for blk, base, col, mk in ((T.get("lcz"), T["baseline"]["per_site_dtsa"], COL_TEB, "o"),
                               (Cl.get("r9lcz"), Cl["baseline"]["per_site_dtsa"], COL_CLMU, "^")):
        if not blk:
            continue
        for s in SITES:
            if s not in blk["per_site_dtsa"]:
                continue
            dd = blk["per_site_dtsa"][s] - base[s]
            flagged = s not in core
            axB.scatter(PS[s]["dtsa_std"], dd, s=24, marker=mk, facecolors=("none" if flagged else col),
                        edgecolors=col, linewidths=(1.0 if flagged else 0.0), zorder=4)
    axB.axhline(0.0, color=C["dark"], lw=0.5, zorder=1)
    axB.set_xlabel(r"Observed $\overline{\Delta T_{s-a}}$ (K)")
    axB.set_ylabel(r"LCZ materials $-$ baseline (K)")
    hd = [plt.Line2D([], [], marker="o", ls="none", color=COL_TEB, ms=5, label="TEB"),
          plt.Line2D([], [], marker="^", ls="none", color=COL_CLMU, ms=5, label="CLM-Urban"),
          plt.Line2D([], [], marker="o", ls="none", mfc="none", mec=C["dark"], mew=1.0, ms=5,
                     label="Flagged record, outside the core (panel b)")]
    fig.legend(handles=hd, loc="lower center", ncol=3, fontsize=6.8, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    for a_ in (axA, axB):
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    panel(axA, "a", x=-0.62, y=1.0); panel(axB, "b", x=-0.20, y=1.0)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "f07_protocol")


# ============================================================================
# F6 - unified LOCO correction analysis (exact dTsa target, city folds)
# ============================================================================
def fig6():
    U = S["review4_additions"]["unified_correction_LOCO_dtsa"]["variants"]
    fig, axes = plt.subplots(1, 2, figsize=(ps.W_DOUBLE, 3.0), sharey=True)
    for ax, (vkey, vlab) in zip(
            axes, [("all19", "all records (n=19, 16 city folds)"),
                   ("excl_mpls17", "excl. Minneapolis (n=17, 15 folds)")]):
        row = U[vkey]
        clim = row["obs_albedo_climatology"]["locomae_K"]
        x = np.arange(2)
        w = 0.26
        for k, (mkey, col, lab) in enumerate([
                ("raw_mae_K", C["grey"], "No correction"),
                ("intercept_only_locomae_K", "#b8b8b8", "Intercept-only correction"),
                ("albedo_locomae_K", COL_TEB, "Albedo-conditioned correction")]):
            vals = [row["TEB"][mkey], row["CLMU5"][mkey]]
            ax.bar(x + (k - 1) * w, vals, width=w, color=col, zorder=3,
                   label=lab if vkey == "all19" else None)
        for i, sch in enumerate(("TEB", "CLMU5")):
            r = row[sch]
            lo, hi = r["mae_improvement_ci95_cluster"]
            ax.text(i, max(r["raw_mae_K"], 2.0) + 0.10,
                    (f"$R^2_{{\\mathrm{{LOCO}}}}$ = {r['r2_loco']:.2f}\n"
                     f"$\\Delta$MAE 95 % CI\n[{lo:.2f}, {hi:.2f}] K").replace("-", "−"),
                    ha="center", va="bottom", fontsize=7.0, color=C["dark"], linespacing=1.25)
        # 2026-12-09: the climatology line is named in the legend, not by text over the bars
        ax.axhline(clim, color=COL_FLAG, lw=1.2, ls="--", zorder=4,
                   label="No-model albedo climatology" if vkey == "all19" else None)
        ax.set_xticks(x)
        ax.set_xticklabels(["TEB", "CLM-Urban"])
        ps.ygrid(ax)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(r"Held-out MAE of $\overline{\Delta T_{s-a}}$ (K)")
    axes[0].set_ylim(0, 2.95)
    hnd, lab = axes[0].get_legend_handles_labels()
    k = lab.index("No-model albedo climatology")             # bars first, reference line last
    hnd, lab = hnd[:k] + hnd[k + 1:] + [hnd[k]], lab[:k] + lab[k + 1:] + [lab[k]]
    fig.legend(hnd, lab, loc="upper center", ncol=2, fontsize=7.2,
               frameon=False, bbox_to_anchor=(0.5, 1.10), columnspacing=2.0)
    panel(axes[0], "a", x=-0.16, y=1.0); panel(axes[1], "b", x=-0.06, y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fS1_prescription")


# ============================================================================
# F7 - observation-error scenarios on the model slope (v27, supervisor A-1)
# ============================================================================
def fig7():
    OE = S["review5_additions"]["obs_error_propagated_to_model"]
    base = OE["baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(ps.W_DOUBLE, 3.25), sharey=True)
    SETS = [("core16", "core (16)", 1.0, "-"), ("all19", "all 19", 0.45, "--")]
    # left: albedo-aligned +/-B step field (deterministic; 100 000 cluster resamples)
    ax = axes[0]
    al = OE["scenarios"]["aligned_step"]["variants"]
    for vk, vlab, alpha, ls in SETS:
        amps = al[vk]["amplitudes"]
        Bs = [0.0] + [amps[k]["B_K"] for k in amps]
        for sch, col, mk in (("TEB", COL_TEB, "o"), ("CLMU5", COL_CLMU, "^")):
            med = [base[vk][sch]["bootstrap_100k"]["beta_median"]] + [amps[k][sch]["bootstrap_100k"]["beta_median"] for k in amps]
            lo = [base[vk][sch]["bootstrap_100k"]["beta_ci95"][0]] + [amps[k][sch]["bootstrap_100k"]["beta_ci95"][0] for k in amps]
            hi = [base[vk][sch]["bootstrap_100k"]["beta_ci95"][1]] + [amps[k][sch]["bootstrap_100k"]["beta_ci95"][1] for k in amps]
            ax.plot(Bs, med, color=col, marker=mk, ms=3.5, lw=1.1, ls=ls, alpha=alpha,
                    label=f"{'TEB' if sch=='TEB' else 'CLM-Urban'}, {vlab}", zorder=3)
            if vk == "core16":
                ax.fill_between(Bs, lo, hi, color=col, alpha=0.13, lw=0, zorder=2)
    ax.set_xlabel("Albedo-aligned bias amplitude $B$ (K)")
    ax.set_ylabel(r"Observed-aligned slope $\hat\beta_{m|o}$")
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    # right: independent random error (error-only draws; medians of 50 000)
    ax = axes[1]
    rn = OE["scenarios"]["random_independent"]["variants"]
    for vk, vlab, alpha, ls in SETS:
        levs = rn[vk]
        sig = [0.0] + [levs[k]["TEB"]["error_only"].get("sigma_Wm2", levs[k].get("sigma_Wm2")) for k in levs]
        for sch, col, mk in (("TEB", COL_TEB, "o"), ("CLMU5", COL_CLMU, "^")):
            med = [base[vk][sch]["point"]["beta"]] + [levs[k][sch]["error_only"]["beta"]["median"] for k in levs]
            lo = [base[vk][sch]["point"]["beta"]] + [levs[k][sch]["error_only"]["beta"]["ci95"][0] for k in levs]
            hi = [base[vk][sch]["point"]["beta"]] + [levs[k][sch]["error_only"]["beta"]["ci95"][1] for k in levs]
            ax.plot(sig, med, color=col, marker=mk, ms=3.5, lw=1.1, ls=ls, alpha=alpha, zorder=3)
            if vk == "core16":
                ax.fill_between(sig, lo, hi, color=col, alpha=0.13, lw=0, zorder=2)
    ax.set_xlabel(r"Random LW$_\uparrow$ error $\sigma_E$ ($\mathrm{W\,m^{-2}}$)")
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    for a_ in axes:
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        ps.ygrid(a_)
    # 2026-12-09: same line code as Figs. 4 and 7 (reference dotted, 1:1 dashed grey), and every line
    # is named in one legend below the panels instead of in the caption or over the shading
    lam = S["headline_obs"]["variants"]["excl_mpls_lipowa"]["pearson_r"] ** 2
    for a_ in axes:
        a_.axhline(lam, color=C["dark"], lw=1.0, ls=":", zorder=1)
        a_.axhline(1.0, color=C["grey"], lw=0.9, ls="--", zorder=1)
    axes[0].set_ylim(-0.6, 1.4)
    L2 = plt.Line2D
    hd = [L2([], [], color=COL_TEB, marker="o", ms=3.5, lw=1.1, label="TEB, core (16)"),
          L2([], [], color=COL_CLMU, marker="^", ms=3.5, lw=1.1, label="CLM-Urban, core (16)"),
          L2([], [], color=COL_TEB, marker="o", ms=3.5, lw=1.1, ls="--", alpha=0.45, label="TEB, all 19"),
          L2([], [], color=COL_CLMU, marker="^", ms=3.5, lw=1.1, ls="--", alpha=0.45, label="CLM-Urban, all 19"),
          # 2026-12-10 (review 10): one swatch per scheme, in the band's own colour and alpha
          mpatches.Patch(facecolor=COL_TEB, alpha=0.13, lw=0, label="TEB 95 % interval, core"),
          mpatches.Patch(facecolor=COL_CLMU, alpha=0.13, lw=0, label="CLM-Urban 95 % interval, core"),
          L2([], [], color=C["dark"], lw=1.0, ls=":", label=f"Perfect-model reference, core ({lam:.2f})"),
          L2([], [], color=C["grey"], lw=0.9, ls="--", label="1:1")]
    fig.legend(handles=hd, loc="lower center", ncol=4, fontsize=6.8, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=1.2)
    panel(axes[0], "a", x=-0.16, y=1.0); panel(axes[1], "b", x=-0.06, y=1.0)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save(fig, "f06_scenarios")


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    print("wrote:", sorted(p.name for p in FIGDIR.glob("f[0S]*.p*")))
