# -*- coding: utf-8 -*-
"""Paired city-cluster bootstrap of the change in cross-site metrics between a configuration and
the default-material baseline (same resamples for both), core16 / excl_mpls17 / all19.
Writes results/review9_paired_config_diff.json."""
import io, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
import r9common as C
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
R = C.ROOT / "results"
T = json.load(open(R / "review9_teb_campaigns.json", encoding="utf-8"))
CL = json.load(open(R / "review9_clmu_campaigns.json", encoding="utf-8"))
NDRAW = 100_000


def stat(o, m):
    so, sm = o.std(ddof=1), m.std(ddof=1)
    r = np.corrcoef(o, m)[0, 1]
    return r * sm / so, r, sm / so


def paired(sites, base, cfg):
    o = np.array([C.OBS[s] for s in sites]); b = np.array([base[s] for s in sites]); c = np.array([cfg[s] for s in sites])
    cl = np.array([C.CLUSTER[s] for s in sites]); uc = sorted(set(cl.tolist()))
    idx = {u: np.where(cl == u)[0] for u in uc}
    rng = np.random.default_rng(C.SEED)
    d = {"beta": [], "r": [], "sdr": []}
    for _ in range(NDRAW):
        ii = np.concatenate([idx[uc[p]] for p in rng.choice(len(uc), size=len(uc), replace=True)])
        if len(np.unique(o[ii])) < 3:
            continue
        sb, sc = stat(o[ii], b[ii]), stat(o[ii], c[ii])
        for k, j in (("beta", 0), ("r", 1), ("sdr", 2)):
            d[k].append(sc[j] - sb[j])
    pb, pc = stat(o, b), stat(o, c)
    out = {}
    for k, j in (("beta", 0), ("r", 1), ("sdr", 2)):
        v = np.array(d[k])
        out[k] = {"point": float(pc[j] - pb[j]), "ci95": C.ci(v), "P_le_0": float(np.mean(v <= 0))}
    return out


res = {}
for scheme, D, keys in (("TEB", T, ["lcz", "lcz_alb", "lcz_alb_precip", "probe_ROOF_light", "probe_TC_half", "probe_TI_half"]),
                        ("CLMU5", CL, ["r9lcz", "r9lczalb", "r9best"])):
    base = D["baseline"]["per_site_dtsa"]
    res[scheme] = {}
    for k in keys:
        res[scheme][k] = {vk: paired(ss, base, D[k]["per_site_dtsa"]) for vk, ss in C.VARIANTS.items()}
        x = res[scheme][k]["core16"]["beta"]
        print(f"{scheme:5s} {k:18s} core dbeta {x['point']:+.3f} CI {np.round(x['ci95'],3)} P(<=0) {x['P_le_0']:.3f} | "
              f"dr {res[scheme][k]['core16']['r']['point']:+.3f} {np.round(res[scheme][k]['core16']['r']['ci95'],2)}")
json.dump(res, open(R / "review9_paired_config_diff.json", "w", encoding="utf-8"), indent=1)
print("wrote results/review9_paired_config_diff.json")
