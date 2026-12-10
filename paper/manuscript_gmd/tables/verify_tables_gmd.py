# -*- coding: utf-8 -*-
"""Check that every GMD manuscript table is produced by the archived generators.

Seven tables (table7_protocol, tableS5-S8, table3_geometry, tableA1_benchmark_protocols) are written
byte for byte by their generators (analysis/review9_2026-11-30/make_tables_r9.py and the
manuscript_dtsa generators of README Level 1). The other eight were carried over from the
manuscript_dtsa generator output when the manuscript was converted to the Copernicus layout, and
differ from it only in typography: math minus signs, thin spaces before per cent signs, the scheme
name "CLM-Urban" instead of "CLMU5", scientific notation typeset as 10^n, and captions.

For those eight this script extracts every number in the tabular body (between \\begin{tabular} and
\\end{tabular}) of the GMD table and of the regenerated manuscript_dtsa table, after normalizing the
typography, and requires the two number sequences to be identical. Run the Level 1 table generators
first (they rewrite paper/manuscript_dtsa/tables/). Exit status 1 if any table fails.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GMD = ROOT / "paper/manuscript_gmd/tables"
DTSA = ROOT / "paper/manuscript_dtsa/tables"
DERIVED = ["table1_sites", "table2_model_variants", "table4_provenance", "table5_metric_families",
           "table6_scenarios", "tableS2_scenario_cells", "tableS3_b1", "tableS4_material_K"]
NUM = re.compile(r"(?<![A-Za-z_\\])[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def numbers(tex: str):
    a, b = tex.find("\\begin{tabular}"), tex.rfind("\\end{tabular}")
    s = tex[a:b]
    s = s.replace("$-$", "-").replace("\u2212", "-").replace("\\,\\%", "%").replace("\\%", "%")
    s = re.sub(r"\$?([-+]?\d+(?:\.\d+)?)\\times\s*10\^\{?([-+]?\d+)\}?\$?", r"\1e\2", s)
    s = re.sub(r"(?<=\d)(?:,|\\,)(?=\d{3}\b)", "", s)          # thousands separators
    s = re.sub(r"\\begin\{tabular\}\{[^}]*(?:\{[^}]*\}[^}]*)*\}", "", s)   # column spec (p{0.18\linewidth})
    return [float(x) for x in NUM.findall(s)]


bad = 0
for name in DERIVED:
    g = (GMD / f"{name}.tex").read_text(encoding="utf-8")
    d = (DTSA / f"{name}.tex").read_text(encoding="utf-8")
    ng, nd = numbers(g), numbers(d)
    ok = ng == nd
    bad += not ok
    print(f"{'OK ' if ok else 'FAIL'} {name}: {len(ng)} numbers" + ("" if ok else f" vs {len(nd)}"))
    if not ok:
        for i, (x, y) in enumerate(zip(ng, nd)):
            if x != y:
                print(f"     first difference at number {i}: GMD {x} vs generator {y}")
                break
sys.exit(1 if bad else 0)
