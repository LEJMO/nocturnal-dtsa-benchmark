# nocturnal-dtsa-benchmark

Analysis code, model-run configurations and the complete statistics package
behind

> Lee, J. and Kang, J. (2026). *A cross-city flux-tower benchmark for nocturnal
> surface–air temperature offsets in urban canopy models: application to TEB
> v4.1.2 and CLM5.0.* Submitted to *Geoscientific Model Development*
> (manuscript type: methods for assessment of models).

Release v1.0.0 accompanied an earlier version of the manuscript under the
working title *An albedo-organized gradient in nocturnal surface–air
temperature offsets across cities: a flux-tower benchmark for urban canopy
schemes*. The analysis code, the statistics package and every number carried
over from v1.0.0 are unchanged; v1.1.0 adds the material listed under
[Release v1.1.0](#release-v110), v1.2.0 adds the protocol experiments and
re-analyses of the GMD manuscript listed under [Release v1.2.0](#release-v120),
and v1.2.1 is the exact version behind the submitted figures and tables
([Release v1.2.1](#release-v121)).

The paper derives the nocturnal apparent radiometric surface temperature from
tower upward and downward longwave radiation at 19 records of the harmonized
Urban-PLUMBER collection, shows that its offset from tower air temperature
forms a cross-site gradient associated with observed albedo, and tests whether two urban
canopy schemes run offline with default materials, TEB v4.1.2 and CLM-Urban
(CLM5.0/CLMU), reproduce that gradient. Every number, table and figure in the
manuscript and its Supplementary Material is produced by the code in this
repository from `results/paper_stats_v1.json`, which the code also regenerates
from the observations and the archived model output.

Archived releases: v1.2.1 <https://doi.org/10.5281/zenodo.25035714> (this version), v1.2.0
<https://doi.org/10.5281/zenodo.24994592> (the two large files of these records are split into
parts, see `REASSEMBLE_SPLIT_FILES.txt` there) and v1.0.0 <https://doi.org/10.5281/zenodo.23205916>; concept DOI for
all versions: <https://doi.org/10.5281/zenodo.23205915>. v1.1.0 exists as a Git
tag only and was not deposited separately.

## Release v1.2.1

The exact version of the code behind the figures and tables of the submitted GMD manuscript
(v1.2.0 was tagged before the final figure and table edits).

* `paper/manuscript_gmd/figures/` — the submitted figures, now named after their figure numbers
  (`f01_design` … `f07_protocol`, `fS1_prescription`; see Level 1), and their generators
  `make_figures_gmd.py` and `make_schematics_gmd.py`. Regenerating them in this tree gives the
  submitted PNG and PDF figures.
* `paper/manuscript_gmd/tables/` — the submitted tables. Eight are written byte for byte, by
  `analysis/review9_2026-11-30/make_tables_r9.py` (Tables 7, S5–S8), the Level 1 generators
  (Tables 2 and S1) and `analysis/review10_2026-12-10/make_table_s9.py` (Table S9); the other eight were carried over from the manuscript_dtsa generator output and differ
  from it only in typography. `verify_tables_gmd.py` checks that those eight carry exactly the
  numbers their generators write.
* `analysis/review10_2026-12-10/lambda_joint_inference.py` and `results/review10_lambda_joint.json`
  — the perfect-model reference r²(o, albedo) resampled jointly with the model metrics in the
  city-cluster bootstrap, and the restricted wild cluster bootstrap test at the data bound and at
  the central level of the error budget, for every protocol experiment and record set.
* `data/urban_plumber_v1_source_checksums.json` — SHA-256 and MD5 of the two Urban-PLUMBER v1
  archives the analysis reads (`Urban-PLUMBER_FullCollection_v1.zip`,
  `Urban-PLUMBER_obs_only_v1.zip`; MD5 equal to Zenodo's) and of the per-site NetCDF and CSV files.
* `analysis/review9_2026-11-30/r9common.py` now points at the renamed `analysis/revalidation_2026-08/scripts`; in v1.2.0 it still named the project folder, so the review-9 scripts that import it did not start in this tree.
* README, `CITATION.cff`, `.zenodo.json` and `THIRD_PARTY_NOTICES.md` corrected (Level 1 now documents
  the GMD generators; the stale SUEWS note is removed; funding is the NRF grant only; licence and
  platform of the container image).

The Zenodo record of v1.2.1 carries the model output bundle and the container image of v1.2.0
unchanged (`model_output_v1.2.0.tar.gz` and `clmu-app_1.1_docker-image.tar.gz`, split into parts)
and the new source archive. `RELEASE_MANIFEST_v1.2.1_additions.json` lists every file that differs
from v1.2.0.

## Release v1.2.0

Added to the repository:

* `analysis/review9_2026-11-30/` — scripts, logs and small data files of the
  protocol experiments and re-analyses (complete observed precipitation for both
  schemes; site-specific materials of each record's dominant local climate
  zone, from the LCZ table of Sun et al. (2025) read out of the authors'
  archived notebook, <https://doi.org/10.5281/zenodo.17983456>; uniform material
  perturbations at all 19 records; the observation-error budget and the
  restricted wild cluster bootstrap test; the radiometer-view reconstruction).
  `r9common.py` holds the shared conventions, which mirror the frozen
  evaluation scripts; `make_tables_r9.py` and the `fill_text_*.py` scripts write
  the new tables and every new number of the manuscript text from the result
  files.
* `results/review9_*.json` — results of those analyses.
* `external/teb_rain19/`, `external/teb_r9*/` — TEB namelists and modification
  logs of each new campaign; `external/clmu_r9*/` — CLM-Urban run parameters,
  modification logs and build and run logs.
* `paper/manuscript_gmd/figures/` and `paper/manuscript_gmd/tables/` — figure
  generators, figures and tables of the GMD manuscript as of 30 November 2026
  (superseded by v1.2.1).

Added to the Zenodo record: `model_output_v1.2.0.tar.gz` with its manifest
(everything of `model_output_v1.1.0.tar.gz` below, plus the TEB outputs and
driver logs of the new campaigns, the TEB facet outputs read by the view
reconstruction, and the CLM-Urban history files, surface datasets and
precipitation-corrected forcing of the new campaigns, including the
column-output re-run of the baseline), and the unchanged container image.

The CLM-Urban runs were started by `clmu_scheduler.py`, which keeps the host
below a CPU-share limit and, because `mpirun -np 1` inside every container pins
its single rank to CPU 0, widens each model process's CPU affinity; neither
affects the numerics (one MPI rank).

## Release v1.1.0

Added to the repository:

* `external/clmu_inputs/<SITE>/` — the CLM-Urban surface dataset, domain file
  and run parameters actually used for each of the 19 records (v1.0.0 shipped
  them for six records under `external/clmu_g1/`);
* `external/suews_g1/` — configuration and scripts of the auxiliary SUEWS runs
  at the six gate records, mentioned in Supplement Sect. S2; no SUEWS result is
  used in the manuscript;
* `results/kg1_radiometric_rerun_2026-11-30.txt` — re-run output of
  `kg1_radiometric.py`, the source of the emissivity-sensitivity numbers (it also
  prints a slope for the auxiliary SUEWS runs, which the manuscript does not use).

Prepared for the Zenodo record as separate files (too large for the repository; v1.1.0 was not deposited, and the v1.2.0 files contain these):

* `model_output_v1.1.0.tar.gz` with `model_output_v1.1.0_manifest.json`
  (SHA-256 of every file): CLM-Urban history files of the baseline,
  albedo-constrained and spin-up campaigns at all 19 records with their run
  logs; the CLM-Urban inputs including forcing; the TEB albedo-constrained and
  spin-up outputs the analysis reads, with namelists and driver logs; the TEB
  baseline shortwave and emissivity outputs; the TEB material-probe outputs;
  and the SUEWS outputs. Unpacked at the repository root it fills the
  `external/` paths that the Level 3 scripts read.
* `clmu-app_1.1_docker-image.tar.gz` — `docker save` of the container image
  `envdes/clmu-app:1.1` (index digest
  `sha256:16c21b0276a4c865fe32a63ced28470c459f993d69459aa6186bf34bf362482a`;
  the saved copy is the linux/amd64 image, manifest digest
  `sha256:903cc16b692782a4cb6ae72c4f5d71ce0ec4bccb7ebba6cca269445ad9e77569`,
  config `sha256:0591b2e43e2def1600bba50e7de77513e1c981b319d1817fbe1c7b6b624c353d`;
  load with `docker load -i`). Its CLM source tree is identical to CTSM tag
  `release-clm5.0.37` (<https://doi.org/10.5281/zenodo.11176755>). The image
  is redistributed unchanged for reproducibility; it was built by the pyclmuapp
  authors (<https://doi.org/10.5281/zenodo.15464059>). Its CLM source is under
  the CTSM licence of UCAR and pyclmuapp under the MIT licence, both of which
  permit redistribution with their notices (`THIRD_PARTY_NOTICES.md`); the
  operating-system packages keep their own open-source licences.
Software citation: `CITATION.cff`.

## Contents

```
analysis/revalidation_2026-08/
  scripts/        statistics generators (chain), table generators, verification
                  scripts, probe, and the TEB / CLM-Urban run and post-processing tooling
  evidence/       small CSV inputs read by the chain (material probe rows, sign audit,
                  within-site conditioning) and the probe run notes
results/          paper_stats_v1.json (single source of truth) and the companion
                  packages that are merged into it
external/         archived model-run configurations and the outputs the chain reads:
                  TEB namelists and baseline LW-up output per record, TEB/CLM-Urban
                  campaign summaries, CLM-Urban per-record results and surface data,
                  probe summaries, the CLM-Urban runner scripts
paper/manuscript_gmd/figures/    GMD figure generators and the submitted figures (f01-f07, fS1)
paper/manuscript_gmd/tables/     the submitted GMD tables and verify_tables_gmd.py
paper/manuscript_dtsa/figures/   figure generators of the earlier manuscript (v1.0.0)
paper/manuscript_dtsa/tables/    table generators' output (LaTeX) and the site master table
scripts/          corpus builder, TEB input builder, shared figure style
src/              corpus loader and the minimal single-layer model dSLUCM (Supplement Sect. S1)
patches/          local modifications to TEB v4.1.2 (CeCILL-licensed, see patches/README.md)
data/             where the Urban-PLUMBER collection goes (not redistributed; data/README.md)
RELEASE_MANIFEST.json   SHA-256 of every file, source path in the research project,
                  and the unified diff of every line changed for the release
```

Frozen conventions used throughout (see the header of `paper_stats.py`):
Stefan–Boltzmann constant `SIG = 5.67e-8` W m⁻² K⁻⁴ and surface emissivity
`EPS = 0.95` in the inversion
`Ts = ((LWup − (1 − EPS)·LWdown) / (EPS·SIG))^0.25`; nocturnal mask
`night_mask & ~pre_spinup_flag`; `ΔT_s−a` = nocturnal mean of `Ts − Tair`;
TEB output row *i* pairs with forcing step *i + 1*.

## Environment

Python 3.12 with the packages in `requirements.txt` (the published numbers
were produced with the bracketed versions, CPU only). The figure generators
expect the Arial font (they fall back to Helvetica or DejaVu Sans).

```
python -m venv .venv && . .venv/bin/activate     # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

The model runs need, in addition, a Linux environment (WSL Ubuntu 24.04 was
used) with gfortran and CMake for TEB, and Docker plus `pyclmuapp==0.0.2`
with the image `envdes/clmu-app:1.1` for CLM-Urban.

## Reproducing the paper

### Level 1: tables and figures from the shipped statistics (no data needed)

```
python paper/manuscript_gmd/figures/make_figures_gmd.py     # Figs. 2-7 and S1 (f02-f07, fS1)
python paper/manuscript_gmd/figures/make_schematics_gmd.py  # Fig. 1 (f01_design)
python analysis/review9_2026-11-30/make_tables_r9.py        # Tables 7, S5, S6, S7, S8 (GMD layout)
python analysis/revalidation_2026-08/scripts/review5_table1_rebuild.py          # Table 1 (table1_sites.tex)
python analysis/revalidation_2026-08/scripts/v10_metatable.py                   # Table 2 (table3_geometry.tex; needs data/, see below)
python analysis/revalidation_2026-08/scripts/review5_provenance_table.py        # Table 3 (table4_provenance.tex)
python analysis/revalidation_2026-08/scripts/review5_table_modelvar.py          # Table 4 (table2_model_variants.tex)
python analysis/revalidation_2026-08/scripts/review7_table_scenario_cells.py    # Table 5 (table6_scenarios.tex) and Table S2
python analysis/revalidation_2026-08/scripts/review7_table_metric_families.py   # Table 6 (table5_metric_families.tex)
python analysis/revalidation_2026-08/scripts/review7_table_benchmark_protocols.py  # Table S1 (tableA1_benchmark_protocols.tex)
python analysis/revalidation_2026-08/scripts/review8_table_b1.py                # Table S3
python analysis/revalidation_2026-08/scripts/review8_table_material_K.py        # Table S4
python paper/manuscript_gmd/tables/verify_tables_gmd.py     # GMD Tables 1, 3-6, S2-S4 carry the generators' numbers
```

The `revalidation_2026-08` table generators write the earlier layout to
`paper/manuscript_dtsa/tables/`; the GMD versions of those eight tables in
`paper/manuscript_gmd/tables/` differ from that output only in typography
(math minus signs, thin spaces before per cent signs, "CLM-Urban" for "CLMU5",
powers of ten, captions), which `verify_tables_gmd.py` checks number by number.
Table numbers follow the order of appearance in the manuscript, which differs
from the historical file names given in parentheses. The figure files are named
after their figure numbers (`f01_design` = Fig. 1 … `f07_protocol` = Fig. 7,
`fS1_prescription` = Fig. S1).

Checked for release v1.2.1: regenerating the eight GMD figures inside this tree
gives PNG and PDF files identical byte for byte to the submitted figures (the PDFs carry no creation date);
`make_tables_r9.py` rewrites its five tables byte for byte; and
`verify_tables_gmd.py` passes for the other eight. `v10_metatable.py` (Table 2)
additionally reads the site-metadata CSVs of the raw collection and therefore
needs step 1 of Level 2.

### Level 2: the statistics package from observations and archived model output

1. Obtain the Urban-PLUMBER collection and build the corpus (`data/README.md`).
2. Run the generator chain **in this order** from the repository root. The
   first script rewrites `results/paper_stats_v1.json` wholesale; the others
   append sections in place or write companion packages under `results/`
   that `review5_merge.py` folds in. The merge runs three times because the
   round-6 audits, `review7_debiased_mae.py` and `review8_core16_and_b1.py`
   read blocks that only exist after a merge; `review5_merge.py` is
   idempotent, so repeated runs are safe.

```
S=analysis/revalidation_2026-08/scripts
# statistics package
python $S/paper_stats.py                      # observational gradient, TEB/CLM-Urban dTsa, elimination numbers
python $S/attribution_covariates.py           # morphology covariates and partial correlations
python $S/review2_additions.py
python $S/review3_additions.py
python $S/review3b_additions.py
python $S/review4_additions.py
python $S/v10_tables.py                       # obs metadata, level-vs-gradient (run exactly once, here)
python $S/review5_adderley_propagation.py     # observation-uncertainty propagation (obs side)
python $S/review5_temporal_seasonal.py        # temporal and seasonal sampling
python $S/review5_permutation_rebuild.py      # city-block permutation inference
python $S/review5_scheme_ordering_paired.py   # paired TEB-minus-CLM-Urban bootstrap
python $S/review5_benchmark_skill.py          # per-record skill scores and benchmarks
python $S/review5_core15.py                   # PL-Narutowicza sensitivity
python $S/review5_obs_error_into_model.py     # observation-error scenarios on the model side (Table 5 / S2)
python $S/review5_obs_error_into_model_ordering.py   # same scenarios carried into the ordering claim
python $S/review5_benchmark_cityholdout.py    # leave-one-city-cluster-out benchmark refit
python $S/review5_run_provenance.py           # needs raw model output (Level 3); its result is shipped
python $S/review5_constrained_experiments.py  # needs raw model output (Level 3); its result is shipped
python $S/review5_merge.py                    # merge pass 1
python $S/review5_benchmark_decomposition.py  # mean-bias vs temporal-structure error budget
python $S/review5_merge.py
# audits that read merged blocks
python $S/review6_text_number_audit.py
python $S/review6_adversarial_mc_bounds.py
export SCR=./scratch; mkdir -p $SCR
python $S/review6_benchmark_holdout_verify.py 2>&1 | tee $SCR/adv.log   # the merge below parses this log
python $S/review6_benchmark_seed_fragility.py
python $S/review6_benchmark_dedup_pool.py
python $S/review6_benchmark_dedup_control.py
python $S/review6_minneapolis_duplication_audit.py
python $S/review6_benchmark_verification_merge.py
python $S/review5_merge.py                    # merge pass 2
python $S/review7_debiased_mae.py             # own-mean-bias-removed benchmark counts
python $S/review5_merge.py
python $S/review8_core16_and_b1.py            # core-16 metric families, albedo + sky emissivity, material perturbations in K
python $S/review5_merge.py                    # merge pass 3 (final)
```

Then run the table generators of Level 1 (`review5_table_modelvar.py`
overwrites the `table2_model_variants.tex` that `v10_tables.py` writes) and
the figure generators. Do not re-run `v10_tables.py` after a merge: it would
resurrect numbers the merge has superseded (its docstring says so).

Inputs that these scripts read besides the corpus are all shipped:
`external/teb_runs/<SITE>/output/LWU_base.txt` (TEB baseline upward longwave,
19 evaluable records plus MX-Escandon), `external/clmu_g1/g2_results.json`
(CLM-Urban per-record results after the alignment correction, with the
pre-correction file kept for audit; aggregated from the per-record
`external/clmu_g1/results/<SITE>.json`), the probe summaries under
`external/clmu_probe/`, `external/dslucm_surgery/` and
`analysis/revalidation_2026-08/evidence/`, and the auxiliary SUEWS facet
values under `external/suews_g1/` (read by `paper_stats.py`; not used in the
paper). The resampling packages (`review5_*`, `review6_*`) are the slow part
of the chain.

Shipped as archived artifacts because no committed script writes them:
`results/clmu_v11_rebuild.json` (the 19-record aggregation of
`clmu_post_v11.py`, which is a per-record tool), `results/geometry_v11.json`
(documented radiometer heights and z/H), `results/teb_persite_warming.json`
(per-record warming of the albedo campaign, used only as a cross-check), and
`evidence/probe_rows.csv` (TEB material-perturbation envelope, produced from
the runs described in `evidence/probe_invocation_notes.md` whose namelists are
under `external/teb_probe/`). Two further results files are regenerated only
from raw model output (Level 3):
`results/review5_constrained.json` and `results/review5_run_provenance.json`
(the subset of raw output they need is in the Zenodo model-output bundle).
`results/review5_obs_error_ordering.json` is written by
`review5_obs_error_into_model_ordering.py` and is quoted in the Supplement
directly; it is not folded into `paper_stats_v1.json`.

`evidence/sign_audit_table.csv` is produced by `sign_audit.py`;
`evidence/conditioning_table.csv` by `conditioning_analysis.py` (exploratory;
not read by the chain). `flux_direction_check.py` is the script from which
the masking and alignment convention was copied verbatim into the others.
`external/teb_campaign_results.json` and `external/clmu_campaign_results.json`
are the outputs of the two campaign evaluators and are kept for reference;
the chain takes the campaign numbers from `review5_constrained_experiments.py`.

The minimal single-layer model dSLUCM of Supplement Sect. S1 is
`src/models/dslucm_forward.py` with the structural variants in
`analysis/revalidation_2026-08/scripts/dslucm_surgery.py`, which writes
`external/dslucm_surgery/results.json` (requires JAX and Equinox).

### Level 3: the model runs

**TEB.** Build TEB as described in `patches/README.md`. Per-record driver
inputs are produced by `scripts/teb_make_inputs.py` from the corpus and the
site metadata (the namelists it wrote are shipped as
`external/teb_runs/<SITE>/input.nml`; the forcing files are regenerated). The
baseline run is the driver executed in each record folder; the
albedo-constrained campaign and its baseline-reproduction check are
`teb_rebuild_and_campaignA.sh`, the spin-up campaign is
`teb_campaignB_build.py` plus `teb_run_campaignB.sh`, and `teb_campaign_eval.py`
turns the outputs into `external/teb_campaign_results.json`. All runs were made
with the environment variables `TEB_DH_CLOSURE` and `TEB_DH_DIAG` unset.

**CLM-Urban.** `external/clmu_g1/build_inputs.py` builds the forcing and the
per-record surface dataset (pyclmuapp's packaged King's College surface data
with only geometry and location overridden; the exact files are shipped as
`external/clmu_g1/<SITE>/surfdata.nc` and `run_params.json`), and
`external/clmu_g1/run_one.py` runs one record in the container. The scripts in
`analysis/revalidation_2026-08/scripts/clmu_*.sh` copy these two files into a
Linux working directory and run the baseline, albedo-constrained and spin-up
campaigns over the 19 records; the copies that were actually executed are
preserved in `external/clmu_wsl_work/`. `clmu_post.py` and `clmu_post_v11.py`
compute the record-period metrics from the history files (the latter fixes
the window alignment at two records, documented in its header), and
`clmu_campaign_eval.py` writes `external/clmu_campaign_results.json`. The
constants `WORK` and `ROOT` at the top of `build_inputs.py`, `run_one.py` and
the `clmu_wsl_work` copies, and `W=/root/clmu_work` in the shell scripts, are
the paths of the machine the runs were made on; set them to your own.

Raw model output is large (about 14 GB for all campaigns) and is not part of
this repository. The subset that the scripts read — enough to regenerate
`results/review5_constrained.json` and `results/review5_run_provenance.json`
— is in `model_output_v1.2.0.tar.gz` on the Zenodo record (see
[Release v1.2.0](#release-v120)).

Not archived: the perturbed surface datasets of the earlier five-site CLM-Urban
perturbation study (Supplement Sect. S9; its per-run summaries are under
`external/clmu_probe/`, and the 19-record perturbation experiments of v1.2.0
supersede it), and the driver logs of the TEB baseline runs (their output is
archived under `external/teb_runs/` and a fresh build reproduces it bit for bit,
Supplement Sect. S2).

The perfect-model reference with its own sampling uncertainty (review 10):

```
python analysis/review10_2026-12-10/lambda_joint_inference.py   # results/review10_lambda_joint.json
python analysis/review10_2026-12-10/make_table_s9.py            # Table S9 (tableS9_lambda_joint.tex)
```

## Changes relative to the research project

The code was copied from the authors' research project without touching any
computation. `RELEASE_MANIFEST.json` records, for every file, its SHA-256 and
its path in the project, and for every edited file the unified diff. The
edits are limited to:

* root-path lines: absolute `D:\JM\...` or `/mnt/d/JM/...` paths replaced by
  paths resolved relative to the file (`Path(__file__).resolve().parents[3]`);
* the two Korean folder names of the project renamed to
  `analysis/revalidation_2026-08` and `evidence` (also in provenance strings
  that the generators write into their JSON output);
* `review5_table_modelvar.py`: its cross-check of two printed strings against
  the manuscript source is skipped when `main.tex` is absent;
* `adv_cityholdout.py`: a new two-line alias module so that three
  verification scripts can import the consolidated
  `review6_benchmark_holdout_verify.py` under the name they were written with.

## Not included

The Urban-PLUMBER observations and the derived corpus (CC-BY-4.0; obtain from
Zenodo), the TEB source (CeCILL v2.1; obtain from its archive) and the
manuscript source. The CLM-Urban container and the model output are on the
Zenodo record, not in the repository.

## License and citation

Our code is released under the MIT license (`LICENSE`); third-party
components keep their own terms (`THIRD_PARTY_NOTICES.md`). Please cite the
article and the archived software release (`CITATION.cff`).

## Funding

National Research Foundation of Korea (NRF) grant funded by the Korea
government (MSIT), RS-2023-00259403.

## Contact

Junsuk Kang, Department of Civil and Environmental Engineering, Seoul
National University (junkang@snu.ac.kr).
