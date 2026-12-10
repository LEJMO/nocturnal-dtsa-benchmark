# Third-party notices

The code in this repository that we wrote is MIT-licensed (see `LICENSE`).
The components below are not ours and are not relicensed by us. None of them
is redistributed in this repository except the TEB-derived patch noted in the
second row; the Zenodo record also carries an unchanged saved copy of the
container image `envdes/clmu-app:1.1` (see the last section).

| Component | How it is used | Terms | Where to obtain |
|---|---|---|---|
| Town Energy Balance (TEB) v4.1.2, upstream commit `b685f5f` | offline runs at 19 flux-tower records; built from source with a local patch | CeCILL Free Software License Agreement v2.1 | <https://github.com/TEB-model/teb>, archive <https://doi.org/10.5281/zenodo.5775962> |
| `patches/teb_v4.1.2_local_modifications.patch` (ours, derived from TEB) | gfortran-13 build fix plus dormant hooks, see `patches/README.md` | CeCILL v2.1 (derived work); **not** MIT | this repository |
| CLM5.0 / CLMU (Community Land Model, urban parameterization), CTSM tag `release-clm5.0.37` | offline runs through the containerized workflow below | CTSM licence of UCAR (BSD-style; reproduced below) | <https://github.com/ESCOMP/CTSM>, archive <https://doi.org/10.5281/zenodo.11176755> |
| `pyclmuapp` 0.0.2 and container image `envdes/clmu-app:1.1` (Yu et al., 2025, *Environmental Modelling & Software* 188, 106391) | drives the CLM-Urban runs inside Docker | pyclmuapp: MIT; image: the terms of its components | <https://github.com/envdes/pyclmuapp>, <https://doi.org/10.5281/zenodo.15464059>, Docker Hub `envdes/clmu-app` |
| Urban-PLUMBER harmonized collection v1 (Lipson et al., 2022, *ESSD* 14, 5157-5178) | observations and forcing at 20 sites | CC-BY-4.0 | <https://doi.org/10.5281/zenodo.7104984> (see `data/README.md`) |
| SUEWS (OHM facet configuration, six sites) | auxiliary input kept only because the statistics generator reads it; not used in the paper | upstream terms | <https://github.com/UMEP-dev/SUEWS> |
| Python packages listed in `requirements.txt` | analysis, figures, probe | their own licenses | PyPI |

## What this means for reuse

* The analysis code may be reused under MIT.
* Anyone who rebuilds TEB with our patch is bound by CeCILL v2.1 for the
  resulting program.
* The observational data must be obtained from Zenodo and attributed to
  Lipson et al. (2022) under CC-BY-4.0; the processed corpus built by
  `scripts/week2_build_multisite_corpus.py` is a derived work of that data and
  is therefore not distributed here either.
* Model output files that we do ship (`external/teb_runs/*/output/LWU_base.txt`
  and the JSON summaries under `external/`) are outputs of our own runs and are
  provided under MIT for reproducibility; they do not contain TEB or CLM source.

## Container image on the Zenodo record

`clmu-app_1.1_docker-image.tar.gz` is a `docker save` of `envdes/clmu-app:1.1`
(linux/amd64), redistributed unchanged so that the CLM-Urban runs can be
repeated. Its components keep their own licences: the CLM source under the
CTSM licence below, pyclmuapp under the MIT licence
(<https://github.com/envdes/pyclmuapp/blob/main/LICENSE>), and the
operating-system and library packages under their own open-source licences.

CTSM licence (from the `LICENSE` file of tag `release-clm5.0.37`):

```
Copyright (c) 2005-2018, University Corporation for Atmospheric Research (UCAR)
All rights reserved.

Developed by:
              University Corporation for Atmospheric Research - National Center for Atmospheric Research
              https://www2.cesm.ucar.edu/working-groups/sewg

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the "Software"),
to deal with the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom
the Software is furnished to do so, subject to the following conditions:

    - Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimers.
    - Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimers in the documentation
      and/or other materials provided with the distribution.
    - Neither the names of [Name of Development Group, UCAR],
      nor the names of its contributors may be used to endorse or promote
      products derived from this Software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
