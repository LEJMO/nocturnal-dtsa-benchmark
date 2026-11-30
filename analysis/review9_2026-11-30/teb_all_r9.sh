#!/usr/bin/env bash
R9=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
E=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/external
for c in r9lcz r9lczalb r9best r9p_TC_half r9p_TC_double r9p_TI_half r9p_TI_double r9p_ROOF_light r9p_EMIS_low; do
  bash $R9/teb_run_dirs.sh $E/teb_$c 19 | tail -3
done
echo ALL_TEB_R9_DONE
