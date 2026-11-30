#!/usr/bin/env bash
# Run the TEB v4.1.2 offline driver in each given run directory (parallel).
# Usage: teb_run_dirs.sh <campaign_dir> <njobs> [site ...]
# A control copy of the rain-off AU-Preston baseline is run first and must
# reproduce external/teb_runs/AU-Preston/output/LWU_base.txt bit for bit.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
DRIVER=$ROOT/external/teb/build/driver
CAMP=$1; NJ=$2; shift 2
LOG=$CAMP/_run.log; : > "$LOG"
echo "driver: $DRIVER  $(sha256sum "$DRIVER" | cut -c1-16)" | tee -a "$LOG"
CTL=$CAMP/_control_AU-Preston
rm -rf "$CTL"; mkdir -p "$CTL/output"; cp -r "$ROOT/external/teb_runs/AU-Preston/input" "$CTL/"; cp "$ROOT/external/teb_runs/AU-Preston/input.nml" "$CTL/"
( cd "$CTL" && "$DRIVER" > driver.log 2>&1 )
if cmp -s "$CTL/output/LWU.txt" "$ROOT/external/teb_runs/AU-Preston/output/LWU_base.txt"; then
  echo "CONTROL bit-identical to LWU_base.txt" | tee -a "$LOG"
else
  echo "CONTROL MISMATCH -- abort" | tee -a "$LOG"; exit 2
fi
if [ $# -eq 0 ]; then set -- $(cd "$CAMP" && ls -d */ | sed 's#/##' | grep -v '^_'); fi
run_one () { s=$1; wd=$CAMP/$s; rm -f "$wd"/output/*; ( cd "$wd" && "$DRIVER" > driver.log 2>&1 ); rc=$?
  if [ $rc -eq 0 ] && [ -s "$wd/output/LWU.txt" ]; then echo "$s OK $(wc -l < "$wd/output/LWU.txt")"; else echo "$s FAILED rc=$rc"; fi; }
export -f run_one; export CAMP DRIVER
printf '%s\n' "$@" | xargs -P "$NJ" -I{} bash -c 'run_one {}' | tee -a "$LOG"
echo "DONE $(date -u +%FT%TZ)" | tee -a "$LOG"; touch "$CAMP/RUN_COMPLETE.flag"
