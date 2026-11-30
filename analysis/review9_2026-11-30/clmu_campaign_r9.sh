#!/usr/bin/env bash
# CLM-Urban campaign runner (review 9). Usage:
#   clmu_campaign_r9.sh <campaign_name> <hist_type> <njobs> <spec|none> [site ...]
# For each site: rebuild DEFAULT inputs with /root/clmu_work/clmu_build.py (geometry-only
# override, materials default), copy them to inputs_<campaign>/<site>, optionally apply
# clmu_mod_r9.py <site> <input_dir> <spec> (material/precip modifications, logged), then run all
# sites in parallel with clmu_run_r9.py. History files -> external/clmu_<campaign>/.
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
W=/root/clmu_work; PY=$W/venv/bin/python; R9=$ROOT/analysis/review9_2026-11-30
CAMP=$1; HT=$2; NJ=$3; SPEC=$4; shift 4
OUT=$ROOT/external/clmu_$CAMP; IN=$W/inputs_$CAMP; RUNS=$W/runs_$CAMP
BUILT=""; mkdir -p "$OUT" "$IN" "$RUNS"; LOG=$OUT/_run.log; : > "$LOG"; rm -f "$OUT/RUN_COMPLETE.flag"
docker ps >/dev/null 2>&1 || { nohup dockerd >/var/log/dockerd.log 2>&1 & sleep 8; }
if [ $# -eq 0 ]; then set -- $("$PY" -c "import json;print(' '.join(sorted(json.load(open('$ROOT/results/paper_stats_v1.json'))['per_site'])))"); fi
for s in "$@"; do
  "$PY" "$W/clmu_build.py" "$s" > "$OUT/${s}_build.log" 2>&1 || { echo "$s BUILD_FAILED" | tee -a "$LOG"; continue; }
  rm -rf "$IN/$s"; cp -r "$W/inputs/$s" "$IN/$s"
  if [ "$SPEC" != "none" ]; then "$PY" "$R9/clmu_mod_r9.py" "$s" "$IN/$s" "$SPEC" >> "$OUT/${s}_build.log" 2>&1 || { echo "$s MOD_FAILED" | tee -a "$LOG"; continue; }; cp "$IN/$s/r9_mod.json" "$OUT/${s}_r9_mod.json"; fi
  cp "$IN/$s/surfdata.nc" "$OUT/${s}_surfdata.nc"; cp "$IN/$s/run_params.json" "$OUT/${s}_run_params.json"
  BUILT="$BUILT $s"
done
echo "inputs built:$BUILT $(date -u +%FT%TZ)" | tee -a "$LOG"
set -- $BUILT
run_one () { s=$1; timeout 5400 "$PY" "$R9/clmu_run_r9.py" "$s" "$IN/$s" "$RUNS" "$HT" "$OUT/${s}_${CAMP}.nc" 2>&1 | tail -1; }
export -f run_one; export PY R9 IN RUNS HT OUT CAMP
printf '%s\n' "$@" | xargs -P "$NJ" -I{} bash -c 'run_one {}' | tee -a "$LOG"
echo "DONE $(date -u +%FT%TZ)" | tee -a "$LOG"; touch "$OUT/RUN_COMPLETE.flag"
