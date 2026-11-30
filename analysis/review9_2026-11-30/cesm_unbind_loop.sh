#!/usr/bin/env bash
# Inside each CLM-Urban container, "mpirun -np 1" binds the single rank to CPU 0, so parallel
# containers all share one CPU. Every 20 s, widen the affinity of any cesm.exe pinned to CPU 0
# to all CPUs (numerics unaffected: one MPI rank). Stops when STOP_UNBIND exists or after 10 h.
R9=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
end=$(( $(date +%s) + 36000 ))
while [ ! -f "$R9/STOP_UNBIND" ] && [ "$(date +%s)" -lt "$end" ]; do
  for p in $(pgrep -x cesm.exe); do
    if [ "$(taskset -cp "$p" 2>/dev/null | awk -F': ' '{print $2}')" = "0" ]; then
      taskset -acp 0-47 "$p" > /dev/null 2>&1 && echo "$(date -u +%T) unbound $p" >> "$R9/cesm_unbind.log"
    fi
  done
  sleep 20
done
echo "$(date -u +%T) loop end" >> "$R9/cesm_unbind.log"
