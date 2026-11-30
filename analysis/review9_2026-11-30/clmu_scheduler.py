# -*- coding: utf-8 -*-
"""CPU-cap-aware scheduler for the review-9 CLM-Urban runs (run with pythonw.exe: no window).

Why: the WSL virtual machine that hosts the CLM-Urban container cannot be pinned to the
logical processors 10-47 that Claude work is limited to on this PC, so its load adds to
whatever the capped Windows processes already use. This scheduler keeps the HOST total at or
below the user's 80 % rule by measuring it (psutil, 5-s samples every 30 s) and
  * starting one more queued run only while the host is below START_BELOW (72 %),
  * pausing one of this project's CLM containers (docker pause, no state lost) while the host
    is above PAUSE_ABOVE (82 %), and unpausing them first when the load drops again.
Each queued job is (campaign, hist_type, spec, site): inputs are built (sequentially, one at a
time) by clmu_build.py + clmu_mod_r9.py exactly as clmu_campaign_r9.sh does, then the run is
started with clmu_run_r9.py. Every wsl.exe child is started with CREATE_NO_WINDOW.
State and decisions are logged to clmu_scheduler.log next to this file. Stop it by creating
the file STOP in this directory (it then leaves running containers alone and exits), or by
ending its own PID (written to clmu_scheduler.pid).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOG = HERE / "clmu_scheduler.log"
STOP = HERE / "STOP"
START_BELOW, PAUSE_ABOVE, MAXPAR, NSTART = 72.0, 82.0, 19, 3
NOWIN = subprocess.CREATE_NO_WINDOW
WSL = ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--"]
W = "/root/clmu_work"
PY = f"{W}/venv/bin/python"
R9 = "/mnt/" + HERE.drive[0].lower() + HERE.as_posix()[2:]

# long records first within each campaign (shorter makespan)
ORDER = ["CA-Sunset", "PL-Narutowicza", "PL-Lipowa", "US-Baltimore", "JP-Yoyogi", "FI-Kumpula",
         "FI-Torni", "US-Minneapolis1", "US-Minneapolis2", "KR-Jungnang", "KR-Ochang",
         "UK-Swindon", "NL-Amsterdam", "UK-KingsCollege", "AU-Preston", "US-WestPhoenix",
         "FR-Capitole", "GR-HECKOR", "SG-TelokKurau06"]
CAMPAIGNS = [("r9precip", "GRID", "precip"), ("r9lcz", "GRID", "lcz"),
             ("r9lczalb", "GRID", "lcz+alb"), ("r9cols", "GRID,COLS", "none"),
             ("r9best", "GRID", "lcz+alb+precip")]
if "--with-probes" in sys.argv:
    CAMPAIGNS += [(f"r9p_{p}", "GRID", p) for p in ("TK_half", "TK_double", "CV_half", "CV_double", "EMIS_low")]


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + msg + "\n")


SCRDIR = HERE / "_sched"
SCRDIR.mkdir(exist_ok=True)
_n = [0]


def _script(cmd):
    """wsl.exe re-joins arguments, so every command goes through a script file (LF endings)."""
    _n[0] += 1
    f = SCRDIR / f"c{os.getpid()}_{_n[0]}.sh"
    f.write_bytes((cmd + chr(10)).encode("utf-8"))
    return ["wsl.exe", "-d", "Ubuntu-24.04", "-u", "root", "--exec", "bash",
            R9 + "/_sched/" + f.name]


def wsl(cmd, timeout=600):
    r = subprocess.run(_script(cmd), capture_output=True, text=True, timeout=timeout,
                       creationflags=NOWIN)
    return r.returncode, (r.stdout or "") + (r.stderr or "")


def out_paths(camp, ht, site):
    d = ROOT / "external" / f"clmu_{camp}"
    if "COLS" in ht:
        return d, [d / f"{site}_{camp}_t0.nc", d / f"{site}_{camp}_t1.nc"]
    return d, [d / f"{site}_{camp}.nc"]


def done(camp, ht, site):
    return all(p.exists() for p in out_paths(camp, ht, site)[1])


def build(camp, spec, site):
    d = f"{R9}/../../external/clmu_{camp}"
    cmd = (f"set -e; mkdir -p {d} {W}/inputs_{camp} {W}/runs_{camp}; "
           f"{PY} {W}/clmu_build.py {site} > {d}/{site}_build.log 2>&1; "
           f"rm -rf {W}/inputs_{camp}/{site}; cp -r {W}/inputs/{site} {W}/inputs_{camp}/{site}; ")
    if spec != "none":
        cmd += (f"{PY} {R9}/clmu_mod_r9.py {site} {W}/inputs_{camp}/{site} {spec} >> {d}/{site}_build.log 2>&1; "
                f"cp {W}/inputs_{camp}/{site}/r9_mod.json {d}/{site}_r9_mod.json; ")
    cmd += (f"cp {W}/inputs_{camp}/{site}/surfdata.nc {d}/{site}_surfdata.nc; "
            f"cp {W}/inputs_{camp}/{site}/run_params.json {d}/{site}_run_params.json")
    rc, out = wsl(cmd)
    return rc == 0, out[-400:]


def start(camp, ht, site):
    d = f"{R9}/../../external/clmu_{camp}"
    cmd = (f"{PY} {R9}/clmu_run_r9.py {site} {W}/inputs_{camp}/{site} {W}/runs_{camp} '{ht}' "
           f"{d}/{site}_{camp}.nc >> {d}/_run.log 2>&1")
    return subprocess.Popen(_script(cmd), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, creationflags=NOWIN)


def containers(status=None):
    f = " --filter status=" + status if status else ""
    rc, out = wsl(f"docker ps -q --filter ancestor=envdes/clmu-app:1.1{f}", timeout=60)
    return [x for x in out.split() if len(x) == 12]


def main():
    (HERE / "clmu_scheduler.pid").write_text(str(os.getpid()))
    queue = [(c, h, s, site) for c, h, s in CAMPAIGNS for site in ORDER if not done(c, h, site)]
    log(f"START pid={os.getpid()} queued={len(queue)} campaigns={[c for c, _, _ in CAMPAIGNS]}")
    rc, out = wsl("docker ps >/dev/null 2>&1 || { nohup dockerd >/var/log/dockerd.log 2>&1 & sleep 8; }; docker ps -q | wc -l", timeout=120)
    log(f"dockerd check rc={rc} {out.strip()[-80:]}")
    procs = {}
    last_state = None
    while True:
        if STOP.exists():
            log("STOP file found; exiting (running containers left as they are)")
            break
        for k, p in list(procs.items()):
            if p.poll() is not None:
                c, h, s, site = k
                log(f"finished {c} {site} rc={p.returncode} outputs={'ok' if done(c, h, site) else 'MISSING'}")
                del procs[k]
        if not queue and not procs:
            log("queue empty and nothing running; done")
            break
        wsl("for p in $(pgrep -x cesm.exe); do [ \"$(taskset -cp $p 2>/dev/null | awk -F': ' '{print $2}')\" = 0 ] && taskset -acp 0-47 $p >/dev/null 2>&1; done; true", timeout=60)
        cpu = psutil.cpu_percent(interval=5)
        paused = containers("paused")
        running = len(procs) - len(paused)
        state = (round(cpu), running, len(paused), len(queue))
        if state != last_state:
            log(f"cpu={cpu:.0f}% running={running} paused={len(paused)} queued={len(queue)}")
            last_state = state
        if cpu > PAUSE_ABOVE and running > 0:
            act = [x for x in containers() if x not in paused]
            n = max(1, int((cpu - 80.0) / 100 * psutil.cpu_count()))
            if act:
                wsl("docker pause " + " ".join(act[:n]), timeout=120)
                log(f"paused {min(n, len(act))} (cpu {cpu:.0f}%)")
        elif cpu < START_BELOW:
            if paused:
                wsl("docker unpause " + paused[0], timeout=120)
                log(f"unpaused 1 (cpu {cpu:.0f}%)")
            else:
                for _ in range(NSTART):
                    if not queue or len(procs) >= MAXPAR:
                        break
                    c, h, s, site = queue.pop(0)
                    ok, msg = build(c, s, site)
                    if ok:
                        procs[(c, h, s, site)] = start(c, h, site)
                        log(f"started {c} {site} ({h}, {s})")
                    else:
                        log(f"BUILD FAILED {c} {site}: {msg}")
        time.sleep(25)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # keep a trace in the log
        log(f"CRASH {type(e).__name__}: {e}")
        raise
