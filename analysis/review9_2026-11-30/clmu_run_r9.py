"""Run one CLM-Urban (CLMU5) single-point case through pyclmuapp/docker.
Identical to /root/clmu_work/clmu_run.py (coldstart, one recycled spin-up year,
urban_hac OFF, half-hourly history) except that the input directory, run
directory and history type are arguments.
Usage: clmu_run_r9.py <SITE> <input_dir> <runs_root> <hist_type> <out_nc>"""
import os, sys, json, time, shutil
from pyclmuapp import usp_clmu

site, indir, runs_root, hist_type, out_nc = sys.argv[1:6]
params = json.load(open(f"{indir}/run_params.json"))
case = "g1_" + site.replace("-", "_")
pwd = f"{runs_root}/{site}"
if os.path.exists(pwd):
    shutil.rmtree(pwd)
os.makedirs(pwd)
usp = usp_clmu(pwd=pwd)
if "COLS" in hist_type:
    # The packaged usp_1.1.sh writes the full ~70-field list to every tape; at column level
    # one of those fields cannot be written (PIO "Numeric conversion not representable").
    # pyclmuapp keeps an existing <input>/usp/usp.sh, so pre-place a copy whose SECOND tape
    # carries only the three fields the view reconstruction needs. Tape 1 is untouched.
    import re, pyclmuapp
    src = os.path.join(os.path.dirname(pyclmuapp.__file__), "scripts", "usp_1.1.sh")
    txt = open(src).read()
    lines = txt.split("\n")
    n = 0
    for i, ln in enumerate(lines):
        if ln.lstrip().startswith('echo "hist_fincl2='):
            lines[i] = ln[:len(ln) - len(ln.lstrip())] + "echo \"hist_fincl2='FIRE','TG','FLDS'\" >> user_nl_clm_jj"
            n += 1
    txt = "\n".join(lines)
    assert n == 2, n
    os.makedirs(os.path.join(usp.input_path, "usp"), exist_ok=True)
    open(os.path.join(usp.input_path, "usp", "usp.sh"), "w").write(txt)
t0 = time.time()
out = usp.run(case_name=case, SURF=f"{indir}/surfdata.nc", FORCING=f"{indir}/forcing.nc",
              ATM_DOM=f"{indir}/domain.nc", RUN_STARTDATE=params["RUN_STARTDATE"],
              START_TOD=params["START_TOD"], STOP_OPTION=params["STOP_OPTION"],
              STOP_N=params["STOP_N"], RUN_TYPE="coldstart", hist_type=hist_type,
              hist_nhtfrq=1, hist_mfilt=1000000000, urban_hac="OFF", iflog=True,
              logfile=f"{pwd}/pyclmuapprun.log")
nc = sorted(o for o in out if o.endswith("clm.nc"))
if not nc:
    print(f"{site} FAILED no history ({time.time()-t0:.0f}s)"); sys.exit(1)
if len(nc) == 1:
    shutil.copy2(nc[0], out_nc)
else:  # several history tapes: keep all; the evaluation identifies GRID/COLS by dimensions
    for i, f in enumerate(nc):
        shutil.copy2(f, out_nc.replace(".nc", f"_t{i}.nc"))
print(f"{site} OK {time.time()-t0:.0f}s tapes={len(nc)} -> {out_nc}")
