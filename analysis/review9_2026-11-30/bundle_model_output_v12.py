"""Build model_output_v1.2.0.tar.gz for the Zenodo v1.2.0 deposit of nocturnal-dtsa-benchmark.

Only files that the archived analysis scripts read (or the run logs and inputs of those runs)
are included; run folders that also hold artefacts of other lines of work are filtered.
Writes the tarball and a JSON manifest (path, bytes, sha256) next to it.
"""
import hashlib, json, os, glob, tarfile, sys, time

PROJ = str(__import__('pathlib').Path(__file__).resolve().parents[2])
CLMIN = os.environ.get('CLMU_INPUTS_DIR', os.path.join(PROJ, 'external', 'clmu_inputs'))
OUT = os.environ.get('BUNDLE_OUT_DIR', os.getcwd())
TAR = os.path.join(OUT, 'model_output_v1.2.0.tar.gz')
MAN = os.path.join(OUT, 'model_output_v1.2.0_manifest.json')

SITES = sorted(os.path.basename(p) for p in glob.glob(os.path.join(PROJ, 'external', 'teb_spinup10', '*'))
               if os.path.isdir(p) and not os.path.basename(p).startswith('_'))
files = []   # (absolute source path, archive name)

def add(src, arc):
    if os.path.isfile(src):
        files.append((src, arc))
        return True
    return False

ext = os.path.join(PROJ, 'external')
# (a) CLM-Urban campaign output and logs
for d in ['clmu_baseline19', 'clmu_albedo19', 'clmu_spinup19']:
    for f in sorted(glob.glob(os.path.join(ext, d, '*'))):
        if os.path.isfile(f):
            add(f, 'external/%s/%s' % (d, os.path.basename(f)))
# (b) CLM-Urban per-record inputs
clm_sites = sorted(os.path.basename(p) for p in glob.glob(os.path.join(CLMIN, '*')) if os.path.isdir(p))
for s in clm_sites:
    for f in ['surfdata.nc', 'domain.nc', 'forcing.nc', 'run_params.json']:
        add(os.path.join(CLMIN, s, f), 'external/clmu_inputs/%s/%s' % (s, f))
# (c) TEB constrained campaigns
for d, keep in [('teb_albedo19', ['LWU_alb.txt', 'input.nml', 'driver.log', 'output/SWD.txt', 'output/SWU.txt']),
                ('teb_spinup10', ['LWU_spin.txt', 'input.nml', 'driver.log'])]:
    for f in sorted(glob.glob(os.path.join(ext, d, '*'))):
        if os.path.isfile(f):
            add(f, 'external/%s/%s' % (d, os.path.basename(f)))
    for s in SITES:
        for k in keep:
            add(os.path.join(ext, d, s, *k.split('/')), 'external/%s/%s/%s' % (d, s, k))
    add(os.path.join(ext, d, '_validate_AU-Preston', 'output', 'LWU.txt'),
        'external/%s/_validate_AU-Preston/output/LWU.txt' % d)
# (d) TEB baseline shortwave and emissivity outputs read by the constrained/provenance scripts
for s in SITES:
    for k in ['SWD.txt', 'SWU.txt', 'EMIS_TOWN.txt']:
        add(os.path.join(ext, 'teb_runs', s, 'output', k), 'external/teb_runs/%s/output/%s' % (s, k))
# (e) TEB material-probe outputs read by the provenance script
for case in sorted(glob.glob(os.path.join(ext, 'teb_probe', '*__*'))):
    c = os.path.basename(case)
    for k in ['LWU.txt', 'EMIS_TOWN.txt']:
        add(os.path.join(case, 'output', k), 'external/teb_probe/%s/output/%s' % (c, k))
# (f) auxiliary SUEWS runs (six gate records), complete
for f in sorted(glob.glob(os.path.join(ext, 'suews_g1', '**', '*'), recursive=True)):
    if os.path.isfile(f):
        add(f, 'external/suews_g1/' + os.path.relpath(f, os.path.join(ext, 'suews_g1')).replace(os.sep, '/'))

# (g) review-9 TEB campaigns: decks, modification logs, driver logs, LWU output, precipitation forcing
for camp in ['teb_rain19', 'teb_r9lcz', 'teb_r9lczalb', 'teb_r9best', 'teb_r9p_TC_half', 'teb_r9p_TC_double',
             'teb_r9p_TI_half', 'teb_r9p_TI_double', 'teb_r9p_ROOF_light', 'teb_r9p_EMIS_low']:
    add(os.path.join(ext, camp, '_run.log'), 'external/%s/_run.log' % camp)
    for s in SITES:
        for k in ['input.nml', 'r9_mod.json', 'driver.log', 'output/LWU.txt']:
            add(os.path.join(ext, camp, s, *k.split('/')), 'external/%s/%s/%s' % (camp, s, k))
        if camp == 'teb_rain19':
            for k in ['input/Forc_RAIN.txt', 'input/Forc_SNOW.txt']:
                add(os.path.join(ext, camp, s, *k.split('/')), 'external/%s/%s/%s' % (camp, s, k))
# (h) TEB baseline facet output used by the radiometer-view reconstruction
for s in SITES:
    for k in ['T_ROOF1.txt', 'LWD.txt', 'LWU_base.txt']:
        add(os.path.join(ext, 'teb_runs', s, 'output', k), 'external/teb_runs/%s/output/%s' % (s, k))
# (i) review-9 CLM-Urban campaigns: history files (grid and column tapes), surface data, logs
for d in sorted(glob.glob(os.path.join(ext, 'clmu_r9*'))):
    for f in sorted(glob.glob(os.path.join(d, '*'))):
        if os.path.isfile(f):
            add(f, 'external/%s/%s' % (os.path.basename(d), os.path.basename(f)))
# (j) review-9 CLM-Urban precipitation-corrected forcing (staged from WSL inputs_r9precip / inputs_r9best)
for camp in ['r9precip', 'r9best']:
    for f in sorted(glob.glob(os.path.join(OUT, '_staging_r9', camp, '*', 'forcing.nc'))):
        s = os.path.basename(os.path.dirname(f))
        add(f, 'external/clmu_inputs_%s/%s/forcing.nc' % (camp, s))
print('sites', len(SITES), 'clm input sites', len(clm_sites), 'files', len(files))
total = sum(os.path.getsize(a) for a, _ in files)
print('raw bytes %.2f GB' % (total / 1e9))
if '--dry' in sys.argv:
    sys.exit(0)

man = []
t0 = time.time()
with tarfile.open(TAR, 'w:gz', compresslevel=6) as tf:
    for src, arc in files:
        h = hashlib.sha256()
        with open(src, 'rb') as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b''):
                h.update(chunk)
        man.append({'path': arc, 'bytes': os.path.getsize(src), 'sha256': h.hexdigest()})
        tf.add(src, arcname='model_output/' + arc)
h = hashlib.sha256()
with open(TAR, 'rb') as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b''):
        h.update(chunk)
json.dump({'archive': os.path.basename(TAR), 'archive_bytes': os.path.getsize(TAR),
           'archive_sha256': h.hexdigest(), 'n_files': len(man), 'raw_bytes': total,
           'built_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'files': man},
          open(MAN, 'w', encoding='utf-8'), indent=1)
print('done in %.0f s, archive %.2f GB, sha256 %s' % (time.time() - t0, os.path.getsize(TAR) / 1e9, h.hexdigest()))
