#!/usr/bin/env python3
"""Create the run folders for work package 4 of the CH2OO UV close-out (free the symmetric CH2). Standard library.

    python3 examples/closeout/setup_package4.py runs --orca /path/to/orca_folder [--source-run 34_uv_exit2_s2]

From runs 33_exit2 (package 2: data, training settings) and 34_uv_exit2_s<best> (package 2: UV run whose
trajectories give the geometries) it writes, never overwriting a file that exists:

  36_ch2free/                5-D data and model (r_OO, a_COO, r_CO, r_CH, a_HCO): ch2_lift -> refs -> ladder ->
                             ch2_sample -> compute (ORCA) -> merge -> train
  37_uv_ch2free_s0, _s1, _s2/  UV runs with the 5-D models (one per seed): uv_states, tdm_fit, uv_spectrum, uv_fssh,
                             uv_ch2_force. Their data/ files (refs, nacs, tdm: run 28's, lifted) are copied from 36_ch2free/data/lifted/uv/ by
                             run_closeout.sh p4uv once 36 is trained.

See docs/uv_closeout.md, "Package 4", for what each stage does.
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_closeout import drop_sections, write  # noqa: E402

LIFT = '''
[ch2_free]                     # package 4 (diabml/workflow/ch2_free.py); other settings: defaults in workflow/config.py
source = "../33_exit2/data"    # ch2_lift: the 3-D data to lift to 5-D
uv_data = "../28_uv_fcw/data"     # UV-run data (refs + transition dipoles), lifted to data/lifted/uv/
source_run = "../{source_run}" # ch2_sample: trajectories of the best package-2 UV run
n_traj = 40                    # per wavelength in its fssh.jsonl (355, 389, 417 nm)
n_points = 800                 # + ~100 asymptote points at r_OO = 8 A
'''

UV_RUN = '''
[uv]
model = "../../36_ch2free/models/coupfit_w0.1_seed{seed}.pt"

[uv_dyn]
n_traj = 700
wavelengths_nm = [355.0, 388.86, 417.29]
jobs = 4

[uv_ch2_force]                 # CH2 / C-O force test on this model's trajectories (ORCA): the check of package 4
n_traj = 12
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', help='the runs folder (holds 33_exit2, 34_uv_exit2_s*, 28_uv_fcw)')
    ap.add_argument('--orca', default='', help='ORCA folder for the compute stage')
    ap.add_argument('--source-run', default='34_uv_exit2_s2', help='package-2 UV run for the trajectories')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    runs = Path(a.runs).expanduser().resolve()
    r33, rsrc = runs / '33_exit2', runs / a.source_run
    for r, need in ((r33, 'data/refs.npz'), (rsrc, 'data/fssh.jsonl'), (runs / '28_uv_fcw', 'data/tdm.npz'), (runs / '28_uv_fcw', 'data/refs.npz')):
        if not (r / need).exists():
            sys.exit(f'{r / need} not found')
    dry = a.dry_run

    # ---- 36_ch2free
    print('36_ch2free (package 4: 5-D data + model)')
    t = (r33 / 'config.toml').read_text()
    t = drop_sections(t, ['fill', 'uv_exit_check', 'ch2_free'])
    t = '\n'.join(l for l in t.splitlines() if not l.startswith('#')) + '\n'      # 33's header comments
    t = re.sub(r'(?m)^(name\s*=\s*).*$', r'\1"ch2free"', t, count=1)
    t = re.sub(r'(?m)^(description\s*=\s*).*$', r'\1"Free symmetric CH2: 5-D surface (r_CH, a_HCO added), package 4"',
               t, count=1)
    t = re.sub(r'(?m)^file\s*=.*$', 'file = "data/lifted/refs.npz"   # written by ch2_lift (the 33_exit2 data in 5-D)',
               t, count=1)
    t = re.sub(r'(?m)^center\s*=\s*\{(.*)\}\s*$', lambda m: 'center = {' + m.group(1).rstrip() +
               ', r_CH = 1.08, a_HCO = 120.0}', t, count=1)
    t = re.sub(r'(?m)^widths\s*=\s*\{(.*)\}\s*$', lambda m: 'widths = {' + m.group(1).rstrip() +
               ', r_CH = 0.04, a_HCO = 5.0}', t, count=1)
    t = re.sub(r'(?m)^(\[active\.length_scales\][^\n]*\n(?:[^\[\n][^\n]*\n)*)',
               lambda m: m.group(1) + 'r_CH = 0.03\na_HCO = 4.0\n', t, count=1)
    t = re.sub(r'(?m)^jobs\s*=\s*8\s*$', 'jobs = 12                       # ORCA runs in parallel (1 core each)', t, count=1)
    if a.orca:
        t = re.sub(r'(?m)^orca\s*=.*$', f'orca = "{a.orca}"', t, count=1)
    head = ('# Package 4 (written by examples/closeout/setup_package4.py, ' + time.strftime('%Y-%m-%d') + '):\n'
            '# free the symmetric CH2 (mean C-H bond, mean H-C-O angle), which carries almost all of the CH2\n'
            '# reorganization energy uv_ch2_force found along the trajectories; data and training as 33_exit2.\n'
            '#   ch2_lift -> refs -> ladder -> ch2_sample -> compute (ORCA) -> merge -> train  (no propose/fill/all)\n')
    t = head + t + LIFT.format(source_run=a.source_run)
    write(runs / '36_ch2free' / 'config.toml', t, dry)

    # ---- 37_uv_ch2free_s*
    base = (rsrc / 'config.toml').read_text()
    base = drop_sections(base, ['uv', 'uv_dyn', 'uv_ch2_force', 'uv_fc_check', 'uv_band_close', 'uv_wp',
                                'uv_exit_check', 'fill', 'explore', 'ch2_free'])
    base = '\n'.join(l for l in base.splitlines() if not l.startswith('# Package 2 UV run')) + '\n'
    for s in (0, 1, 2):
        d = runs / f'37_uv_ch2free_s{s}'
        print(f'{d.name} (package 4: UV run with 36_ch2free seed {s})')
        txt = (f'# Package 4 UV run, 5-D model 36_ch2free seed {s} (setup_package4.py). '
               f'Stages: uv_states, tdm_fit, uv_spectrum, uv_fssh, uv_ch2_force\n'
               + re.sub(r'(?m)^(name\s*=\s*).*$', f'\\1"uv_ch2free_s{s}"', base, count=1)
               + UV_RUN.format(seed=s))
        write(d / 'config.toml', txt, dry)
    print('next: bash examples/closeout/run_closeout.sh p4build   (then p4uv)')


if __name__ == '__main__':
    main()
