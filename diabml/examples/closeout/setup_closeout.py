#!/usr/bin/env python3
"""Create the run folders for the CH2OO UV close-out (work packages 1-3). Standard library only.

    python3 examples/closeout/setup_closeout.py runs --orca /path/to/orca_folder [--dry-run]

Starting from the existing runs 26_exit_grid, 27_fc_weighted and 28_uv_fcw it writes (never overwriting a file
that exists, except config.toml of run 28, which is backed up first and only appended to):

  33_exit2/                  package 2: exit-channel grid (r_OO 1.9-3.0 A x a_COO 65-110 deg x r_CO 1.15-1.45 A),
                             refs from 26_exit_grid, training settings of 27_fc_weighted (region weight + coupling
                             fit, seeds 0-2), [uv_exit_check] against run 28's uv_ch2_force results
  34_uv_exit2_s0, _s1, _s2/  package 2: UV runs with the retrained models (one per seed): tdm_fit, uv_spectrum,
                             uv_fssh at 355, 388.86, 417.29 nm (700 trajectories each)
  35_wp_smoke/               package 3: a coarse, 30 fs wavepacket on run 28's model (10-15 min check of the set-up)
  28_uv_fcw/config.toml      + [uv_band_close] (package 1) and [uv_wp] (package 3) sections if missing

See docs/uv_closeout.md for what each stage does and the order to run them in.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

HEADER = re.compile(r'^\s*\[\[?\s*([^\]\s]+)\s*\]\]?')


def sections(text):
    """[(name or None for the preamble, lines)] in order."""
    out, name, cur = [], None, []
    for line in text.splitlines():
        m = HEADER.match(line)
        if m:
            out.append((name, cur))
            name, cur = m.group(1), [line]
        else:
            cur.append(line)
    out.append((name, cur))
    return out


def drop_sections(text, names):
    """The config text without the sections (and array-of-table entries) whose name is in names or starts with
    one of them plus a dot."""
    keep = []
    for name, lines in sections(text):
        if name and any(name == n or name.startswith(n + '.') for n in names):
            continue
        keep += lines
    return '\n'.join(keep).rstrip() + '\n'


def has_section(text, name):
    return any(n == name for n, _ in sections(text))


def write(path, text, dry):
    if path.exists():
        print(f'  exists, left as is: {path}')
        return
    print(f'  write {path}')
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def copy(src, dst, dry):
    if dst.exists():
        print(f'  exists, left as is: {dst}')
        return
    if not src.exists():
        print(f'  WARNING: {src} not found (needed for {dst.parent.parent.name})')
        return
    print(f'  copy {src.name} -> {dst}')
    if not dry:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


EXIT_GRID = '''
[fill]                         # package 2: the exit-channel grid (stage fill writes data/proposed.npz from the boxes)
min_distance = 0.4             # grid steps ([active.length_scales]) from existing points and from each other
committee = true               # train the committee first: its error at the new points before training on them
max_points = 400

[[fill.box]]                   # r_OO 1.9-3.0 A, where uv_ch2_force found the ab initio C-O force 3-4x the model's;
r_OO  = [1.9, 2.0, 2.1, 2.2, 2.35, 2.5, 2.65, 2.8, 3.0]          # a_COO and r_CO span the run-28 FSSH paths there
a_COO = [65.0, 80.0, 95.0, 110.0]
r_CO  = [1.15, 1.22, 1.29, 1.36, 1.45]

[uv_exit_check]                # models vs the ab initio C-O force along run-28 FSSH trajectories (no ORCA)
source = "../28_uv_fcw/results/uv_ch2_force.json"
baseline = "../../27_fc_weighted/models/coupfit_w0.1_seed1.pt"
models = []                    # empty: every models/coupfit_*_seed*.pt of this run
'''

UV_RUN = '''
[uv]
model = "../../33_exit2/models/coupfit_w0.1_seed{seed}.pt"

[uv_dyn]
n_traj = 700
wavelengths_nm = [355.0, 388.86, 417.29]
jobs = 4

[uv_ch2_force]                 # rerun the CH2 / C-O force test on this model's trajectories (optional, ORCA)
n_traj = 12
source_run = ""
'''

BAND_CLOSE = '''
[uv_band_close]                # package 1 (stage uv_band_close): moments vs Ting, MRCI f reweighting, cc-pVQZ points
qz = true
qz_mrci = true
qz_points = 5
jobs = 6
maxcore = 4000
'''

WP = '''
[uv_wp]                        # package 3 (stages uv_wavepacket, uv_fssh3): defaults in diabml/workflow/config.py
t_max_fs = 300.0
jobs = 2
fssh_n_traj = 500
fssh_jobs = 4
'''

SMOKE = '''# Package 3 smoke test (coarse grid, 30 fs): checks the wavepacket set-up on run 28's model in ~10-15 min.
#   python -m diabml.workflow.ch2oo uv_wavepacket runs/35_wp_smoke --jobs 2
# Numbers from this run are NOT results (grid too coarse, time too short for product fluxes).
[run]
name = "wp_smoke"
description = "Coarse wavepacket check on the run-28 model"
threads = 4

[uv]
model = "../../27_fc_weighted/models/coupfit_w0.1_seed1.pt"

[uv_wp]
R = [1.0, 6.5, 0.025]
r = [1.06, 1.88, 24]
n_gamma = 48
t_max_fs = 30.0
R_cap = 5.5
R_flux = 5.0
jobs = 2
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', help='the runs folder (holds 26_exit_grid, 27_fc_weighted, 28_uv_fcw)')
    ap.add_argument('--orca', default='', help='ORCA folder for the exit-grid compute stage')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    runs = Path(a.runs).expanduser().resolve()
    r26, r27, r28 = runs / '26_exit_grid', runs / '27_fc_weighted', runs / '28_uv_fcw'
    for r in (r26, r27, r28):
        if not (r / 'config.toml').exists():
            sys.exit(f'{r}/config.toml not found')
    dry = a.dry_run

    # ---- 33_exit2
    print('33_exit2 (package 2: exit-channel grid + retrain)')
    t = (r27 / 'config.toml').read_text()
    t = drop_sections(t, ['fill', 'uv_exit_check', 'compute'])
    t = re.sub(r'(?m)^(name\s*=\s*).*$', r'\1"exit2"', t, count=1)
    t = re.sub(r'(?m)^(description\s*=\s*).*$', r'\1"Exit-channel grid r_OO 1.9-3.0 A (C-O force), refit as run 27"',
               t, count=1)
    t = re.sub(r'(?m)^(threads\s*=\s*).*$', r'\g<1>8', t, count=1)
    # fill / compute / merge belong to active-learning runs: [active] enabled must be true (propose is not run)
    t = re.sub(r'(?ms)(^\[active\]\s*\n(?:#.*\n)*)enabled\s*=\s*false[^\n]*',
               r'\1enabled = true                 # fill + compute + merge need it on (propose is NOT run here)', t,
               count=1)
    head = ('# Package 2 (written by examples/closeout/setup_closeout.py, ' + time.strftime('%Y-%m-%d') + '):\n'
            '# exit-channel grid where uv_ch2_force found the model C-O force 3-4x too weak; training as run 27.\n'
            '#   refs -> ladder -> fill -> compute (ORCA) -> merge -> train -> uv_exit_check  (do NOT run propose/all)\n')
    t = head + re.sub(r'(?m)^\[train\]', '[train]', t)
    orca = f'orca = "{a.orca}"\n' if a.orca else ''
    t += ('\n[compute]\nengine = "orca"                  # new points with ORCA: lowest of scratch + neighbour orbitals\n'
          'neighbours = 2\njobs = 8\n' + orca) + EXIT_GRID
    write(runs / '33_exit2' / 'config.toml', t, dry)

    # ---- 34_uv_exit2_s*
    base = (r28 / 'config.toml').read_text()
    base = drop_sections(base, ['uv', 'uv_dyn', 'uv_ch2_force', 'uv_fc_check', 'uv_band_close', 'uv_wp',
                                'uv_exit_check', 'fill', 'explore'])
    for s in (0, 1, 2):
        d = runs / f'34_uv_exit2_s{s}'
        print(f'{d.name} (package 2: UV run with 33_exit2 seed {s})')
        txt = (f'# Package 2 UV run, model 33_exit2 seed {s} (setup_closeout.py). Stages: tdm_fit, uv_spectrum, uv_fssh\n'
               + re.sub(r'(?m)^(name\s*=\s*).*$', f'\\1"uv_exit2_s{s}"', base, count=1)
               + UV_RUN.format(seed=s).replace('source_run = ""\n', ''))
        write(d / 'config.toml', txt, dry)
        for f in ('refs.npz', 'tdm.npz', 'nacs.npz'):
            copy(r28 / 'data' / f, d / 'data' / f, dry)
        copy(r28 / 'results' / 'uv_states.json', d / 'results' / 'uv_states.json', dry)   # bright state (uv_spectrum)

    # ---- 35_wp_smoke
    print('35_wp_smoke (package 3 set-up check)')
    write(runs / '35_wp_smoke' / 'config.toml', SMOKE, dry)
    for f in ('refs.npz',):
        copy(r28 / 'data' / f, runs / '35_wp_smoke' / 'data' / f, dry)
    copy(r28 / 'models' / 'tdm_diabatic.pt', runs / '35_wp_smoke' / 'models' / 'tdm_diabatic.pt', dry)
    copy(r28 / 'models' / 'tdm_diabatic.json', runs / '35_wp_smoke' / 'models' / 'tdm_diabatic.json', dry)

    # ---- 28_uv_fcw additions
    print('28_uv_fcw (packages 1 and 3 run here)')
    c28 = r28 / 'config.toml'
    t = c28.read_text()
    add = ''
    if not has_section(t, 'uv_band_close'):
        add += BAND_CLOSE
    if not has_section(t, 'uv_wp'):
        add += WP
    if add:
        bak = r28 / f'config.toml.before_closeout'
        print(f'  append {", ".join(n for n in ("uv_band_close", "uv_wp") if not has_section(t, n))} to {c28} '
              f'(copy in {bak.name})')
        if not dry:
            if not bak.exists():
                shutil.copy2(c28, bak)
            c28.write_text(t.rstrip() + '\n' + add)
    else:
        print('  [uv_band_close] and [uv_wp] already present: unchanged')
    print('done' + (' (dry run: nothing written)' if dry else ''))


if __name__ == '__main__':
    main()
