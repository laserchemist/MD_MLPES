#!/usr/bin/env python3
"""Create the run folders for the CH2 twist sweep of the CH2OO UV close-out. Standard library.

    python3 examples/closeout/setup_twist.py runs [--k 2.0,1.0,0.5,0.0] [--seeds 0,1,2] [--n-traj 300]

The package-4 UV runs (37_uv_ch2free_s*) hold the CH2 out-of-plane motion with one restraint, 2 eV/rad^2 on the
twist and on the wag, on every state, and start planar: the twist never takes energy. For each twist curvature k
and seed this writes 38_twist_k<k>_s<seed>/ (never overwriting a file that exists), a copy of 37_uv_ch2free_s<seed>
with
    [uv_dyn] sample_out_of_plane = true   (the twist and wag get zero-point motion: non-planar starts)
             twist_k = k, wag_k = 2.0     (k = 2.0: only the zero-point motion changes; k = 0: free CH2 rotation)
and its data/ (refs, transition dipoles, couplings), models/ (fitted transition dipoles) and results/uv_states.json
copied, so only uv_spectrum and uv_fssh need to run (run_closeout.sh twistsweep).

The ab initio curvatures to compare with come from the uv_twist stage (run_closeout.sh twist).
See docs/uv_closeout.md, section 9.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from setup_closeout import drop_sections, write  # noqa: E402

SWEEP = '''
[uv_dyn]
n_traj = {n_traj}
wavelengths_nm = [388.86, 417.29]
jobs = 4
sample_out_of_plane = true     # twist and wag start with zero-point motion
twist_k = {k}                  # eV/rad^2, CH2 twist curvature (restraint on every state; 37 runs: 2.0, planar start)
wag_k = 2.0
align_shift_eV = {shift}        # the 37 run's band shift, so every k starts at the same photon energies
'''


def tag(k):
    return f'{k:g}'.replace('.', 'p')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', help='the runs folder (holds 37_uv_ch2free_s*)')
    ap.add_argument('--k', default='2.0,1.0,0.5,0.0', help='twist curvatures (eV/rad^2)')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--n-traj', type=int, default=300, help='trajectories per wavelength (389, 417 nm)')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    runs = Path(a.runs).expanduser().resolve()
    ks = [float(v) for v in a.k.split(',')]
    for s in [int(v) for v in a.seeds.split(',')]:
        src = runs / f'37_uv_ch2free_s{s}'
        for need in ('config.toml', 'data/refs.npz', 'data/tdm.npz', 'results/uv_states.json', 'results/uv_spectrum.json'):
            if not (src / need).exists():
                sys.exit(f'{src / need} not found: run run_closeout.sh p4uv first')
        base = drop_sections((src / 'config.toml').read_text(), ['uv_dyn', 'uv_ch2_force', 'uv_twist'])
        shift = json.loads((src / 'results' / 'uv_spectrum.json').read_text())['shift_to_experiment_eV']
        base = '\n'.join(l for l in base.splitlines() if not l.startswith('# Package 4 UV run')) + '\n'
        for k in ks:
            d = runs / f'38_twist_k{tag(k)}_s{s}'
            print(f'{d.name} (twist curvature {k:g} eV/rad^2, 36_ch2free seed {s})')
            txt = (f'# CH2 twist sweep (setup_twist.py, {time.strftime("%Y-%m-%d")}): copy of {src.name} with '
                   f'twist zero-point motion and twist_k = {k:g}. Stages: uv_spectrum, uv_fssh\n'
                   + base + SWEEP.format(n_traj=a.n_traj, k=k, shift=f'{shift:.4f}'))
            write(d / 'config.toml', txt, a.dry_run)
            if a.dry_run:
                continue
            for sub in ('data/refs.npz', 'data/tdm.npz', 'data/nacs.npz', 'results/uv_states.json'):
                if (src / sub).exists() and not (d / sub).exists():
                    (d / sub).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / sub, d / sub)
            for f in (src / 'models').glob('tdm_*'):
                if not (d / 'models' / f.name).exists():
                    (d / 'models').mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, d / 'models' / f.name)
    print('next: bash examples/closeout/run_closeout.sh twistsweep')


if __name__ == '__main__':
    main()
