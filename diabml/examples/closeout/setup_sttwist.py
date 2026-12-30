#!/usr/bin/env python3
"""Create the run folders for the bright-state twist test of the CH2OO UV close-out. Standard library.

    python3 examples/closeout/setup_sttwist.py runs [--k none,-0.5,-1.5,-2.5] [--seeds 0,1,2] [--n-traj 300]

uv_twist found the bright state's ab initio CH2 twist curvature negative near the Franck-Condon region (grid median
-0.7 to -2.5 eV/rad^2 at r_OO < 2.2 A, against +2.1 on S0), and every state's near 0 beyond 2.2 A. For each S1
value k and seed this writes 40_sttw_k<k>_s<seed>/, a copy of 37_uv_ch2free_s<seed> with
    [uv_dyn] align = "eavl", fix_energy = true   (every trajectory: E_avl = h nu - D0 of the experiment)
             sample_out_of_plane = true           (twist and wag zero-point motion)
             state_twist_near = [2.1, k, 3.8, 0.3], state_twist_far = 0 (switch at r_OO 2.0 A)
k = none: the control (same settings, the restraint's 2.0 eV/rad^2 twist on every state). Then uv_spectrum and
uv_fssh (run_closeout.sh sttwist). Never overwrites a file that exists. See docs/uv_closeout.md, section 11.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

UV_DYN = '''[uv_dyn]
n_traj = {n_traj}
wavelengths_nm = [388.86, 417.29]
jobs = 4
align = "eavl"                 # E_avl = h nu - D0 (Vansco et al. 2017), not the band peak
fix_energy = true              # the same total energy for every trajectory
sample_out_of_plane = true     # twist and wag zero-point motion
twist_k = 2.0
wag_k = 2.0
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs')
    ap.add_argument('--k', default='none,-0.5,-1.5,-2.5')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--n-traj', type=int, default=300)
    a = ap.parse_args()
    runs = Path(a.runs).expanduser().resolve()
    for s in [int(v) for v in a.seeds.split(',')]:
        src = runs / f'37_uv_ch2free_s{s}'
        for need in ('config.toml', 'data/refs.npz', 'data/tdm.npz', 'results/uv_states.json'):
            if not (src / need).exists():
                sys.exit(f'{src / need} not found')
        base = re.sub(r'(?ms)^\[uv_dyn\]\n.*?(?=^\[|\Z)', '', (src / 'config.toml').read_text())
        for k in a.k.split(','):
            d = runs / f'40_sttw_k{k}_s{s}'
            if (d / 'config.toml').exists():
                print(f'  exists, left as is: {d / "config.toml"}')
                continue
            add = UV_DYN.format(n_traj=a.n_traj)
            if k != 'none':
                add += f'state_twist_near = [2.1, {float(k)}, 3.8, 0.3]   # S0..S3, eV/rad^2 (r_OO < 2 A)\n'
                add += 'state_twist_far = [0.0, 0.0, 0.0, 0.0]\n'
            d.mkdir(parents=True, exist_ok=True)
            (d / 'config.toml').write_text(base.rstrip() + '\n\n' + add)
            for sub in ('data/refs.npz', 'data/tdm.npz', 'data/nacs.npz', 'results/uv_states.json'):
                if (src / sub).exists():
                    (d / sub).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src / sub, d / sub)
            (d / 'models').mkdir(exist_ok=True)
            for f in (src / 'models').glob('tdm_*'):
                shutil.copy2(f, d / 'models' / f.name)
            print(f'  write {d}')
    print('next: bash examples/closeout/run_closeout.sh sttwist')


if __name__ == '__main__':
    main()
