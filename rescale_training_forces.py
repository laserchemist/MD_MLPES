#!/usr/bin/env python3
"""
Check, and if needed fix, the force units of a training .npz file.

Training files written before Dec 2026 store forces ANGSTROM_TO_BOHR² ≈ 3.571×
too small (PSI4 gradient was divided by ANGSTROM_TO_BOHR instead of multiplied;
see modules/force_units.py).  This script measures the factor from the data
itself (energy differences of nearby frames vs. force work) and writes a
corrected copy.  The input file is never modified.

Usage:
    # Report only
    python3 rescale_training_forces.py --input data.npz --check-only

    # Write a corrected copy (default output: <input>_forcesfixed.npz)
    python3 rescale_training_forces.py --input data.npz

    # Several files
    python3 rescale_training_forces.py --input a.npz b.npz
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(REPO_ROOT))

from modules.force_units import (force_energy_slope, classify_slope,
                                 LEGACY_FORCE_FACTOR)


def process(path: Path, out: Path | None, check_only: bool,
            max_pair_dist: float, force: bool) -> str:
    data = dict(np.load(path, allow_pickle=True))
    for k in ('coordinates', 'energies', 'forces'):
        if k not in data:
            print(f"  {path}: no '{k}' array — skipped")
            return 'skipped'
    stats = force_energy_slope(data['coordinates'], data['energies'],
                               data['forces'], max_pair_dist=max_pair_dist)
    verdict = classify_slope(stats['slope'])
    print(f"  {path}")
    print(f"    pairs={stats['n_pairs']}  slope dE/(-F·dx)={stats['slope']:.3f}  "
          f"R²={stats['r2']:.4f}  → {verdict}")
    if check_only or verdict == 'ok':
        return verdict
    if verdict == 'unknown' and not force:
        print("    Slope matches neither 1 nor ANGSTROM_TO_BOHR²; not rescaling "
              "(use --force to apply ×ANGSTROM_TO_BOHR² anyway).")
        return verdict

    data['forces'] = np.asarray(data['forces'], float) * LEGACY_FORCE_FACTOR
    data['forces_unit_note'] = np.array(
        f'forces ×{LEGACY_FORCE_FACTOR:.6f} (ANGSTROM_TO_BOHR²) by '
        f'rescale_training_forces.py; source {path.name}; '
        f'measured slope {stats["slope"]:.4f}')
    out = out or path.with_name(path.stem + '_forcesfixed.npz')
    np.savez(out, **data)
    check = force_energy_slope(data['coordinates'], data['energies'],
                               data['forces'], max_pair_dist=max_pair_dist)
    print(f"    wrote {out}  (new slope {check['slope']:.3f})")
    return 'fixed'


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--input', nargs='+', required=True, help='training .npz file(s)')
    ap.add_argument('--output', default=None,
                    help='output path (single input only); default <input>_forcesfixed.npz')
    ap.add_argument('--check-only', action='store_true', help='report, write nothing')
    ap.add_argument('--max-pair-dist', type=float, default=0.05,
                    help='max distance (Å, all coordinates) between paired frames')
    ap.add_argument('--force', action='store_true',
                    help='rescale even when the measured slope is ambiguous')
    args = ap.parse_args()
    if args.output and len(args.input) > 1:
        ap.error('--output only works with a single --input')
    for p in args.input:
        out = Path(args.output) if args.output else None
        if out is not None and out.resolve() == Path(p).resolve():
            ap.error('--output must differ from --input')
        try:
            process(Path(p), out, args.check_only, args.max_pair_dist, args.force)
        except ValueError as e:
            print(f"  {p}: {e}")


if __name__ == '__main__':
    main()
