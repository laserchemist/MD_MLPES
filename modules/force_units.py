"""
Force-unit consistency check and repair for stored training data.

Background (Dec 2026)
---------------------
Until December 2026 every PSI4 driver in this repo converted the gradient with

    forces = -grad_bohr / ANGSTROM_TO_BOHR        # WRONG

PSI4 returns Hartree/Bohr, and 1 Ha/Bohr = ANGSTROM_TO_BOHR Ha/Å, so the
correct conversion is ``-grad_bohr * ANGSTROM_TO_BOHR``.  Forces stored in
training ``.npz`` files written before the fix are therefore too small by
ANGSTROM_TO_BOHR² ≈ 3.571.  Energies and geometries are unaffected.

This module measures the factor directly from the data, with no PSI4 run:
for pairs of nearby frames i, j

    E_j − E_i  ≈  −½ (F_i + F_j) · (R_j − R_i)

so a least-squares slope of ΔE against −F̄·ΔR is 1 for consistent data and
≈ 3.571 for data written with the old conversion.
"""

from __future__ import annotations

import numpy as np

ANGSTROM_TO_BOHR = 1.88972612456
LEGACY_FORCE_FACTOR = ANGSTROM_TO_BOHR ** 2   # ≈ 3.5711


def force_energy_slope(coords: np.ndarray,
                       energies: np.ndarray,
                       forces: np.ndarray,
                       max_pair_dist: float = 0.05,
                       min_pairs: int = 10) -> dict:
    """
    Slope of ΔE (Ha) against the trapezoidal work −½(F_i+F_j)·ΔR (Ha).

    Args:
        coords        : (n, N, 3) Å
        energies      : (n,) Ha
        forces        : (n, N, 3) as stored
        max_pair_dist : max Euclidean distance (Å, all 3N coordinates) for a pair
        min_pairs     : minimum usable pairs; fewer raises ValueError

    Returns dict with 'slope', 'intercept', 'r2', 'n_pairs'.
    """
    from scipy.spatial import cKDTree

    X = np.asarray(coords, float).reshape(len(coords), -1)
    E = np.asarray(energies, float)
    F = np.asarray(forces, float).reshape(len(forces), -1)
    has_f = np.abs(F).max(axis=1) > 0          # skip frames with missing forces

    tree = cKDTree(X)
    dist, idx = tree.query(X, k=2)
    work, dE = [], []
    for i in range(len(X)):
        j = int(idx[i, 1])
        if dist[i, 1] > max_pair_dist or not (has_f[i] and has_f[j]) or j < i:
            continue
        dx = X[j] - X[i]
        work.append(-0.5 * np.dot(F[i] + F[j], dx))
        dE.append(E[j] - E[i])
    work, dE = np.array(work), np.array(dE)
    if len(work) < min_pairs:
        raise ValueError(f"Only {len(work)} frame pairs within {max_pair_dist} Å; "
                         f"increase max_pair_dist")
    A = np.column_stack([work, np.ones_like(work)])
    (slope, intercept), *_ = np.linalg.lstsq(A, dE, rcond=None)
    pred = A @ np.array([slope, intercept])
    r2 = 1.0 - np.sum((dE - pred) ** 2) / np.sum((dE - dE.mean()) ** 2)
    return {'slope': float(slope), 'intercept': float(intercept),
            'r2': float(r2), 'n_pairs': int(len(work))}


def classify_slope(slope: float, tol: float = 0.15) -> str:
    """'ok' (≈1), 'legacy' (≈ANGSTROM_TO_BOHR²) or 'unknown'."""
    if abs(slope - 1.0) < tol:
        return 'ok'
    if abs(slope / LEGACY_FORCE_FACTOR - 1.0) < tol:
        return 'legacy'
    return 'unknown'
