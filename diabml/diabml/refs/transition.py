"""Transition dipole moments between SA-CASSCF states (PySCF), for UV absorption intensities.

For two CASSCF states |k> and |l> built on the same orbitals, the one-particle transition density in the AO basis is

    D^kl = C_act  gamma^kl  C_act^T,     gamma^kl_pq = <k| a+_p a_q |l>   (spin-summed, active orbitals only)

(core orbitals are doubly occupied in both states and cancel for k != l), and the electronic transition dipole is

    mu_kl = - sum_ij D^kl_ij <i| r |j>                 (atomic units, e * bohr)

For k = l the same formula with the full state density (core included) plus the nuclear term gives the unrelaxed
permanent dipole of state k, which is also returned; it is origin independent for a neutral molecule.

Signs. The overall sign of every CI vector is arbitrary, so mu_kl is defined only up to the product of the signs of
states k and l. Nothing here fixes the signs: downstream fits (diabml.tdm) use losses that do not depend on them.
|mu_kl|, mu_kl . mu_kl' products of the same pair, and the permanent dipoles are sign-free.

Frame. PySCF keeps the input frame, so for CH2OO from diabml.geometry.ch2oo_xyz the moments are in the molecular
frame of the reduced models (O1 at the origin, C on -x, O2 in the xy plane with y > 0). For a planar Cs molecule and
A' states the transition moments lie in the plane (z = 0 to numerical noise).

Ordering. Roots are returned in ascending SA-CASSCF energy, the order the reference data keep per SA-CASSCF root.

    from diabml.refs.transition import transition_dipoles
    out = transition_dipoles(ch2oo_xyz(), {'basis': 'cc-pvdz', 'ncas': 6, 'nelecas': 8, 'nroots': 4,
                                           'symmetry': 'Cs', 'wfnsym': "A'"})
    out['tdm_au']      # (n, n, 3): off-diagonal = transition moments, diagonal = permanent dipoles
"""
from __future__ import annotations

import numpy as np

DEBYE = 2.541746          # Debye per atomic unit of dipole


def _spec_dict(spec):
    """Accept a CASSpec or the plain dict stored in RefSet.meta['spec']."""
    if isinstance(spec, dict):
        return spec
    return {k: getattr(spec, k) for k in ('basis', 'ncas', 'nelecas', 'nroots', 'symmetry', 'wfnsym', 'spin_ss',
                                          'max_cycle')}


def sa_casscf(atoms, spec, guess=None, conv_tol=1e-10):
    """One field-free SA-CASSCF in the input frame. guess = (mo_coeff, mol) of a nearby geometry, projected onto
    this one. Returns (mol, mc)."""
    from pyscf import gto, mcscf, scf
    s = _spec_dict(spec)
    mol = gto.M(atom=[(a, tuple(x)) for a, x in atoms], basis=s['basis'], symmetry=s.get('symmetry') or False,
                verbose=0, unit='Angstrom')
    mf = scf.RHF(mol).run()
    n = int(s['nroots'])
    mc = mcscf.CASSCF(mf, int(s['ncas']), int(s['nelecas'])).state_average_([1.0 / n] * n)
    if s.get('wfnsym'):
        mc.fcisolver.wfnsym = s['wfnsym']
    mc.fix_spin_(ss=float(s.get('spin_ss', 0.0)))
    mc.max_cycle_macro = int(s.get('max_cycle', 100))
    mc.conv_tol = conv_tol
    mo = mcscf.project_init_guess(mc, guess[0], guess[1]) if guess is not None else None
    mc.kernel(mo)
    return mol, mc


def tdm_from_mc(mol, mc):
    """(e_states, tdm) from a converged (SA-)CASSCF object: energies in hartree (ascending) and the (n, n, 3)
    matrix of transition (off-diagonal) and unrelaxed permanent (diagonal) dipoles in atomic units."""
    from pyscf.fci import direct_spin1
    ncore, ncas, nelecas = mc.ncore, mc.ncas, mc.nelecas
    C = mc.mo_coeff
    Cc, Ca = C[:, :ncore], C[:, ncore:ncore + ncas]
    with mol.with_common_orig((0.0, 0.0, 0.0)):
        r = mol.intor('int1e_r')                                     # (3, nao, nao)
    ci = mc.ci if isinstance(mc.ci, (list, tuple)) else [mc.ci]
    e = np.atleast_1d(np.asarray(getattr(mc, 'e_states', mc.e_tot), float))
    order = np.argsort(e, kind='stable')
    ci = [np.asarray(ci[i]) for i in order]
    e = e[order]
    n = len(ci)
    nuc = mol.atom_charges() @ mol.atom_coords()                     # sum Z R  (bohr)
    dm_core = 2.0 * Cc @ Cc.T
    T = np.zeros((n, n, 3))
    for k in range(n):
        for l in range(k, n):
            g = direct_spin1.trans_rdm1(ci[k], ci[l], ncas, nelecas)   # <k|a+_p a_q|l>, spin-summed
            d = Ca @ g @ Ca.T
            if k == l:
                d = d + dm_core
            mu = -np.einsum('xij,ji->x', r, d)
            if k == l:
                mu = mu + nuc
            T[k, l] = T[l, k] = mu
    return e, T


def transition_dipoles(atoms, spec, guess=None):
    """SA-CASSCF at one geometry and the transition / permanent dipoles of its roots.

    atoms: [(symbol, xyz in Angstrom)]; spec: a CASSpec or the reference data's spec dict (basis, ncas, nelecas,
    nroots, symmetry, wfnsym, spin_ss). Returns a dict:
      e_cas      (n,) SA-CASSCF energies, hartree, ascending
      tdm_au     (n, n, 3) dipole matrix in atomic units (e * bohr), input frame
      osc        (n,) oscillator strengths from the lowest root, f_0k = 2/3 dE |mu_0k|^2 (a.u.; f_00 = 0)
      min_gap    smallest gap between neighbouring roots (hartree): near-degenerate roots mix freely, and their
                 individual transition moments are not meaningful (only sums over the pair are)
      converged  SA-CASSCF converged
      mo, mol    orbitals (to start a neighbouring geometry from)"""
    mol, mc = sa_casscf(atoms, spec, guess)
    e, T = tdm_from_mc(mol, mc)
    dE = e - e[0]
    osc = 2.0 / 3.0 * dE * np.sum(T[0] ** 2, axis=1)
    osc[0] = 0.0
    return {'e_cas': e, 'tdm_au': T, 'osc': osc, 'min_gap': float(np.min(np.diff(e))) if len(e) > 1 else np.inf,
            'converged': bool(mc.converged), 'mo': mc.mo_coeff, 'mol': mol}
