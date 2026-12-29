"""CH2OO helpers for dynamics: internal coordinates from Cartesians (differentiable), an ASE Atoms builder, and the
restraints that make reduced-dimensional (planar, rigid-CH2O) models usable for test trajectories.

Atom order everywhere: C, O1 (central), O2 (terminal), H, H  (symbols "COOHH"), as in diabml.geometry.ch2oo_xyz.
"""
from __future__ import annotations

import numpy as np
import torch

from ..geometry import ch2oo_xyz, CH2OO_REF

CH2OO_SYMBOLS = 'COOHH'
C, O1, O2, H1, H2 = range(5)


def _dihedral(a, b, c, d):
    """Dihedral a-b-c-d in radians (torch, differentiable; atan2 form, smooth through 0 and 180 degrees)."""
    b0, b1, b2 = a - b, c - b, d - c
    n1, n2 = torch.linalg.cross(b0, b1), torch.linalg.cross(b1, b2)
    m1 = torch.linalg.cross(n1, b1 / torch.linalg.norm(b1))
    return torch.atan2(m1 @ n2, n1 @ n2)


def _angle(a, b, c):
    """Angle a-b-c in degrees (torch, differentiable)."""
    u, v = a - b, c - b
    cos = (u @ v) / (torch.linalg.norm(u) * torch.linalg.norm(v))
    return torch.rad2deg(torch.arccos(cos.clamp(-1 + 1e-12, 1 - 1e-12)))


_COORD = {
    'r_OO': lambda R: torch.linalg.norm(R[O2] - R[O1]),
    'a_COO': lambda R: _angle(R[C], R[O1], R[O2]),
    'r_CO': lambda R: torch.linalg.norm(R[O1] - R[C]),
    # symmetric CH2 coordinates (both H together, as diabml.dipole.ch2oo_positions builds them): the mean of the two
    # H-C-O1 angles (CH2 scissor; H-C-H = 360 - 2 a_HCO in the plane) and of the two C-H bonds
    'a_HCO': lambda R: 0.5 * (_angle(R[H1], R[C], R[O1]) + _angle(R[H2], R[C], R[O1])),
    'r_CH': lambda R: 0.5 * (torch.linalg.norm(R[H1] - R[C]) + torch.linalg.norm(R[H2] - R[C])),
}


def ch2oo_coordinates(names):
    """coord_fn for CoordinateSurface: R (5, 3) -> tensor of the named internal coordinates, in that order."""
    unknown = [n for n in names if n not in _COORD]
    if unknown:
        raise ValueError(f'no Cartesian map for {unknown}; available: {sorted(_COORD)}')
    return lambda R: torch.stack([_COORD[n](R) for n in names])


def ch2oo_atoms(**geometry):
    """ase.Atoms for planar CH2OO; keyword arguments as diabml.geometry.ch2oo_xyz (r_oo, a_coo, r_co, r_ch, a_hco)."""
    from ase import Atoms
    xyz = ch2oo_xyz(**{k: v for k, v in geometry.items() if k in CH2OO_REF})
    return Atoms(CH2OO_SYMBOLS, positions=np.array([x for _, x in xyz]))


def reduced_restraints(surface, positions, free=('r_OO', 'a_COO', 'r_CO'), k_bond=30.0, k_angle=4.0, k_dihedral=1.0,
                       damp_dihedral=False, twist_k=None, wag_k=None):
    """Wrap a reduced CH2OO surface with stiff harmonic restraints on everything the model does not describe.
    With a_HCO (or r_CH) among the model's coordinates the symmetric CH2 motion is free and only the difference
    between the two angles (bonds) is restrained.

    Restrained around their values in `positions` (Angstrom): both C-H bonds, both H-C-O1 angles and the two
    H-C-O1-O2 dihedrals (a planar CH2O frame holding O2 in its plane); also the C-O1 bond and the C-O1-O2 angle
    unless listed in `free`. Force constants: eV/Angstrom^2 for bonds, eV/rad^2 for angles, eV for dihedrals
    (k (1 - cos(phi - phi0))). The defaults give C-H stretch and bend frequencies of a real CH2O frame order of
    magnitude, so use a time step of 0.25 fs or less. The restraint energy is added to every state equally (a
    multiple of the identity in the matrix), so eigenvectors and couplings are untouched and energy is conserved.

    damp_dihedral: multiply each dihedral term by sin^2(C-O1-O2) / sin^2 of its reference value. The H-C-O1-O2
    dihedral is undefined when C-O1-O2 is linear; the plain term then gives forces ~ 1/sin(C-O1-O2) and flips by up
    to 2k (seen in photodissociation trajectories). The damped term is smooth there and equals the plain one (value,
    gradient and Hessian) at the reference geometry. Off by default so that existing runs reproduce.

    twist_k, wag_k (eV/rad^2): set the out-of-plane curvatures of the CH2 group separately, instead of one k_dihedral
    for each H-C-O1-O2 dihedral. With D1, D2 the two dihedrals' displacements from planar, the twist moves both the
    same way (D1 = D2 = t: CH2 rotating about the C-O bond) and the wag opposite ways (D1 = -D2 = w: the two H atoms
    leaving the plane on opposite sides). The terms
        a (1 - cos D1) + a (1 - cos D2) + b (1 - cos(D1 - D2)),   a = twist_k / 2,   b = (wag_k - twist_k) / 4
    give curvature twist_k along t and wag_k along w, and stay periodic and smooth at any geometry. The default
    restraint is twist_k = wag_k = 2 k_dihedral. twist_k = 0 makes the CH2 rotation about C-O free (only the wag
    is held). Damped by sin^2(C-O1-O2) like the dihedral terms when damp_dihedral is set. Either one alone takes
    the other's default value.
    Why restraints and not ase.constraints.FixInternals: with velocity Verlet the latter does not conserve energy
    for these coordinates (hundreds of meV in tests), which would hide real problems of the surface."""
    if 'r_OO' not in free:
        raise ValueError('r_OO must stay free')
    R0 = torch.as_tensor(np.asarray(positions, float))
    # a symmetric CH2 coordinate the model describes (r_CH, a_HCO) frees the symmetric combination only: the
    # antisymmetric one (the two bonds or angles differing; CH2 rock, antisymmetric C-H stretch) stays restrained
    bonds = ([] if 'r_CH' in free else [(C, H1), (C, H2)]) + ([] if 'r_CO' in free else [(C, O1)])
    angles = ([] if 'a_HCO' in free else [(H1, C, O1), (H2, C, O1)]) + ([] if 'a_COO' in free else [(C, O1, O2)])
    dihedrals = [(H1, C, O1, O2), (H2, C, O1, O2)]
    terms = ([('bond', b, float(torch.linalg.norm(R0[b[0]] - R0[b[1]])), k_bond) for b in bonds] +
             [('angle', a, float(torch.deg2rad(_angle(*(R0[i] for i in a)))), k_angle) for a in angles] +
             [('dihedral_damped' if damp_dihedral else 'dihedral', d,
               ((float(_dihedral(*(R0[i] for i in d))),
                 float(torch.sin(torch.deg2rad(_angle(*(R0[i] for i in d[1:])))) ** 2))
                if damp_dihedral else float(_dihedral(*(R0[i] for i in d)))), k_dihedral) for d in dihedrals])
    if twist_k is not None or wag_k is not None:
        kt = 2.0 * k_dihedral if twist_k is None else float(twist_k)
        kw = 2.0 * k_dihedral if wag_k is None else float(wag_k)
        dih = [t for t in terms if t[0].startswith('dihedral')]
        terms = [t for t in terms if not t[0].startswith('dihedral')]
        terms += [(kind, idx, x0, 0.5 * kt) for kind, idx, x0, _ in dih]
        if abs(kw - kt) > 0:
            (k1, i1, x1, _), (_, i2, x2, _) = dih
            p1, p2 = (x1[0], x2[0]) if k1 == 'dihedral_damped' else (x1, x2)
            s2 = x1[1] if k1 == 'dihedral_damped' else None
            terms.append(('dihedral_pair', (i1, i2), (p1 - p2, s2), 0.25 * (kw - kt)))
    if 'r_CH' in free:
        terms.append(('bond_diff', ((C, H1), (C, H2)), float(torch.linalg.norm(R0[H1] - R0[C]) -
                                                             torch.linalg.norm(R0[H2] - R0[C])), k_bond))
    if 'a_HCO' in free:
        terms.append(('angle_diff', ((H1, C, O1), (H2, C, O1)),
                      float(torch.deg2rad(_angle(R0[H1], R0[C], R0[O1]) - _angle(R0[H2], R0[C], R0[O1]))), k_angle))
    return RestrainedSurface(surface, terms)


class RestrainedSurface:
    """A surface plus restraint energy U(R) added to every state: matrix(R) + U(R) * identity."""

    def __init__(self, surface, terms):
        self.surface, self.terms = surface, terms
        self.n_states = surface.n_states
        self.n_atoms = getattr(surface, 'n_atoms', None)

    @property
    def is_ensemble(self):
        return getattr(self.surface, 'is_ensemble', False)

    def member_surfaces(self):
        return [RestrainedSurface(s, self.terms) for s in self.surface.member_surfaces()]

    def restraint_energy(self, R):
        U = torch.zeros((), dtype=R.dtype)
        for kind, idx, x0, k in self.terms:
            if kind == 'bond':
                U = U + 0.5 * k * (torch.linalg.norm(R[idx[0]] - R[idx[1]]) - x0) ** 2
            elif kind == 'angle':
                U = U + 0.5 * k * (torch.deg2rad(_angle(*(R[i] for i in idx))) - x0) ** 2
            elif kind == 'bond_diff':
                (a, b), (c, d) = idx
                U = U + 0.5 * k * (torch.linalg.norm(R[a] - R[b]) - torch.linalg.norm(R[c] - R[d]) - x0) ** 2
            elif kind == 'angle_diff':
                a, b = idx
                U = U + 0.5 * k * (torch.deg2rad(_angle(*(R[i] for i in a)) - _angle(*(R[i] for i in b))) - x0) ** 2
            elif kind == 'dihedral_damped':
                s2 = torch.sin(torch.deg2rad(_angle(*(R[i] for i in idx[1:])))) ** 2
                U = U + k * s2 / x0[1] * (1 - torch.cos(_dihedral(*(R[i] for i in idx)) - x0[0]))
            elif kind == 'dihedral_pair':
                d1, d2 = idx
                f = 1.0 if x0[1] is None else torch.sin(torch.deg2rad(_angle(*(R[i] for i in d1[1:])))) ** 2 / x0[1]
                U = U + k * f * (1 - torch.cos(_dihedral(*(R[i] for i in d1)) - _dihedral(*(R[i] for i in d2)) - x0[0]))
            else:
                U = U + k * (1 - torch.cos(_dihedral(*(R[i] for i in idx)) - x0))
        return U

    def matrix(self, R):
        M = self.surface.matrix(R)
        return M + self.restraint_energy(R) * torch.eye(M.shape[0], dtype=M.dtype)
