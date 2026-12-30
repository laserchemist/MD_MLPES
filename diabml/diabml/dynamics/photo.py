"""Photoabsorption and photodissociation of CH2OO on a learned diabatic matrix: nuclear-ensemble UV spectrum and
fewest-switches surface hopping (FSSH) from the bright state.

Code family: Lys (UV band and surface hopping); see docs/code_names.md.

    from diabml.dynamics.photo import PhotoSurface, wigner_ensemble, ensemble_spectrum, run_fssh

    ps = PhotoSurface(member_model, names, fixed)          # one matrix (an ensemble member), restrained planar CH2OO
    x0 = ps.minimize()                                     # S0 minimum (Cartesian, Angstrom)
    ens = wigner_ensemble(ps, x0, n=2000, rng=rng)         # positions (n, 5, 3) A, velocities (n, 5, 3) A/fs
    E, U, X = ps.batch(ens['positions'])                   # adiabatic energies (eV), eigenvectors, model coordinates
    E_grid, sigma = ensemble_spectrum(dE, f, ...)          # cross section (cm^2) on an energy grid (eV)
    out = run_fssh(ps, R0, V0, state=1, ...)                # one trajectory

Nuclear-ensemble spectrum (Crespo-Otero and Barbatti, Theor. Chem. Acc. 131, 1237 (2012)):

    sigma(E) = (pi e^2 hbar / (2 m_e c eps0)) (1/N) sum_i sum_k f_0k(R_i) g(E - dE_0k(R_i); delta)

with f_0k = (2/3) dE_0k |mu_0k|^2 (atomic units) and g a normalised Gaussian of standard deviation delta (eV). The
prefactor is 1.0975e-16 cm^2 eV: the integral of sigma over E (eV) is 1.0975e-16 cm^2 times the oscillator strength.
The geometries R_i sample the harmonic ground-state Wigner distribution of S0 (all normal modes in v = 0):
position and momentum of mode j are independent Gaussians with <Q_j^2> = hbar / (2 omega_j), <P_j^2> = hbar omega_j / 2
(mass-weighted). The band width then comes from the zero-point spread along the coordinates the gap depends on
(the reflection principle); the vibronic structure of the red tail is not reproduced (it needs a wavepacket).

FSSH (Tully, J. Chem. Phys. 93, 1061 (1990)) with
  - electronic amplitudes propagated by local diabatization (Granucci, Persico and Toniolo, J. Chem. Phys. 114,
    10608 (2001)): over a step the learned matrix Omega(R) is the diabatic Hamiltonian, so
        c(t + dt) = V(t + dt)^T exp(-i Omega_mid dt / hbar) V(t) c(t)          (V: eigenvectors, columns ascending)
    which stays exact through narrow avoided crossings where derivative couplings are spiky. The hopping probability
    k -> l is the flux from k into l over the step (GPT 2001, eq. 19);
  - velocity rescaling along the derivative coupling d_kl = v_k^T (dOmega/dR) v_l / (E_l - E_k) on a hop, and
    frustrated hops keep the velocity (no reversal by default);
  - energy-based decoherence (Granucci and Persico, J. Chem. Phys. 126, 134114 (2007)): every inactive amplitude
    decays with tau_kj = hbar / |E_j - E_k| (1 + C / E_kin), C = 0.1 hartree.
Nuclei: velocity Verlet on the active state, the restrained planar surface of diabml.dynamics.reduced_restraints
(the C-H frame is held by stiff restraints that are the same for every state, so they do not affect gaps,
couplings or eigenvectors).

Products. A trajectory dissociates when r(O-O) passes r_diss. Its active state then names the channel (states that
correlate with CH2O + O(1D) give O(1D)); the relative translational energy of O and the CH2O centre of mass is the
TKER, and the angle chi between the transition moment at t = 0 and the recoil velocity gives the anisotropy
beta = 2 <P2(cos chi)> for prompt, axial recoil (Vansco et al. 2017: beta = 0.93, chi = 37 deg).

Units: Angstrom, fs, eV, amu; velocities in Angstrom/fs.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from ..geometry import ch2oo_xyz
from .ch2oo import ch2oo_atoms, ch2oo_coordinates, reduced_restraints
from .surfaces import CoordinateSurface

HBAR_EV_FS = 0.6582119569                   # hbar in eV fs
AMU_A2_FS2_EV = 103.6427                    # 1 amu A^2 / fs^2 = 103.6427 eV
HARTREE_EV = 27.211386245988
EV_CM = 8065.543937
SIGMA_PREFACTOR_CM2_EV = 1.0975e-16         # pi e^2 hbar / (2 m_e c eps0) in cm^2 eV
DEBYE = 2.541746                            # Debye per e bohr
MASS = {'C': 12.000, 'O': 15.9949146, 'H': 1.00782503}
SYMBOLS = 'COOHH'
C_, O1_, O2_ = 0, 1, 2


def masses():
    return np.array([MASS[s] for s in SYMBOLS])


# ------------------------------------------------------------------------------------------------ batched geometry
def _ang_b(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (torch.linalg.norm(u, dim=-1) * torch.linalg.norm(v, dim=-1))
    return torch.arccos(cos.clamp(-1 + 1e-12, 1 - 1e-12))                       # radians


def _dih_b(a, b, c, d):
    b0, b1, b2 = a - b, c - b, d - c
    n1, n2 = torch.linalg.cross(b0, b1, dim=-1), torch.linalg.cross(b1, b2, dim=-1)
    m1 = torch.linalg.cross(n1, b1 / torch.linalg.norm(b1, dim=-1, keepdim=True), dim=-1)
    return torch.atan2((m1 * n2).sum(-1), (n1 * n2).sum(-1))


_COORD_B = {
    'r_OO': lambda R: torch.linalg.norm(R[:, 2] - R[:, 1], dim=-1),
    'a_COO': lambda R: torch.rad2deg(_ang_b(R[:, 0], R[:, 1], R[:, 2])),
    'r_CO': lambda R: torch.linalg.norm(R[:, 1] - R[:, 0], dim=-1),
    'a_HCO': lambda R: torch.rad2deg(0.5 * (_ang_b(R[:, 3], R[:, 0], R[:, 1]) + _ang_b(R[:, 4], R[:, 0], R[:, 1]))),
    'r_CH': lambda R: 0.5 * (torch.linalg.norm(R[:, 3] - R[:, 0], dim=-1) + torch.linalg.norm(R[:, 4] - R[:, 0], dim=-1)),
}


def _restraint_batch(R, terms):
    """diabml.dynamics.ch2oo.RestrainedSurface.restraint_energy for a batch R (M, 5, 3)."""
    U = torch.zeros(R.shape[0], dtype=R.dtype)
    for kind, idx, x0, k in terms:
        if kind == 'bond':
            U = U + 0.5 * k * (torch.linalg.norm(R[:, idx[0]] - R[:, idx[1]], dim=-1) - x0) ** 2
        elif kind == 'angle':
            U = U + 0.5 * k * (_ang_b(*(R[:, i] for i in idx)) - x0) ** 2
        elif kind == 'bond_diff':
            (a, b), (c, d) = idx
            U = U + 0.5 * k * (torch.linalg.norm(R[:, a] - R[:, b], dim=-1)
                               - torch.linalg.norm(R[:, c] - R[:, d], dim=-1) - x0) ** 2
        elif kind == 'angle_diff':
            a, b = idx
            U = U + 0.5 * k * (_ang_b(*(R[:, i] for i in a)) - _ang_b(*(R[:, i] for i in b)) - x0) ** 2
        elif kind == 'dihedral_damped':
            s2 = torch.sin(_ang_b(*(R[:, i] for i in idx[1:]))) ** 2
            U = U + k * s2 / x0[1] * (1 - torch.cos(_dih_b(*(R[:, i] for i in idx)) - x0[0]))
        elif kind == 'dihedral_pair':
            d1, d2 = idx
            f = 1.0 if x0[1] is None else torch.sin(_ang_b(*(R[:, i] for i in d1[1:]))) ** 2 / x0[1]
            U = U + k * f * (1 - torch.cos(_dih_b(*(R[:, i] for i in d1)) - _dih_b(*(R[:, i] for i in d2)) - x0[0]))
        else:
            U = U + k * (1 - torch.cos(_dih_b(*(R[:, i] for i in idx)) - x0))
    return U


# ------------------------------------------------------------------------------------------------ the surface
class PhotoSurface:
    """One learned matrix (not an ensemble average: eigenvectors must come from a single matrix) on planar CH2OO,
    with the C-H frame restrained as in diabml.dynamics.monitor. n_states: the adiabatic states to hop among."""

    def __init__(self, model, names, fixed=None, n_states=None, ref_geometry=None, damp_dihedral=False,
                 twist_k=None, wag_k=None, state_twist=None):
        self.model, self.names = model, list(names)
        self.fixed = {k.lower(): float(v) for k, v in (fixed or {}).items()}
        geo = dict(self.fixed, **{k.lower(): v for k, v in (ref_geometry or {}).items()})
        self.atoms0 = ch2oo_atoms(**geo)
        self.coord_fn = ch2oo_coordinates(self.names)
        self.surface = reduced_restraints(CoordinateSurface(model, self.coord_fn), self.atoms0.positions,
                                          free=self.names, damp_dihedral=damp_dihedral, twist_k=twist_k,
                                          wag_k=wag_k)
        self.n_states = int(n_states or model.n_states)
        self.m = self.atoms0.get_masses()
        self.state_twist = None
        if state_twist:
            self.state_twist = _StateTwist(self.atoms0.positions, self.surface.terms, state_twist,
                                           2.0 if twist_k is None else float(twist_k))

    # one geometry, everything dynamics needs
    def solve(self, R, couplings=True):
        """R (5, 3) A -> dict: M (n, n) matrix, E (n,) all eigenvalues, V (n, n) eigenvectors, F (ns, 5, 3) forces,
        G (ns, ns, 5, 3) = v_k^T dOmega/dR v_l (couplings d_kl = G_kl / (E_l - E_k))."""
        Rt = torch.tensor(np.asarray(R, float), dtype=torch.float64)
        f = self.surface.matrix
        with torch.no_grad():
            M = f(Rt)
        try:
            J = torch.autograd.functional.jacobian(f, Rt, vectorize=True)
        except Exception:
            J = torch.autograd.functional.jacobian(f, Rt)
        E, V = torch.linalg.eigh(M)
        ns = min(self.n_states, len(E))
        Vs = V[:, :ns]
        G = torch.einsum('ik,ijab,jl->klab', Vs, J, Vs).numpy()
        out = {'M': M.numpy(), 'E': E.numpy(), 'V': V.numpy(), 'G': G,
               'F': -np.stack([G[k, k] for k in range(ns)])}
        if self.state_twist is not None:
            dE, dF = self.state_twist(Rt, ns)
            out['E'] = out['E'].copy()
            out['E'][:ns] += dE
            out['F'] = out['F'] + dF
        return out

    def coords(self, R):
        with torch.no_grad():
            return self.coord_fn(torch.tensor(np.asarray(R, float))).numpy()

    def batch(self, P):
        """Model coordinates X (N, d), energies E (N, n) and eigenvectors U (N, n, n) for positions P (N, 5, 3).
        The restraints shift every state equally, so the gaps and eigenvectors are those of the model."""
        X = np.array([self.coords(R) for R in P])
        with torch.no_grad():
            M = self.model.matrix(X)
            M = M.detach().numpy() if isinstance(M, torch.Tensor) else np.asarray(M)
        E, U = np.linalg.eigh(M)
        return X, E, U

    def minimize(self, fmax=1e-3, steps=2000):
        """S0 minimum of the restrained surface, starting from the reference geometry (positions (5, 3))."""
        from ase.optimize import BFGS
        from .ase_calc import DiabmlCalculator
        atoms = self.atoms0.copy()
        atoms.calc = DiabmlCalculator(self.surface, state=0, couplings=False)
        BFGS(atoms, logfile=None).run(fmax=fmax, steps=steps)
        return atoms.positions.copy()

    def normal_modes(self, R, delta=0.005):
        """(frequencies cm-1, mass-weighted eigenvectors (15, 15)) of S0 at R (a minimum)."""
        from .ase_calc import DiabmlCalculator
        from .ir import _normal_modes
        atoms = self.atoms0.copy()
        atoms.positions = np.asarray(R, float)
        atoms.calc = DiabmlCalculator(self.surface, state=0, couplings=False)
        lam, V = _normal_modes(atoms, delta)
        return 521.47 * np.sign(lam) * np.sqrt(np.abs(lam)), V

    def model_s0(self, Rt):
        """Lowest eigenvalue of the model's matrix alone (no restraints) at one geometry (torch, differentiable)."""
        return torch.linalg.eigvalsh(self.surface.surface.matrix(Rt))[0]

    def mode_fractions(self, R, V, lam):
        """For each mass-weighted normal mode j (columns of V, eigenvalues lam in eV/(amu A^2)): the fraction of its
        curvature that comes from the learned surface rather than from the C-H frame restraints,
        v_j^T H_model v_j / lam_j. Modes near 1 are the molecule's (r_OO, a_COO, r_CO, ...); near 0, spectators."""
        Rt = torch.tensor(np.asarray(R, float), dtype=torch.float64)
        H = torch.autograd.functional.hessian(lambda x: self.model_s0(x.reshape(5, 3)), Rt.reshape(-1)).numpy()
        m = np.repeat(self.m, 3)
        Hm = H / np.sqrt(np.outer(m, m))
        num = np.einsum('ij,ik,kj->j', V, Hm, V)
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(np.abs(lam) > 1e-10, num / lam, 0.0)

    def energies_forces_batch(self, P, state=0):
        """Restrained energies (eV) and forces (eV/A) of one adiabatic state for positions P (M, 5, 3), in one
        batched evaluation (for path-integral sampling)."""
        Rt = torch.tensor(np.asarray(P, float), dtype=torch.float64, requires_grad=True)
        X = torch.stack([_COORD_B[n](Rt) for n in self.names], 1)
        E = torch.linalg.eigvalsh(self.model.matrix_t(X))[:, state] + _restraint_batch(Rt, self.surface.terms)
        F, = torch.autograd.grad(E.sum(), Rt)
        return E.detach().numpy(), -F.numpy()

    def asymptote_positions(self, R, r_oo=8.0):
        """R with the terminal O moved along the O-O bond to r_oo (the CH2O fragment unchanged)."""
        R = np.array(R, float)
        b = R[O2_] - R[O1_]
        R[O2_] = R[O1_] + b / np.linalg.norm(b) * r_oo
        return R

    def lab_frame(self, X, R):
        """3x3 rotation taking the model's molecular frame (diabml.geometry.ch2oo_xyz: O1 at the origin, C on -x,
        molecule in xy) onto the Cartesian geometry R (Kabsch); transition moments rotate with it."""
        kw = dict(self.fixed)
        kw.update({n.lower(): float(v) for n, v in zip(self.names, X)})
        P = np.array([p for _, p in ch2oo_xyz(**{k: v for k, v in kw.items()
                                                 if k in ('r_oo', 'a_coo', 'r_co', 'r_ch', 'a_hco')})])
        A, B = P - P.mean(0), np.asarray(R, float) - np.asarray(R, float).mean(0)
        u, _, vt = np.linalg.svd(A.T @ B)
        d = np.sign(np.linalg.det(vt.T @ u.T))
        return vt.T @ np.diag([1.0, 1.0, d]) @ u.T


class _StateTwist:
    """State-specific CH2 twist curvature added to the adiabatic energies (a test of what a twist that differs
    between states does; the planar matrix, its eigenvectors and couplings are unchanged).

    spec: {'near': [k_0, k_1, ...], 'far': [...], 'switch_A': r_s, 'width_A': w} (eV/rad^2 per adiabatic state).
    State k's twist curvature is k_far + (k_near - k_far) / (1 + exp((r_OO - r_s) / w)); the term added to E_k is
    the difference dk from the restraint's twist curvature k_r (already in every state), as dk (1 - cos 2t) / 4
    with t the twist (the mean of the two H-C-O-O dihedral displacements): curvature dk at planar, period pi (the
    CH2 rotated by 180 deg is the same molecule), extreme dk / 2 at 90 deg; damped by sin^2(C-O-O) like the
    restraints when they are. The ab initio curvatures (uv_twist) are harmonic to 10 deg; the shape beyond is an
    assumption."""

    def __init__(self, positions, terms, spec, k_restraint):
        dih = [t for t in terms if t[0].startswith('dihedral') and t[0] != 'dihedral_pair']
        if len(dih) != 2:
            raise ValueError('state_twist needs the two H-C-O-O dihedral terms of reduced_restraints')
        self.dih = dih
        self.near = np.asarray(spec['near'], float)
        self.far = np.asarray(spec.get('far') or np.zeros_like(self.near), float)
        self.rs, self.w = float(spec.get('switch_A', 2.0)), float(spec.get('width_A', 0.15))
        self.kr = float(k_restraint)

    def __call__(self, Rt, ns):
        from .ch2oo import _angle, _dihedral
        R = Rt.detach().clone().requires_grad_(True)
        (k1, i1, x1, _), (_, i2, x2, _) = self.dih
        damped = k1 == 'dihedral_damped'
        p1, p2 = (x1[0], x2[0]) if damped else (x1, x2)
        f = torch.sin(torch.deg2rad(_angle(*(R[i] for i in i1[1:])))) ** 2 / x1[1] if damped else 1.0
        d1, d2 = _dihedral(*(R[i] for i in i1)) - p1, _dihedral(*(R[i] for i in i2)) - p2
        # twist t = (d1 + d2) / 2; (1 - cos 2t) / 4 has curvature 1 at t = 0, nothing along the wag (d1 = -d2) and
        # the period pi of the CH2 rotation (t = pi swaps the two H atoms: the same planar molecule)
        shape = f * 0.25 * (1 - torch.cos(d1 + d2))
        r = torch.linalg.norm(R[2] - R[1])
        sw = 1.0 / (1.0 + torch.exp((r - self.rs) / self.w))
        dE, dF = np.zeros(ns), np.zeros((ns, 5, 3))
        n = min(ns, len(self.near))
        for k in range(n):
            kk = float(self.far[k]) + (float(self.near[k]) - float(self.far[k])) * sw
            u = (kk - self.kr) * shape
            g, = torch.autograd.grad(u, R, retain_graph=True)
            dE[k], dF[k] = float(u.detach()), -g.numpy()
        return dE, dF


# ------------------------------------------------------------------------------------------------ Wigner sampling
def wigner_ensemble(ps, R0, n, rng, min_cm=100.0, delta=0.005, temperature=0.0, modes='model', frac_min=0.05,
                    zpe_scale=1.0, max_cm=None, out_of_plane=False):
    """n geometries and velocities from the harmonic Wigner distribution of S0 at its minimum R0.

    Each sampled mode j gets independent Gaussian Q_j, P_j (mass-weighted) with
        <Q_j^2> = hbar / (2 omega_j) coth(hbar omega_j / 2 k T),   <P_j^2> = hbar omega_j / 2 coth(...)
    (v = 0 at T = 0). modes = 'model': only the modes whose curvature comes mostly (above frac_min) from the learned
    surface; the C-H frame modes, which only the restraints hold, start at rest (their zero-point energy would be
    fictitious and could leak into the reaction). modes = 'all': every mode above min_cm.
    max_cm: modes above this frequency start at rest too (e.g. the C-H stretches of a model that describes
    them, so that runs with and without the CH2 coordinates sample the same skeletal zero-point motion).
    out_of_plane: also sample the two out-of-plane (a'') modes, CH2 twist and wag, above min_cm. Their curvature
    comes from the restraints only (twist_k, wag_k of PhotoSurface), so they are left at rest by 'model'; with this
    flag the trajectories start non-planar, as the real zero-point motion has it.
    zpe_scale < 1 scales the energy in every sampled mode (both widths by sqrt(zpe_scale)): a reduced-zero-point
    start, the usual test for zero-point leakage in classical trajectories.
    Returns positions (n, 5, 3), velocities (n, 5, 3) A/fs, all frequencies (cm-1), the model fraction of each
    mode, the sampled frequencies and their harmonic zero-point energy (eV)."""
    nu, V = ps.normal_modes(R0, delta)
    lam = np.sign(nu) * (nu / 521.47) ** 2
    frac = ps.mode_fractions(R0, V, lam)
    m = np.repeat(ps.m, 3)
    keep = nu > min_cm
    oop = np.array([np.sum(V[2::3, j] ** 2) for j in range(V.shape[1])])   # share of z (out-of-plane) motion
    if modes == 'model':
        keep &= (frac > frac_min) | ((oop > 0.5) if out_of_plane else False)
    if max_cm:
        keep &= nu < float(max_cm)
    vib = np.where(keep)[0]
    w = nu[vib] / EV_CM / HBAR_EV_FS                           # angular frequency, 1/fs
    if temperature and temperature > 0:
        x = nu[vib] / EV_CM / (8.617333262e-5 * float(temperature))
        cth = 1.0 / np.tanh(0.5 * x)
    else:
        cth = np.ones(len(vib))
    cth = cth * float(zpe_scale)
    sq = np.sqrt(HBAR_EV_FS / (2 * w) * cth / AMU_A2_FS2_EV)   # sd of Q (amu^1/2 A)
    sp = np.sqrt(HBAR_EV_FS * w / 2 * cth / AMU_A2_FS2_EV)     # sd of P (amu^1/2 A / fs)
    Q = rng.standard_normal((n, len(vib))) * sq
    Pm = rng.standard_normal((n, len(vib))) * sp
    L = V[:, vib] / np.sqrt(m)[:, None]                        # mass-weighted -> Cartesian
    pos = np.asarray(R0, float)[None] + (Q @ L.T).reshape(n, 5, 3)
    vel = (Pm @ L.T).reshape(n, 5, 3)
    return {'positions': pos, 'velocities': vel, 'freq_cm': nu, 'model_fraction': frac, 'sampled_cm': nu[vib],
            'zpe_eV': float(0.5 * np.sum(nu[vib]) / EV_CM * float(zpe_scale)), 'zpe_scale': float(zpe_scale),
            'temperature_K': float(temperature or 0.0), 'out_of_plane_fraction': oop,
            'modes': modes}


def product_zpe(ps, R0, state=0, min_cm=100.0, frac_min=0.05, delta=0.005):
    """Harmonic zero-point energy (eV) of the CH2O product's modes that the learned surface describes, with the
    O atom at 8 A; and those frequencies (cm-1). The classical available energy of a trajectory includes it,
    but quantum mechanically it stays in the product: subtract it to compare with E_avl = h nu - D0."""
    from .ase_calc import DiabmlCalculator
    from .ir import _normal_modes
    Ra = ps.asymptote_positions(R0)
    atoms = ps.atoms0.copy()
    atoms.positions = Ra
    atoms.calc = DiabmlCalculator(ps.surface, state=state, couplings=False)
    lam, V = _normal_modes(atoms, delta)
    nu = 521.47 * np.sign(lam) * np.sqrt(np.abs(lam))
    frac = ps.mode_fractions(Ra, V, lam)
    sel = (nu > min_cm) & (frac > frac_min)
    return float(0.5 * nu[sel].sum() / EV_CM), nu[sel]


def co_stretch_action(ps, R, v, state, r_grid=None):
    """Vibrational action n of the product's C-O stretch at the end of a trajectory (positions R, velocities v A/fs,
    adiabatic state): E_CO = p^2 G / 2 + V(r_CO) - min V along r_CO (other coordinates as they are; Wilson G
    for the C-O bond), omega from the curvature at the minimum, n = E_CO / (hbar omega) - 1/2.
    Returns (n, E_CO eV, hbar omega eV), or None if r_CO is not a model coordinate."""
    if 'r_CO' not in ps.names:
        return None
    j = ps.names.index('r_CO')
    Rt = torch.tensor(np.asarray(R, float), dtype=torch.float64, requires_grad=True)
    r = torch.linalg.norm(Rt[O1_] - Rt[C_])
    g, = torch.autograd.grad(r, Rt)
    g = g.numpy()
    G = float(np.sum(g * g / ps.m[:, None]))                       # 1/amu
    rdot = float(np.sum(g * np.asarray(v, float)))                # A/fs
    kin = 0.5 * rdot ** 2 / G * AMU_A2_FS2_EV                      # eV
    x = ps.coords(R)
    rg = np.linspace(1.05, 1.55, 101) if r_grid is None else r_grid
    X = np.repeat(x[None], len(rg), 0)
    X[:, j] = rg
    with torch.no_grad():
        M = ps.model.matrix(X)
        M = M.detach().numpy() if isinstance(M, torch.Tensor) else np.asarray(M)
    Vr = np.linalg.eigvalsh(M)[:, state]
    i = int(np.argmin(Vr))
    i = min(max(i, 2), len(rg) - 3)
    c = np.polyfit(rg[i - 2:i + 3] - rg[i], Vr[i - 2:i + 3], 2)
    k = 2 * c[0]                                                    # eV / A^2
    if k <= 0:
        return None
    hw = HBAR_EV_FS * np.sqrt(k * G / AMU_A2_FS2_EV)
    E = kin + float(np.interp(x[j], rg, Vr) - Vr.min())
    return float(E / hw - 0.5), float(E), float(hw)


def pimd_positions(ps, R0, rng, beads=32, temperature=150.0, n_chains=8, equil_steps=1000, steps=4000, every=20,
                   dt=0.25, max_samples=20000, log=None):
    """Bead positions from path-integral MD (PIMD, PILE-L thermostat; diabml.dynamics.rpmd.RingPolymer) on the
    restrained S0 surface: samples of the exact quantum Boltzmann distribution of positions at `temperature`,
    anharmonicity included (at 150 K the molecule is in v = 0 of every mode the surface describes). n_chains
    independent ring polymers, every bead of every `every`-th step after equilibration, at most max_samples
    (random subset). Positions only: the vertical spectrum needs nothing else."""
    from .rpmd import RingPolymer
    rp = RingPolymer(ps.m, beads, temperature, lambda X: ps.energies_forces_batch(X, 0))
    q, p = rp.initial(R0, n_chains, rng)
    t0 = time.time()
    q, p = rp.run(q, p, equil_steps, dt, gamma0=0.01, lam=1.0, rng=rng)
    if log:
        log(f'PIMD: {n_chains} chains x {beads} beads at {temperature:g} K, equilibrated {equil_steps} steps '
            f'({time.time() - t0:.0f} s)')
    out, Es = [], []
    E, F = rp.forces(q)
    for i in range(int(steps)):
        q, p, E, F = rp.step(q, p, F, dt, 0.01, 1.0, rng)
        if (i + 1) % every == 0:
            out.append(q.reshape(-1, 5, 3).copy())
            Es.append(E.mean())
    P = np.concatenate(out)
    if len(P) > max_samples:
        P = P[rng.choice(len(P), max_samples, replace=False)]
    if log:
        log(f'PIMD: {len(out)} snapshots -> {len(P)} bead geometries ({time.time() - t0:.0f} s)')
    return P


# ------------------------------------------------------------------------------------------------ spectrum
def oscillator_strength(dE_eV, mu_au):
    """f = (2/3) dE |mu|^2 in atomic units; mu (..., c) in e bohr."""
    return 2.0 / 3.0 * np.asarray(dE_eV) / HARTREE_EV * np.sum(np.asarray(mu_au) ** 2, -1)


def ensemble_spectrum(dE, f, E_grid, delta=0.05):
    """Absorption cross section (cm^2) on E_grid (eV) from vertical energies dE (N, k) and oscillator strengths
    f (N, k), Gaussian broadening of standard deviation delta (eV)."""
    dE, f = np.asarray(dE, float), np.asarray(f, float)
    dE, f = dE.reshape(len(dE), -1), f.reshape(len(f), -1)
    g = np.exp(-0.5 * ((E_grid[None, None] - dE[..., None]) / delta) ** 2) / (delta * np.sqrt(2 * np.pi))
    return SIGMA_PREFACTOR_CM2_EV * np.sum(f[..., None] * g, axis=(0, 1)) / len(dE)


def band_stats(E, sigma):
    """Peak (eV, nm), peak cross section, FWHM (eV) and integrated oscillator strength of a band on grid E (eV)."""
    E, sigma = np.asarray(E, float), np.asarray(sigma, float)
    j = int(np.argmax(sigma))
    half = sigma >= sigma[j] / 2
    idx = np.where(half)[0]
    o = np.argsort(E)
    return {'peak_eV': float(E[j]), 'peak_nm': float(1239.84198 / E[j]), 'sigma_peak_cm2': float(sigma[j]),
            'fwhm_eV': float(E[idx].max() - E[idx].min()),
            'f_integrated': float(np.trapezoid(sigma[o], E[o]) / SIGMA_PREFACTOR_CM2_EV)}


# ------------------------------------------------------------------------------------------------ FSSH
def _align(V0, V1):
    """Flip columns of V1 to overlap positively with V0 (phase continuity of the eigenvectors)."""
    s = np.sign(np.sum(V0 * V1, 0))
    s[s == 0] = 1.0
    return V1 * s


def _propagator(M0, M1, V0, V1, dt):
    """Adiabatic-basis propagator over one step by local diabatization: V1^T exp(-i Omega_mid dt / hbar) V0."""
    Hm = 0.5 * (M0 + M1)
    w, Q = np.linalg.eigh(Hm)
    X = (Q * np.exp(-1j * w * dt / HBAR_EV_FS)) @ Q.T
    return V1.T @ X @ V0


def hop_probabilities(c0, c1, U, k, n_allowed):
    """GPT 2001 hopping probabilities out of active state k over one step (c1 = U c0); only states < n_allowed."""
    r0, r1 = abs(c0[k]) ** 2, abs(c1[k]) ** 2
    P = np.zeros(len(c0))
    if r0 <= 1e-14 or r1 >= r0:
        return P
    den = r0 - np.real(c1[k] * np.conj(U[k, k]) * np.conj(c0[k]))
    if abs(den) < 1e-14:
        return P
    for l in range(n_allowed):
        if l != k:
            P[l] = max(0.0, (r0 - r1) / r0 * np.real(c1[l] * np.conj(U[l, k]) * np.conj(c0[k])) / den)
    return P


def rescale_on_hop(v, m, d, dE):
    """Velocities after a hop that raises the potential by dE (eV), adjusted along d (5, 3); None if frustrated."""
    mi = m[:, None]
    a = 0.5 * np.sum(d * d / mi) * AMU_A2_FS2_EV
    b = np.sum(v * d) * AMU_A2_FS2_EV
    if a <= 0:
        return None
    disc = b * b - 4 * a * dE
    if disc < 0:
        return None
    g = (b + np.sqrt(disc)) / (2 * a) if b < 0 else (b - np.sqrt(disc)) / (2 * a)
    return v - g * d / mi


def kinetic(v, m):
    return 0.5 * float(np.sum(m[:, None] * v * v)) * AMU_A2_FS2_EV


def fragment_recoil(R, v, m, frag=None, target=O2_):
    """TKER (eV) of O2 against the CH2O centre of mass and the unit recoil velocity of O2 (relative). frag: the
    CH2O atoms (default the five-atom order C, O1, O2, H, H -> [0, 1, 3, 4]; [0, 1] for the triatomic)."""
    frag = [0, 1, 3, 4] if frag is None else list(frag)
    M = m[frag].sum()
    vc = (m[frag, None] * v[frag]).sum(0) / M
    vrel = v[target] - vc
    mu = m[target] * M / (m[target] + M)
    return 0.5 * mu * float(vrel @ vrel) * AMU_A2_FS2_EV, vrel / (np.linalg.norm(vrel) + 1e-30)


def fragment_energies(R, v, m):
    """Kinetic energy split at the end of a trajectory (eV): TKER of O2 against CH2O, the CH2O rotational energy
    (1/2 L^T I^-1 L about its centre of mass) and the rest of the CH2O kinetic energy (vibration). The CH2O
    potential energy is not included; the internal energy minus rotation minus this kinetic part is it."""
    frag = [0, 1, 3, 4]
    tker, _ = fragment_recoil(R, v, m)
    mf, Rf, vf = m[frag], R[frag], v[frag]
    M = mf.sum()
    rc, vc = (mf[:, None] * Rf).sum(0) / M, (mf[:, None] * vf).sum(0) / M
    r, u = Rf - rc, vf - vc
    k_int = 0.5 * float(np.sum(mf[:, None] * u * u)) * AMU_A2_FS2_EV
    L = (mf[:, None] * np.cross(r, u)).sum(0)
    I = np.einsum('i,ij->', mf, r * r) * np.eye(3) - np.einsum('i,ij,ik->jk', mf, r, r)
    e_rot = 0.5 * float(L @ np.linalg.solve(I, L)) * AMU_A2_FS2_EV
    return {'tker': tker, 'rot': e_rot, 'vib_kinetic': k_int - e_rot}


def run_fssh(ps, R0, V0, state, dt=0.2, t_max=300.0, r_diss=4.0, decoherence=0.1, rng=None, every=5,
             reverse_frustrated=False, max_drift_eV=0.2, record_positions=False):
    """One FSSH trajectory from positions R0 (5, 3) A and velocities V0 (A/fs) on adiabatic `state`.
    Returns a dict: per-step records (every `every` steps), hops, the outcome ('dissociated' with time, state,
    TKER and recoil direction; or 'bound'), and the total-energy drift. record_positions: also store the positions
    (record['R'], (n, 5, 3) A) at every recorded step."""
    rng = rng or np.random.default_rng()
    m = ps.m
    ns = ps.n_states
    R, v = np.array(R0, float), np.array(V0, float)
    s = ps.solve(R)
    nb = len(s['E'])
    c = np.zeros(nb, complex)
    c[state] = 1.0
    k = int(state)
    a = s['F'][k] / m[:, None] / AMU_A2_FS2_EV          # eV/A/amu -> A/fs^2
    E0 = s['E'][k] + kinetic(v, m)
    rec = {k_: [] for k_ in ('t', 'state', 'pop', 'E', 'r_OO', 'E_tot') + (('R',) if record_positions else ())}
    hops, frustrated = [], 0
    iOO = ps.names.index('r_OO')
    t, step = 0.0, 0
    out = {'outcome': 'bound', 't_end': t_max}
    t0 = time.time()
    while t < t_max:
        if step % every == 0:
            x = ps.coords(R)
            rec['t'].append(t); rec['state'].append(k); rec['pop'].append(np.abs(c[:ns]) ** 2)
            rec['E'].append(s['E'][:ns].copy()); rec['r_OO'].append(float(x[iOO]))
            rec['E_tot'].append(float(s['E'][k] + kinetic(v, m)))
            if record_positions:
                rec['R'].append(R.copy())
        # nuclei: velocity Verlet on the active state
        v_half = v + 0.5 * dt * a
        R = R + dt * v_half
        s1 = ps.solve(R)
        s1['V'] = _align(s['V'], s1['V'])
        # electrons: local diabatization over the step
        U = _propagator(s['M'], s1['M'], s['V'], s1['V'], dt)
        c1 = U @ c
        P = hop_probabilities(c, c1, U, k, ns)
        c = c1
        a = s1['F'][k] / m[:, None] / AMU_A2_FS2_EV
        v = v_half + 0.5 * dt * a
        # hop?
        xi, acc = rng.random(), 0.0
        for l in range(ns):
            acc += P[l]
            if xi < acc:
                G = s1['G']
                dEkl = s1['E'][l] - s1['E'][k]
                d = G[k, l] / (dEkl if abs(dEkl) > 1e-8 else 1e-8)
                vn = rescale_on_hop(v, m, d, dEkl)
                if vn is None:
                    frustrated += 1
                    if reverse_frustrated:
                        dm = d / m[:, None]
                        v = v - 2 * np.sum(v * d) / np.sum(d * dm) * dm
                else:
                    hops.append({'t': t + dt, 'from': k, 'to': l, 'gap_eV': float(abs(dEkl))})
                    k, v = l, vn
                    a = s1['F'][k] / m[:, None] / AMU_A2_FS2_EV
                break
        # energy-based decoherence
        if decoherence:
            ek = max(kinetic(v, m), 1e-6)
            for j in range(nb):
                if j != k:
                    tau = HBAR_EV_FS / max(abs(s1['E'][j] - s1['E'][k]), 1e-8) * (1 + decoherence * HARTREE_EV / ek)
                    c[j] *= np.exp(-dt / tau)
            rest = np.sum(np.abs(np.delete(c, k)) ** 2)
            if abs(c[k]) > 0:
                c[k] *= np.sqrt(max(0.0, 1 - rest)) / abs(c[k])
        s = s1
        t += dt
        step += 1
        x = ps.coords(R)
        if x[iOO] > r_diss:
            tker, uvec = fragment_recoil(R, v, m, frag=getattr(ps, 'fragment', None))
            out = {'outcome': 'dissociated', 't_end': t, 'state': k, 'tker_eV': tker, 'recoil': uvec.tolist(),
                   'coords_end': x.tolist(), 'R_end': R.tolist(), 'v_end': v.tolist()}
            break
    Etot = s['E'][k] + kinetic(v, m)
    out.update({'hops': hops, 'frustrated': frustrated, 'final_state': k, 'drift_eV': float(Etot - E0),
                'E_tot': float(Etot), 'seconds': time.time() - t0,
                'unstable': bool(abs(Etot - E0) > max_drift_eV),
                'record': {k_: np.array(v_) for k_, v_ in rec.items()}})
    return out
