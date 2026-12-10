"""Photoabsorption and photodissociation of CH2OO on a learned diabatic matrix: nuclear-ensemble UV spectrum and
fewest-switches surface hopping (FSSH) from the bright state.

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


# ------------------------------------------------------------------------------------------------ the surface
class PhotoSurface:
    """One learned matrix (not an ensemble average: eigenvectors must come from a single matrix) on planar CH2OO,
    with the C-H frame restrained as in diabml.dynamics.monitor. n_states: the adiabatic states to hop among."""

    def __init__(self, model, names, fixed=None, n_states=None, ref_geometry=None):
        self.model, self.names = model, list(names)
        self.fixed = {k.lower(): float(v) for k, v in (fixed or {}).items()}
        geo = dict(self.fixed, **{k.lower(): v for k, v in (ref_geometry or {}).items()})
        self.atoms0 = ch2oo_atoms(**geo)
        self.coord_fn = ch2oo_coordinates(self.names)
        self.surface = reduced_restraints(CoordinateSurface(model, self.coord_fn), self.atoms0.positions,
                                          free=self.names)
        self.n_states = int(n_states or model.n_states)
        self.m = self.atoms0.get_masses()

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
        return {'M': M.numpy(), 'E': E.numpy(), 'V': V.numpy(), 'G': G,
                'F': -np.stack([G[k, k] for k in range(ns)])}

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


# ------------------------------------------------------------------------------------------------ Wigner sampling
def wigner_ensemble(ps, R0, n, rng, min_cm=100.0, delta=0.005):
    """n geometries and velocities from the harmonic v = 0 Wigner distribution of S0 at its minimum R0.
    Modes below min_cm (translations, rotations) are left out. Returns positions (n, 5, 3), velocities (n, 5, 3)
    in A/fs, the frequencies (cm-1) and the harmonic zero-point energy (eV) of the sampled modes."""
    nu, V = ps.normal_modes(R0, delta)
    m = np.repeat(ps.m, 3)
    vib = np.where(nu > min_cm)[0]
    w = nu[vib] / EV_CM / HBAR_EV_FS                           # angular frequency, 1/fs
    sq = np.sqrt(HBAR_EV_FS / (2 * w) / AMU_A2_FS2_EV)         # sd of Q (amu^1/2 A)
    sp = np.sqrt(HBAR_EV_FS * w / 2 / AMU_A2_FS2_EV)           # sd of P (amu^1/2 A / fs)
    Q = rng.standard_normal((n, len(vib))) * sq
    Pm = rng.standard_normal((n, len(vib))) * sp
    L = V[:, vib] / np.sqrt(m)[:, None]                        # mass-weighted -> Cartesian
    pos = np.asarray(R0, float)[None] + (Q @ L.T).reshape(n, 5, 3)
    vel = (Pm @ L.T).reshape(n, 5, 3)
    return {'positions': pos, 'velocities': vel, 'freq_cm': nu, 'sampled_cm': nu[vib],
            'zpe_eV': float(0.5 * np.sum(nu[vib]) / EV_CM)}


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


def fragment_recoil(R, v, m):
    """TKER (eV) of O2 against the CH2O centre of mass and the unit recoil velocity of O2 (relative)."""
    frag = [0, 1, 3, 4]
    M = m[frag].sum()
    vc = (m[frag, None] * v[frag]).sum(0) / M
    vrel = v[O2_] - vc
    mu = m[O2_] * M / (m[O2_] + M)
    return 0.5 * mu * float(vrel @ vrel) * AMU_A2_FS2_EV, vrel / (np.linalg.norm(vrel) + 1e-30)


def run_fssh(ps, R0, V0, state, dt=0.2, t_max=300.0, r_diss=4.0, decoherence=0.1, rng=None, every=5,
             reverse_frustrated=False, max_drift_eV=0.2):
    """One FSSH trajectory from positions R0 (5, 3) A and velocities V0 (A/fs) on adiabatic `state`.
    Returns a dict: per-step records (every `every` steps), hops, the outcome ('dissociated' with time, state,
    TKER and recoil direction; or 'bound'), and the total-energy drift."""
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
    rec = {k_: [] for k_ in ('t', 'state', 'pop', 'E', 'r_OO', 'E_tot')}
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
            tker, uvec = fragment_recoil(R, v, m)
            out = {'outcome': 'dissociated', 't_end': t, 'state': k, 'tker_eV': tker, 'recoil': uvec.tolist(),
                   'coords_end': x.tolist()}
            break
    Etot = s['E'][k] + kinetic(v, m)
    out.update({'hops': hops, 'frustrated': frustrated, 'final_state': k, 'drift_eV': float(Etot - E0),
                'E_tot': float(Etot), 'seconds': time.time() - t0,
                'unstable': bool(abs(Etot - E0) > max_drift_eV),
                'record': {k_: np.array(v_) for k_, v_ in rec.items()}})
    return out
