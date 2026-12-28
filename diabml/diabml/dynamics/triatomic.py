"""Classical counterpart of the 3-D wavepacket: CH2OO as a planar triatomic X-O1-O2 (X = CH2 pseudo-atom) on the same
learned diabatic matrix, for fewest-switches surface hopping with diabml.dynamics.photo.run_fssh.

    from diabml.dynamics.triatomic import TriatomicSurface, triatomic_wigner, fragment_energies3

    ts = TriatomicSurface(model, n_states=4)            # model: one learned matrix in (r_OO, a_COO, r_CO)
    R0 = ts.minimize()                                    # S0 minimum, positions (3, 3) A: X, O1, O2
    ens = triatomic_wigner(ts, R0, n=5000, rng=rng)       # harmonic Wigner sample of the three vibrations
    out = run_fssh(ts, ens['positions'][i], ens['velocities'][i], state=1, dt=0.25)

The surface maps Cartesian X, O1, O2 onto the model's coordinates exactly as diabml.dynamics.wavepacket3d does
(r_OO = |O2 - O1|, a_COO = angle X-O1-O2, r_CO = |X - O1| - delta), so FSSH here and the wavepacket solve the same
Hamiltonian: the difference between them is quantum versus classical nuclei (zero-point energy, tunnelling,
interference), not the surface. There are no restraints: the three atoms have exactly the model's three internal
coordinates (and stay in their plane). The five-atom FSSH of diabml.dynamics.photo differs from this by the
CH2 group's own inertia and restrained vibrations.

Products: the TKER of O2 against the X-O1 centre of mass (photo.fragment_recoil with fragment = [0, 1]); the
CH2O rotational energy L^2 / (2 mu_r r^2) and the C-O stretch energy (radial kinetic + the state's potential along r
at the end of the trajectory, relative to its minimum along r) from fragment_energies3.
"""
from __future__ import annotations

import numpy as np
import torch

from .photo import AMU_A2_FS2_EV, EV_CM, HBAR_EV_FS, _align  # noqa: F401  (re-exported for callers)
from .wavepacket3d import M_O, ch2_pseudo_atom

X_, O1_, O2_ = 0, 1, 2


def _coords_t(R, delta):
    """torch (..., 3, 3) positions -> (..., 3) model coordinates r_OO (A), a_COO (deg), r_CO (A)."""
    a = R[..., X_, :] - R[..., O1_, :]
    b = R[..., O2_, :] - R[..., O1_, :]
    ra, rb = torch.linalg.norm(a, dim=-1), torch.linalg.norm(b, dim=-1)
    c = (a * b).sum(-1) / (ra * rb)
    ang = torch.rad2deg(torch.arccos(torch.clamp(c, -1 + 1e-12, 1 - 1e-12)))
    return torch.stack([rb, ang, ra - delta], -1)


class TriatomicSurface:
    """Learned diabatic matrix on three atoms X, O1, O2 (Cartesian, A). Interface of photo.PhotoSurface used by
    run_fssh: names, m, n_states, fragment, solve(R), coords(R)."""

    names = ['r_OO', 'a_COO', 'r_CO']

    def __init__(self, model, n_states=4, r_ch=1.08, a_hco=120.0):
        self.model = model
        m_x, self.delta, _ = ch2_pseudo_atom(r_ch, a_hco)
        self.m = np.array([m_x, M_O, M_O])
        self.n_states = int(n_states)
        self.fragment = [X_, O1_]
        self.symbols = ['X', 'O', 'O']

    def matrix_t(self, Rt):
        return self.model.matrix_t(_coords_t(Rt, self.delta)[None])[0]

    def coords(self, R):
        with torch.no_grad():
            return _coords_t(torch.tensor(np.asarray(R, float)), self.delta).numpy()

    def geometry(self, r_oo, a_coo, r_co):
        """Positions (3, 3) of model coordinates: O1 at the origin, X on -x, molecule in the xy plane."""
        a = np.radians(a_coo)
        return np.array([[-(r_co + self.delta), 0.0, 0.0], [0.0, 0.0, 0.0],
                         [-r_oo * np.cos(a), r_oo * np.sin(a), 0.0]])

    def solve(self, R, couplings=True):
        """Same contents as PhotoSurface.solve: M, E, V, F (ns, 3, 3), G (ns, ns, 3, 3)."""
        Rt = torch.tensor(np.asarray(R, float), dtype=torch.float64)
        with torch.no_grad():
            M = self.matrix_t(Rt)
        try:
            J = torch.autograd.functional.jacobian(self.matrix_t, Rt, vectorize=True)
        except Exception:
            J = torch.autograd.functional.jacobian(self.matrix_t, Rt)
        E, V = torch.linalg.eigh(M)
        ns = min(self.n_states, len(E))
        Vs = V[:, :ns]
        G = torch.einsum('ik,ijab,jl->klab', Vs, J, Vs).numpy()
        return {'M': M.numpy(), 'E': E.numpy(), 'V': V.numpy(), 'G': G,
                'F': -np.stack([G[k, k] for k in range(ns)])}

    def energy(self, R, state=0):
        return float(np.linalg.eigvalsh(self.solve(R, couplings=False)['M'])[state])

    def minimize(self, x0=(1.35, 118.0, 1.27)):
        """S0 minimum in the model coordinates (Nelder-Mead on the three coordinates), as positions (3, 3)."""
        from scipy.optimize import minimize

        def f(x):
            with torch.no_grad():
                M = self.model.matrix_t(torch.tensor(np.asarray(x, float))[None])[0]
            return float(torch.linalg.eigvalsh(M)[0])
        res = minimize(f, np.asarray(x0, float), method='Nelder-Mead',
                       options={'xatol': 1e-6, 'fatol': 1e-9, 'maxiter': 4000})
        return self.geometry(*res.x)

    def hessian(self, R, state=0):
        """Cartesian Hessian (9, 9) eV/A^2 of one adiabatic state."""
        Rt = torch.tensor(np.asarray(R, float), dtype=torch.float64).reshape(-1)
        f = lambda x: torch.linalg.eigvalsh(self.matrix_t(x.reshape(3, 3)))[state]
        return torch.autograd.functional.hessian(f, Rt).numpy()

    def normal_modes(self, R, state=0):
        """(frequencies cm-1 ascending, mass-weighted eigenvectors (9, 9)); the three largest are the vibrations."""
        H = self.hessian(R, state)
        m = np.repeat(self.m, 3)
        lam, V = np.linalg.eigh(H / np.sqrt(np.outer(m, m)))
        nu = 521.47 * np.sign(lam) * np.sqrt(np.abs(lam))
        return nu, V


def triatomic_wigner(ts, R0, n, rng, min_cm=100.0, temperature=0.0, zpe_scale=1.0):
    """Harmonic Wigner sample of the triatomic's S0 vibrations at R0 (as photo.wigner_ensemble, all modes the
    model's). Returns positions (n, 3, 3), velocities (n, 3, 3) A/fs, freq_cm (sampled), zpe_eV."""
    nu, V = ts.normal_modes(R0)
    vib = np.where(nu > min_cm)[0]
    w = nu[vib] / EV_CM / HBAR_EV_FS
    if temperature and temperature > 0:
        x = nu[vib] / EV_CM / (8.617333262e-5 * float(temperature))
        cth = 1.0 / np.tanh(0.5 * x)
    else:
        cth = np.ones(len(vib))
    cth = cth * float(zpe_scale)
    sq = np.sqrt(HBAR_EV_FS / (2 * w) * cth / AMU_A2_FS2_EV)
    sp = np.sqrt(HBAR_EV_FS * w / 2 * cth / AMU_A2_FS2_EV)
    Q = rng.standard_normal((n, len(vib))) * sq
    P = rng.standard_normal((n, len(vib))) * sp
    m = np.repeat(ts.m, 3)
    L = V[:, vib] / np.sqrt(m)[:, None]
    return {'positions': np.asarray(R0, float)[None] + (Q @ L.T).reshape(n, 3, 3),
            'velocities': (P @ L.T).reshape(n, 3, 3), 'freq_cm': nu[vib],
            'zpe_eV': float(0.5 * nu[vib].sum() / EV_CM * float(zpe_scale))}


def fragment_energies3(ts, R, v, state, r_grid=None):
    """Energy split at the end of a triatomic trajectory (eV): TKER of O2 against the X-O1 centre of mass, CH2O
    rotation L^2/(2 mu_r r^2), C-O stretch energy (radial kinetic energy + potential of `state` along r_CO at fixed
    r_OO and a_COO, relative to its minimum on r_grid)."""
    from .photo import fragment_recoil
    m = ts.m
    tker, _ = fragment_recoil(R, v, m, frag=ts.fragment, target=O2_)
    mx, mo = m[X_], m[O1_]
    d = R[X_] - R[O1_]
    u = v[X_] - v[O1_]
    r = np.linalg.norm(d)
    mu = mx * mo / (mx + mo)
    ur = float(u @ d) / r
    k_rad = 0.5 * mu * ur ** 2 * AMU_A2_FS2_EV
    L = mu * np.cross(d, u)
    e_rot = 0.5 * float(L @ L) / (mu * r * r) * AMU_A2_FS2_EV
    x = ts.coords(R)
    rg = np.linspace(1.05, 1.75, 141) if r_grid is None else np.asarray(r_grid)
    X = np.c_[np.full(len(rg), x[0]), np.full(len(rg), x[1]), rg]
    with torch.no_grad():
        Mx = ts.model.matrix_t(torch.tensor(np.r_[X, x[None]]))
    E = torch.linalg.eigvalsh(Mx)[:, state].numpy()
    e_co = k_rad + float(E[-1] - E[:-1].min())
    return {'tker': tker, 'rot': e_rot, 'co': e_co, 'r_CO': float(x[2])}
