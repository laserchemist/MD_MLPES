"""Three-dimensional quantum wavepacket on a learned diabatic matrix: CH2OO as a planar triatomic X-O1-O2, J = 0.

Code family: Bølge (3-D quantum wavepacket); see docs/code_names.md.

    from diabml.dynamics.wavepacket3d import JacobiGrid, WavepacketModel

    g = JacobiGrid.build(R=(1.0, 9.0, 0.025), r=(1.06, 1.88, 32), n_gamma=72)
    wp = WavepacketModel(g, diabatic_matrix_fn, n_states=5, e_cap=6.5)     # potential on the grid (eV)
    E0, phi0 = wp.ground_state(R_max=3.0)                                     # lowest vibronic state (Lanczos)
    psi0 = wp.initial_packet(phi0, mu_diab, excited=[1, 2, 3])                # mu . phi0 on the excited adiabats
    out = wp.propagate(psi0, t_max=300.0, dt=1.0, flux_R=7.0, energies=E)     # C(t) and energy-resolved flux

Model. The CH2 group is a pseudo-atom X of mass m_C + 2 m_H at the CH2 centre of mass. With the reference data's
fixed C-H frame (r_CH, a_HCO, symmetric and planar) the centre of mass lies on the C-O1 axis, delta = 2 m_H r_CH
cos(180 - a_HCO) / m_X beyond C, so the learned matrix's three coordinates map exactly onto the triatomic:
r_OO = |O2 - O1|, a_COO = angle X-O1-O2, r_CO = |X - O1| - delta. Jacobi coordinates: r = |X - O1| (the CH2O
"bond"), R from the X-O1 centre of mass to O2, gamma the angle between them. For J = 0 and radially reduced
wavefunctions (psi = R r Phi) the kinetic energy is

    T = -hbar^2/(2 mu_R) d^2/dR^2 - hbar^2/(2 mu_r) d^2/dr^2 + [hbar^2/(2 mu_R R^2) + hbar^2/(2 (mu_r r^2 + I_X))] j^2

with mu_R = m_O (m_X + m_O)/(m_X + 2 m_O), mu_r = m_X m_O/(m_X + m_O) and j^2 the Legendre operator in cos(gamma).
I_X = 0 is the point-mass triatomic (the same Hamiltonian as diabml.dynamics.triatomic, which runs classical FSSH
on it); I_X = the CH2 moment of inertia about its centre of mass (ch2_inertia=True) locks a rigid CH2 to the C-O
axis, as the restrained five-atom model does.

Representation. R: a uniform grid with FFT kinetic energy (periodic; an absorbing mask beyond R_cap removes the
outgoing flux before it wraps around). r: sine DVR on (r_min, r_max) (zero at both ends). gamma: Gauss-Legendre DVR
in cos(gamma), j^2 = T diag(j (j + 1)) T^T. The potential is the 5x5 learned matrix at every grid point, with its
eigenvalues capped at e_cap (eV) so the spectral range stays finite where the network extrapolates, and walls where
the geometry leaves the region the model describes (r_OO or the C...O2 distance below a minimum). Vectors are DVR
coefficients: sum |psi|^2 = 1.

Propagation: Chebyshev expansion of exp(-i H dt / hbar) (Tal-Ezer and Kosloff, J. Chem. Phys. 81, 3967 (1984))
followed by the absorbing mask exp(-W(R) dt / hbar), W = w0 ((R - R_cap)/(R_max - R_cap))^2.

Spectrum (Heller, Acc. Chem. Res. 14, 368 (1981)): for each in-plane polarization c, psi_c(0) = P_exc mu_c(R) phi0
with phi0 the ground vibronic state (all five components) and P_exc the projector onto the excited adiabats. Then

    S(E) = sum_c (1/(pi hbar)) Re int_0^T C_c(t) exp(i (E0 + E) t / hbar) g(t) dt,   C_c(t) = <psi_c(0)|psi_c(t)>
    sigma(E) = 1.0975e-16 cm^2 eV x (2/3) (E / E_h) S(E)          (|mu| in atomic units)

so that int sigma dE = 1.0975e-16 cm^2 x f, as in the nuclear-ensemble spectrum (diabml.dynamics.photo).
g(t) = exp(-(delta t / hbar)^2 / 2) gives a Gaussian line of standard deviation delta (eV).

Products (Balint-Kurti, Dixon and Marston, Int. Rev. Phys. Chem. 11, 317 (1992); the time-dependent flux method):
at R_f the energy-resolved amplitudes A(E) = int dt exp(i E t / hbar) psi(R_f, t) and dA/dR are accumulated during
the propagation; projected on the internal eigenstates phi_n of each diabatic state at R_f (C-O vibration x CH2O
in-plane rotation, energies eps_n), the flux F_n(E) = (hbar / mu_R) Im(A_n* dA_n) gives the state-resolved
dissociation probability P_n(E) = F_n(E) / (2 pi hbar S(E)) and the kinetic energy release TKER_n = E - eps_n.

Units: Angstrom, degrees (model coordinates), fs, eV, amu. hbar^2/(amu A^2) = 0.0041801 eV.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.fft as sfft
from scipy.special import jv

HBAR_EV_FS = 0.6582119569
AMU_A2_FS2_EV = 103.6427
H2M = HBAR_EV_FS ** 2 / AMU_A2_FS2_EV                   # hbar^2 / (1 amu 1 A^2) in eV
HARTREE_EV = 27.211386245988
EV_CM = 8065.543937
SIGMA_PREFACTOR_CM2_EV = 1.0975e-16
M_C, M_O, M_H = 12.000, 15.9949146, 1.00782503


# ------------------------------------------------------------------------------------------------ geometry
def ch2_pseudo_atom(r_ch=1.08, a_hco=120.0):
    """(mass amu, delta A, moment of inertia amu A^2) of a rigid, symmetric CH2 group: delta is how far its centre of
    mass lies beyond C on the C-O axis (away from O), I its in-plane moment of inertia about that centre."""
    m = M_C + 2 * M_H
    th = np.radians(180.0 - a_hco)                  # angle of each C-H to the axis pointing away from O
    ax, perp = r_ch * np.cos(th), r_ch * np.sin(th)
    delta = 2 * M_H * ax / m
    inertia = 2 * M_H * ((ax - delta) ** 2 + perp ** 2) + M_C * delta ** 2
    return m, float(delta), float(inertia)


def reduced_masses(m_x, m_o=M_O):
    """(mu_R, mu_r): O2 against the X-O1 centre of mass, and X-O1."""
    return m_o * (m_x + m_o) / (m_x + 2 * m_o), m_x * m_o / (m_x + m_o)


def jacobi_to_model(R, r, cos_g, m_x, delta, m_o=M_O):
    """Model coordinates (r_OO A, a_COO deg, r_CO A) and the C...O2 distance (A) for Jacobi R, r, cos(gamma)
    (broadcasting arrays). Frame: O1 at the origin, X on -x (the model's frame, diabml.geometry.ch2oo_xyz)."""
    R, r, cg = np.broadcast_arrays(np.asarray(R, float), np.asarray(r, float), np.asarray(cos_g, float))
    sg = np.sqrt(np.clip(1.0 - cg ** 2, 0.0, None))
    gx = -r * m_x / (m_x + m_o)                     # X-O1 centre of mass on the x axis
    ox, oy = gx + R * cg, R * sg                    # O2
    roo = np.hypot(ox, oy)
    cos_a = np.clip(-ox / np.maximum(roo, 1e-12), -1.0, 1.0)     # angle between O1->X (-x) and O1->O2
    a = np.degrees(np.arccos(cos_a))
    rco = r - delta
    cx = -rco                                       # C on the axis
    d_co2 = np.hypot(ox - cx, oy)
    return roo, a, rco, d_co2


def model_to_jacobi(r_oo, a_coo, r_co, m_x, delta, m_o=M_O):
    """(R, r, cos gamma) of model coordinates (inverse of jacobi_to_model)."""
    r = np.asarray(r_co, float) + delta
    a = np.radians(np.asarray(a_coo, float))
    ox, oy = -np.asarray(r_oo, float) * np.cos(a), np.asarray(r_oo, float) * np.sin(a)
    gx = -r * m_x / (m_x + m_o)
    Rx, Ry = ox - gx, oy
    R = np.hypot(Rx, Ry)
    return R, r, Rx / R


# ------------------------------------------------------------------------------------------------ DVRs
def sine_dvr(n, a, b):
    """Points (n,) and kinetic matrix for unit hbar^2/(2m) (A^-2) of the sine DVR on (a, b), zero at both ends
    (Colbert and Miller, J. Chem. Phys. 96, 1982 (1992), built from the particle-in-a-box basis)."""
    N = n + 1
    L = b - a
    i = np.arange(1, n + 1)
    x = a + L * i / N
    S = np.sqrt(2.0 / N) * np.sin(np.pi * np.outer(i, i) / N)          # orthogonal, symmetric
    k2 = (np.pi * i / L) ** 2
    return x, (S * k2) @ S.T


def legendre_dvr(n):
    """Gauss-Legendre points x = cos(gamma) (n,), weights, the orthogonal transformation T[k, j] =
    sqrt(w_k) Ptilde_j(x_k) (normalised Legendre functions) and the j^2 operator T diag(j (j + 1)) T^T."""
    x, w = np.polynomial.legendre.leggauss(n)
    P = np.zeros((n, n))
    P[:, 0] = 1.0
    if n > 1:
        P[:, 1] = x
    for j in range(1, n - 1):
        P[:, j + 1] = ((2 * j + 1) * x * P[:, j] - j * P[:, j - 1]) / (j + 1)
    jj = np.arange(n)
    T = np.sqrt(w)[:, None] * P * np.sqrt((2 * jj + 1) / 2.0)[None, :]
    J2 = (T * (jj * (jj + 1))) @ T.T
    return x, w, T, J2


@dataclass
class JacobiGrid:
    R: np.ndarray
    r: np.ndarray
    x: np.ndarray                   # cos(gamma), Gauss-Legendre
    w: np.ndarray
    T_leg: np.ndarray
    J2: np.ndarray
    Tr: np.ndarray                  # r kinetic energy matrix (eV)
    kR: np.ndarray                  # R kinetic energy in FFT order (eV)
    B: np.ndarray                   # (NR, Nr) angular prefactor (eV): H2M/2 (1/(mu_R R^2) + 1/(mu_r r^2 + I_X))
    m_x: float
    delta: float
    inertia: float
    mu_R: float
    mu_r: float
    meta: dict = field(default_factory=dict)

    @property
    def dR(self):
        return float(self.R[1] - self.R[0])

    @property
    def shape(self):
        return (len(self.R), len(self.r), len(self.x))

    @classmethod
    def build(cls, R=(1.0, 9.0, 0.025), r=(1.06, 1.88, 32), n_gamma=72, r_ch=1.08, a_hco=120.0, ch2_inertia=False):
        """R = (R_min, R_max, dR) A; r = (r_min, r_max, n points) A (sine DVR, so the ends are not grid points)."""
        m_x, delta, inertia = ch2_pseudo_atom(r_ch, a_hco)
        inertia = inertia if ch2_inertia else 0.0
        mu_R, mu_r = reduced_masses(m_x)
        Rg = np.arange(R[0], R[1] + 1e-9, R[2])
        rg, Tr1 = sine_dvr(int(r[2]), float(r[0]), float(r[1]))
        x, w, T, J2 = legendre_dvr(int(n_gamma))
        k = 2 * np.pi * sfft.fftfreq(len(Rg), d=R[2])
        kR = H2M * k ** 2 / (2 * mu_R)
        B = H2M / 2 * (1.0 / (mu_R * Rg[:, None] ** 2) + 1.0 / (mu_r * rg[None, :] ** 2 + inertia))
        return cls(R=Rg, r=rg, x=x, w=w, T_leg=T, J2=J2, Tr=H2M * Tr1 / (2 * mu_r), kR=kR, B=B, m_x=m_x,
                   delta=delta, inertia=inertia, mu_R=mu_R, mu_r=mu_r,
                   meta={'R': list(map(float, R)), 'r': [float(r[0]), float(r[1]), int(r[2])], 'n_gamma': int(n_gamma),
                         'r_ch': r_ch, 'a_hco': a_hco, 'ch2_inertia': bool(ch2_inertia)})

    def crop_R(self, R_max):
        """The same grid with R <= R_max (for the ground state, which lives in the well)."""
        n = int(np.searchsorted(self.R, R_max + 1e-9))
        k = 2 * np.pi * sfft.fftfreq(n, d=self.dR)
        return JacobiGrid(R=self.R[:n], r=self.r, x=self.x, w=self.w, T_leg=self.T_leg, J2=self.J2, Tr=self.Tr,
                          kR=H2M * k ** 2 / (2 * self.mu_R), B=self.B[:n], m_x=self.m_x, delta=self.delta,
                          inertia=self.inertia, mu_R=self.mu_R, mu_r=self.mu_r, meta=dict(self.meta))

    def model_coords(self):
        """(NR, Nr, Ng) arrays r_OO, a_COO, r_CO and the C...O2 distance at every grid point."""
        return jacobi_to_model(self.R[:, None, None], self.r[None, :, None], self.x[None, None, :], self.m_x,
                               self.delta)

    def kinetic_max(self):
        jmax = len(self.x) - 1
        return float(self.kR.max() + np.linalg.eigvalsh(self.Tr).max() + self.B.max() * jmax * (jmax + 1))


# ------------------------------------------------------------------------------------------------ potential
def potential_on_grid(grid, matrix_fn, n_states, e_cap=6.5, r_oo_min=1.0, d_co2_min=1.15, chunk=20000):
    """(NR, Nr, Ng, n, n) diabatic matrix (eV) on the grid. matrix_fn(X (N, 3) model coordinates) -> (N, n, n).
    Eigenvalues above e_cap are capped (the matrix is rebuilt from capped eigenvalues and the same eigenvectors);
    where r_OO < r_oo_min or C...O2 < d_co2_min the matrix is e_cap times the identity (a wall)."""
    roo, a, rco, dco2 = grid.model_coords()
    X = np.stack([roo.ravel(), a.ravel(), rco.ravel()], 1)
    wall = ((roo < r_oo_min) | (dco2 < d_co2_min)).ravel()
    V = np.empty((len(X), n_states, n_states))
    for i in range(0, len(X), chunk):
        V[i:i + chunk] = np.asarray(matrix_fn(X[i:i + chunk]), float)
    E, U = np.linalg.eigh(V)
    hi = E.max(1) > e_cap
    if hi.any():
        Ec = np.minimum(E[hi], e_cap)
        V[hi] = np.einsum('nij,nj,nkj->nik', U[hi], Ec, U[hi])
    V[wall] = e_cap * np.eye(n_states)
    return V.reshape(grid.shape + (n_states, n_states)), {'n_capped': int(hi.sum()), 'n_wall': int(wall.sum()),
                                                           'n_points': int(len(X))}


# ------------------------------------------------------------------------------------------------ Hamiltonian
class WavepacketModel:
    """H on a JacobiGrid with the diabatic potential V (NR, Nr, Ng, n, n). psi arrays have shape (NR, Nr, Ng, n)."""

    def __init__(self, grid, V, workers=-1):
        self.g, self.V = grid, np.ascontiguousarray(V)
        self.n = V.shape[-1]
        self.workers = workers
        self._Vmin = float(np.linalg.eigvalsh(V.reshape(-1, self.n, self.n)).min()) if V.size else 0.0
        self._Vmax = float(np.linalg.eigvalsh(V.reshape(-1, self.n, self.n)).max()) if V.size else 0.0

    # -- pieces
    def kinetic(self, psi):
        g = self.g
        out = sfft.ifft(g.kR[:, None, None, None] * sfft.fft(psi, axis=0, workers=self.workers), axis=0,
                        workers=self.workers)
        if not np.iscomplexobj(psi):
            out = out.real
        out = out + np.einsum('ij,ajgs->aigs', g.Tr, psi, optimize=True)
        out += g.B[:, :, None, None] * np.einsum('gh,arhs->args', g.J2, psi, optimize=True)
        return out

    def potential(self, psi):
        out = np.zeros_like(psi)
        for s in range(self.n):
            for t in range(self.n):
                out[..., s] += self.V[..., s, t] * psi[..., t]
        return out

    def apply(self, psi):
        return self.kinetic(psi) + self.potential(psi)

    def bounds(self, margin=0.05):
        """(E_min, E_max) enclosing the spectrum of H on this grid."""
        lo = self._Vmin - margin
        hi = self._Vmax + self.g.kinetic_max() + margin
        return lo, hi

    def energy(self, psi):
        return float(np.real(np.vdot(psi, self.apply(psi))) / np.real(np.vdot(psi, psi)))

    # -- ground state
    def ground_state(self, v0=None, tol=1e-9, maxiter=4000, ncv=40):
        """(E0, phi0) lowest eigenpair of H (real, normalised) by Lanczos (scipy eigsh)."""
        from scipy.sparse.linalg import LinearOperator, eigsh
        shp = self.g.shape + (self.n,)
        N = int(np.prod(shp))
        op = LinearOperator((N, N), matvec=lambda v: self.apply(np.asarray(v, float).reshape(shp)).ravel(),
                            dtype=float)
        w, vec = eigsh(op, k=1, which='SA', v0=None if v0 is None else np.asarray(v0, float).ravel(), tol=tol,
                       maxiter=maxiter, ncv=ncv)
        phi = vec[:, 0].reshape(shp)
        phi /= np.linalg.norm(phi)
        if phi.sum() < 0:
            phi = -phi
        return float(w[0]), phi

    # -- propagation
    def chebyshev_coefficients(self, dt, tol=1e-12):
        lo, hi = self.bounds()
        half, mid = (hi - lo) / 2, (hi + lo) / 2
        alpha = half * dt / HBAR_EV_FS
        n = int(alpha) + 10
        while abs(jv(n, alpha)) > tol or n < alpha:
            n += 5
        a = np.array([jv(k, alpha) * (1 if k == 0 else 2) * (-1j) ** k for k in range(n + 1)])
        return a, half, mid

    def step(self, psi, coef, half, mid, dt):
        Hn = lambda v: (self.apply(v) - mid * v) / half
        p0 = psi
        p1 = Hn(psi)
        out = coef[0] * p0 + coef[1] * p1
        for k in range(2, len(coef)):
            p2 = 2 * Hn(p1) - p0
            out += coef[k] * p2
            p0, p1 = p1, p2
        return np.exp(-1j * mid * dt / HBAR_EV_FS) * out

    def propagate(self, psi0, t_max, dt=1.0, R_cap=None, w0=0.5, flux_R=None, energies=None, every=1, log=None,
                  window_eV=0.0):
        """Propagate psi0 to t_max (fs). Returns dict with t (fs), C (autocorrelation), norm, and if flux_R is set the
        energy-resolved amplitudes A (NE, Nr, Ng, n) and dA/dR at the grid point nearest flux_R for `energies` (eV,
        total energy), accumulated with the window g(t) = exp(-(window_eV t / hbar)^2 / 2)."""
        g = self.g
        coef, half, mid = self.chebyshev_coefficients(dt)
        R_cap = g.R[-1] - 2.0 if R_cap is None else R_cap
        W = np.where(g.R > R_cap, w0 * ((g.R - R_cap) / max(g.R[-1] - R_cap, 1e-9)) ** 2, 0.0)
        mask = np.exp(-W * dt / HBAR_EV_FS)[:, None, None, None]
        psi = np.array(psi0, complex)
        nsteps = int(round(t_max / dt))
        ts, C, norms = [0.0], [complex(np.vdot(psi0, psi))], [float(np.real(np.vdot(psi, psi)))]
        flux = flux_R is not None and energies is not None
        if flux:
            iF = int(np.argmin(np.abs(g.R - flux_R)))
            E = np.asarray(energies, float)
            k = 2 * np.pi * sfft.fftfreq(len(g.R), d=g.dR)
            ph = np.exp(1j * k * (g.R[iF] - g.R[0])) / len(g.R)          # inverse-FFT row for R[iF]
            A = np.zeros((len(E),) + psi.shape[1:], complex)
            dA = np.zeros_like(A)
        t0 = time.time()
        for n in range(1, nsteps + 1):
            psi = self.step(psi, coef, half, mid, dt) * mask
            t = n * dt
            if flux:
                wt = np.exp(-0.5 * (window_eV * t / HBAR_EV_FS) ** 2) * dt
                ek = np.exp(1j * E * t / HBAR_EV_FS) * wt
                val = psi[iF]
                der = np.tensordot(ph * 1j * k, sfft.fft(psi, axis=0, workers=self.workers), axes=(0, 0))
                A += ek[:, None, None, None] * val[None]
                dA += ek[:, None, None, None] * der[None]
            if n % every == 0:
                ts.append(t)
                C.append(complex(np.vdot(psi0, psi)))
                norms.append(float(np.real(np.vdot(psi, psi))))
            if log and (n % max(1, nsteps // 20) == 0 or n == nsteps):
                log(f'    t = {t:.0f} fs, norm {norms[-1]:.4f}, |C| {abs(C[-1]):.4f} ({time.time() - t0:.0f} s)')
        out = {'t': np.array(ts), 'C': np.array(C), 'norm': np.array(norms), 'n_cheb': len(coef),
               'seconds': time.time() - t0, 'R_cap': float(R_cap)}
        if flux:
            # continuum normalisation: DVR coefficients are sqrt(dR) psi(R)
            out.update({'A': A / np.sqrt(g.dR), 'dA': dA / np.sqrt(g.dR), 'R_f': float(g.R[iF]), 'energies': E})
        return out


# ------------------------------------------------------------------------------------------------ initial packet
def excited_projector_apply(V, vec, excited, U=None):
    """P_exc vec at every grid point: sum over the excited adiabats k of U_k (U_k^T vec). V (..., n, n), vec (..., n).
    Independent of the eigenvectors' signs. Pass the eigenvectors U of the uncapped matrix where eigenvalues were
    capped: capped eigenvalues are degenerate, and eigh would mix their eigenvectors arbitrarily."""
    if U is None:
        _, U = np.linalg.eigh(V)
    Uk = U[..., :, excited]                                   # (..., n, nk)
    c = np.einsum('...sk,...s->...k', Uk, vec)
    return np.einsum('...sk,...k->...s', Uk, c)


def initial_packets(V, phi0, mu_diab, excited, U=None):
    """psi_c = P_exc mu_c phi0 for each in-plane component c. mu_diab (..., n, n, 2) diabatic dipole matrix (a.u.),
    or (n, n, 2) for a fixed (Condon) matrix; U: eigenvectors of the uncapped matrix (see excited_projector_apply).
    Returns (2, NR, Nr, Ng, n) and the norms (|mu|^2 weights, a.u.)."""
    out = []
    for c in range(mu_diab.shape[-1]):
        m = mu_diab[..., c]
        v = np.einsum('...st,...t->...s', m, phi0) if m.ndim > 2 else phi0 @ m.T
        out.append(excited_projector_apply(V, v, excited, U))
    out = np.array(out)
    return out, np.array([float(np.vdot(p, p).real) for p in out])


# ------------------------------------------------------------------------------------------------ analysis
def spectrum_from_autocorrelation(t, C, E0, E_photon, window_eV=0.01):
    """S(E_photon) (1/eV, summed over the C given: pass the summed autocorrelation) and sigma (cm^2) for
    autocorrelation C(t) (|mu|^2 weighted, a.u.), t uniform (fs)."""
    t, C = np.asarray(t, float), np.asarray(C, complex)
    dt = t[1] - t[0]
    g = np.exp(-0.5 * (window_eV * t / HBAR_EV_FS) ** 2)
    w = np.full(len(t), dt)
    w[0] = w[-1] = dt / 2                                     # trapezoid
    Etot = E0 + np.asarray(E_photon, float)
    ph = np.exp(1j * np.outer(Etot, t) / HBAR_EV_FS)
    S = (ph @ (C * g * w)).real / (np.pi * HBAR_EV_FS)
    sigma = SIGMA_PREFACTOR_CM2_EV * (2.0 / 3.0) * (np.asarray(E_photon) / HARTREE_EV) * S
    return S, sigma


def internal_states(grid, V_f, state):
    """Internal eigenstates of one diabatic state at R_f: H = T_r + B_r(r) j^2 + V_ss(R_f, r, gamma).
    V_f (Nr, Ng, n, n). Returns eps (M,) eV, phi (Nr*Ng, M), <j^2> and the rotational energy <B_r j^2> (eV)."""
    Nr, Ng = len(grid.r), len(grid.x)
    Br = H2M / 2 / (grid.mu_r * grid.r ** 2 + grid.inertia)
    I_r, I_g = np.eye(Nr), np.eye(Ng)
    H = np.kron(grid.Tr, I_g) + np.kron(np.diag(Br), grid.J2) + np.diag(V_f[:, :, state, state].ravel())
    eps, phi = np.linalg.eigh(H)
    Hrot = np.kron(np.diag(Br), grid.J2)
    erot = np.einsum('in,ij,jn->n', phi, Hrot, phi)
    j2 = np.einsum('in,ij,jn->n', phi, np.kron(I_r, grid.J2), phi)
    return eps, phi, j2, erot


def product_distributions(grid, V, prop, S_total, E0, max_states=None):
    """State-resolved fluxes at R_f from propagate() output (one polarization; sum the F over polarizations before
    normalising). Returns per diabatic state s: eps (M,), F (NE, M) flux (fs), erot (M,), j2 (M,)."""
    iF = int(np.argmin(np.abs(grid.R - prop['R_f'])))
    Vf = V[iF]
    out = []
    hbar_mu = HBAR_EV_FS / grid.mu_R / AMU_A2_FS2_EV            # A^2 / fs
    for s in range(V.shape[-1]):
        eps, phi, j2, erot = internal_states(grid, Vf, s)
        if max_states:
            keep = np.argsort(eps)[:max_states]
            eps, phi, j2, erot = eps[keep], phi[:, keep], j2[keep], erot[keep]
        a = prop['A'][..., s].reshape(len(prop['energies']), -1) @ phi
        da = prop['dA'][..., s].reshape(len(prop['energies']), -1) @ phi
        F = hbar_mu * np.imag(np.conj(a) * da)
        out.append({'eps': eps, 'F': F, 'erot': erot, 'j2': j2})
    return out


def tker_distribution(products, E_tot, weights, grid_cm, width_cm=150.0):
    """P(TKER) (normalised on grid_cm) and means at one total energy from per-state eps and weights (list per state,
    flux at that energy). Returns dict with grid, P, mean_tker_eV, mean_rot_eV, mean_vib_eV, by_state shares."""
    tk, wt, er, ev = [], [], [], []
    eps_min = min(float(p['eps'].min()) for p in products)
    for p, w in zip(products, weights):
        tk.append(E_tot - p['eps'])
        wt.append(np.clip(w, 0.0, None))
        er.append(p['erot'])
        ev.append(p['eps'] - eps_min - p['erot'])
    tk, wt, er, ev = map(np.concatenate, (tk, wt, er, ev))
    open_ = tk > 0
    wt = np.where(open_, wt, 0.0)
    tot = wt.sum()
    if tot <= 0:
        return None
    x = tk * EV_CM
    P = np.exp(-0.5 * ((np.asarray(grid_cm)[:, None] - x[None]) / width_cm) ** 2) @ wt
    P /= np.trapezoid(P, grid_cm) if hasattr(np, 'trapezoid') else np.trapz(P, grid_cm)
    shares = [float(np.clip(w, 0, None)[(E_tot - p['eps']) > 0].sum() / tot) for p, w in zip(products, weights)]
    return {'grid_cm': np.asarray(grid_cm), 'P': P, 'mean_tker_eV': float((wt * tk).sum() / tot),
            'mean_rot_eV': float((wt * er).sum() / tot), 'mean_vib_eV': float((wt * ev).sum() / tot),
            'E_avl_eV': float(E_tot - eps_min), 'eps_min_eV': eps_min, 'state_shares': shares, 'flux_total': float(tot)}
