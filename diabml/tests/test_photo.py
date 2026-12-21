"""Pure parts of the UV dynamics (diabml.dynamics.photo): spectrum normalisation, the local-diabatization
propagator, hopping probabilities and velocity rescaling."""
import numpy as np

from diabml.dynamics import photo as P


def test_spectrum_integrates_to_f():
    rng = np.random.default_rng(0)
    dE = rng.normal(3.8, 0.3, (400, 2))
    f = np.c_[np.full(400, 0.1), np.full(400, 0.01)]
    E = np.arange(1.0, 7.0, 0.001)
    s = P.ensemble_spectrum(dE, f, E, delta=0.05)
    assert abs(np.trapezoid(s, E) / P.SIGMA_PREFACTOR_CM2_EV - 0.11) < 1e-3
    st = P.band_stats(E, P.ensemble_spectrum(dE[:, 0], f[:, 0], E, 0.05))
    assert abs(st['f_integrated'] - 0.1) < 1e-3 and abs(st['peak_eV'] - 3.8) < 0.1
    # one state passed as 1-D arrays is the same as a column
    assert np.allclose(P.ensemble_spectrum(dE[:, 0], f[:, 0], E), P.ensemble_spectrum(dE[:, :1], f[:, :1], E))


def _two_state(x):
    M = np.array([[x, 0.05], [0.05, -x]])
    E, V = np.linalg.eigh(M)
    return M, V


def test_propagator_unitary_and_hops_conserve_probability():
    M0, V0 = _two_state(-0.1)
    M1, V1 = _two_state(0.1)
    V1 = P._align(V0, V1)
    U = P._propagator(M0, M1, V0, V1, dt=0.5)
    assert np.allclose(U.conj().T @ U, np.eye(2), atol=1e-12)
    c0 = np.array([1.0, 0.0], complex)
    c1 = U @ c0
    p = P.hop_probabilities(c0, c1, U, 0, 2)
    # through the crossing the population leaves state 0, and the hop probability is that loss
    assert abs(p[1] - (1 - abs(c1[0]) ** 2)) < 1e-10 and p[0] == 0


def test_rescale_conserves_energy_or_frustrates():
    rng = np.random.default_rng(1)
    m = np.array([12.0, 16.0, 16.0, 1.0, 1.0])
    v = rng.normal(0, 0.01, (5, 3))
    d = m[:, None] * v + 0.2 * m[:, None] * rng.normal(0, 0.01, (5, 3))   # mostly along the momentum
    ke = P.kinetic(v, m)
    dE = 0.3 * ke
    vn = P.rescale_on_hop(v, m, d, dE)
    assert vn is not None and abs(P.kinetic(vn, m) - (ke - dE)) < 1e-10
    assert P.rescale_on_hop(v, m, d, 10 * ke) is None


def test_fragment_recoil_of_a_free_atom():
    m = np.array([12.0, 16.0, 16.0, 1.0, 1.0])
    v = np.zeros((5, 3))
    v[2] = [0.01, 0.0, 0.0]                       # A/fs, the CH2O fragment at rest
    tker, u = P.fragment_recoil(np.zeros((5, 3)), v, m)
    M = 30.0
    mu = 16 * M / (16 + M)
    assert abs(tker - 0.5 * mu * 1e-4 * P.AMU_A2_FS2_EV) < 1e-12 and np.allclose(u, [1, 0, 0])


class _Stub(torch.nn.Module if False else object):
    """A 5x5 matrix model of (r_OO, a_COO, r_CO): harmonic S0, flat excited diagonals, small couplings."""
    n_states = 4
    meta = {'coord_names': ['r_OO', 'a_COO', 'r_CO'], 'fixed_coordinates': {'r_CH': 1.08, 'a_HCO': 120.0}}

    def matrix_t(self, X):
        import torch
        X = torch.as_tensor(X, dtype=torch.float64)
        e0 = (0.5 * 20.0 * (X[:, 0] - 1.35) ** 2 + 0.5 * 2.0 * torch.deg2rad(X[:, 1] - 117.0) ** 2
              + 0.5 * 60.0 * (X[:, 2] - 1.27) ** 2)
        d = torch.stack([e0, e0 + 3.0, e0 + 4.0, e0 + 5.0, e0 + 9.0], 1)
        M = torch.diag_embed(d)
        off = 0.05 * torch.ones(5, 5, dtype=torch.float64) - 0.05 * torch.eye(5, dtype=torch.float64)
        return M + off[None]

    def matrix(self, X):
        return self.matrix_t(X).detach().numpy()


import torch  # noqa: E402


def test_mode_selection_batch_forces_and_co_action():
    pytest = __import__('pytest')
    pytest.importorskip('ase')
    st = _Stub()
    ps = P.PhotoSurface(st, st.meta['coord_names'], st.meta['fixed_coordinates'])
    R0 = ps.minimize()
    assert np.allclose(ps.coords(R0), [1.35, 117.0, 1.27], atol=2e-2)
    rng = np.random.default_rng(0)
    a = P.wigner_ensemble(ps, R0, 2000, rng, modes='all')
    m = P.wigner_ensemble(ps, R0, 2000, rng, modes='model')
    assert m['zpe_eV'] < a['zpe_eV'] and len(m['sampled_cm']) >= 3
    Xa, _, _ = ps.batch(a['positions'])
    Xm, _, _ = ps.batch(m['positions'])
    assert np.allclose(Xa.std(0), Xm.std(0), rtol=0.15)          # the model coordinates keep their spread
    t = P.wigner_ensemble(ps, R0, 2000, rng, temperature=1000.0)
    assert t['zpe_eV'] == m['zpe_eV'] and ps.batch(t['positions'])[0][:, 1].std() > Xm[:, 1].std()
    h = P.wigner_ensemble(ps, R0, 2000, rng, zpe_scale=0.5)        # reduced zero point: widths x sqrt(0.5)
    assert abs(h['zpe_eV'] - 0.5 * m['zpe_eV']) < 1e-12
    assert abs(ps.batch(h['positions'])[0].std(0)[0] / Xm.std(0)[0] - np.sqrt(0.5)) < 0.08
    assert abs(np.abs(h['velocities']).std() / np.abs(m['velocities']).std() - np.sqrt(0.5)) < 0.08
    E, F = ps.energies_forces_batch(a['positions'][:8])
    s = ps.solve(a['positions'][3])
    assert abs(E[3] - s['E'][0]) < 1e-10 and np.abs(F[3] - s['F'][0]).max() < 1e-8
    Ra = ps.asymptote_positions(R0)
    n, Eco, hw = P.co_stretch_action(ps, Ra, np.zeros((5, 3)), 0)
    assert abs(n + 0.5) < 1e-3 and Eco < 1e-4 and 0.1 < hw < 0.4
    zpe, nu = P.product_zpe(ps, R0)
    assert len(nu) >= 1 and abs(zpe - 0.5 * nu.sum() / P.EV_CM) < 1e-12


def test_damped_dihedral_and_fragment_energies():
    pytest = __import__('pytest')
    pytest.importorskip('ase')
    st = _Stub()
    plain = P.PhotoSurface(st, st.meta['coord_names'], st.meta['fixed_coordinates'])
    damp = P.PhotoSurface(st, st.meta['coord_names'], st.meta['fixed_coordinates'], damp_dihedral=True)
    R0 = plain.minimize()
    rng = np.random.default_rng(1)
    # same minimum, same forces near it (the damping factor is 1 with zero slope where the dihedral term is 0)
    R = R0 + 0.002 * rng.standard_normal(R0.shape)
    assert np.abs(plain.solve(R)['F'] - damp.solve(R)['F']).max() < 2e-2
    # batched and single-geometry restraint energies agree for the damped kind
    Rb = R0[None] + 0.02 * rng.standard_normal((6, 5, 3))
    E, _ = damp.energies_forces_batch(Rb)
    assert abs(E[2] - damp.solve(Rb[2])['E'][0]) < 1e-10
    # near-linear C-O1-O2 with O2 pushed out of plane: plain dihedral term is ill-conditioned, damped one is small
    Rl = R0.copy()
    b = (R0[1] - R0[0]) / np.linalg.norm(R0[1] - R0[0])
    Rl[2] = R0[1] + 3.0 * b + np.array([0.0, 0.0, 0.01])
    Ud = float(P._restraint_batch(torch.tensor(Rl[None]), damp.surface.terms)
               - P._restraint_batch(torch.tensor(Rl[None]), [t for t in damp.surface.terms if t[0] != 'dihedral_damped']))
    Up = float(P._restraint_batch(torch.tensor(Rl[None]), plain.surface.terms)
               - P._restraint_batch(torch.tensor(Rl[None]), [t for t in plain.surface.terms if t[0] != 'dihedral']))
    assert Ud < 1e-3 and Up > 0.5
    # fragment energies: pure CH2O rotation about its centre of mass is all rotation, no vibration, no TKER
    m = plain.m
    frag = [0, 1, 3, 4]
    rc = (m[frag, None] * R0[frag]).sum(0) / m[frag].sum()
    w = np.array([0.0, 0.0, 0.01])
    v = np.zeros((5, 3))
    v[frag] = np.cross(w, R0[frag] - rc)
    v[2] = 0.0
    tk_corr = P.fragment_recoil(R0, v, m)[0]
    e = P.fragment_energies(R0, v, m)
    kin = 0.5 * np.sum(m[:, None] * v * v) * P.AMU_A2_FS2_EV
    assert abs(e['rot'] - kin) < 1e-10 and abs(e['vib_kinetic']) < 1e-10 and abs(e['tker'] - tk_corr) < 1e-12
