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
