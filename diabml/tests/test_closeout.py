"""Tests for the UV close-out packages: band moments (uv_band_close), exit-channel check (uv_exit_check), the 3-D
wavepacket (dynamics.wavepacket3d) and the 3-atom FSSH surface (dynamics.triatomic)."""
import numpy as np
import pytest
import torch

from diabml.dynamics import wavepacket3d as WP
from diabml.dynamics.photo import run_fssh
from diabml.dynamics.triatomic import TriatomicSurface, fragment_energies3, triatomic_wigner
from diabml.workflow.uv_band_close import band_moments, cbs_x3, fit_ratio
from diabml.workflow.uv_exit_check import compare


# ------------------------------------------------------------------------------------------------ toy models
class ToyMatrix(torch.nn.Module):
    """2x2 diabatic matrix in (r_OO, a_COO, r_CO): a bound S0 well and a repulsive excited state, weak coupling."""
    n_states = 2

    def matrix_t(self, X):
        X = torch.as_tensor(X, dtype=torch.float64)
        r, a, c = X[:, 0], torch.deg2rad(X[:, 1]), X[:, 2]
        h = 0.5 * 60.0 * (c - 1.27) ** 2 + 0.5 * 3.0 * (a - np.radians(118.0)) ** 2
        v0 = 2.2 * (1 - torch.exp(-2.0 * (r - 1.35))) ** 2 - 2.2 + h
        v1 = 1.5 * torch.exp(-(r - 1.35) / 0.35) + 0.3 + h
        k = 0.05 * torch.exp(-((r - 1.6) / 0.3) ** 2)
        M = torch.zeros(len(X), 2, 2, dtype=torch.float64)
        M[:, 0, 0], M[:, 1, 1], M[:, 0, 1], M[:, 1, 0] = v0, v1, k, k
        return M

    def matrix(self, X):
        with torch.no_grad():
            return self.matrix_t(torch.as_tensor(np.asarray(X, float)))


# ------------------------------------------------------------------------------------------------ DVRs, geometry
def test_sine_dvr_harmonic_levels():
    x, T = WP.sine_dvr(60, -6.0, 6.0)
    H = 0.5 * T + np.diag(0.5 * x ** 2)          # hbar = m = omega = 1: T matrix is for hbar^2/(2m) = 1
    e = np.linalg.eigvalsh(H)[:4]
    assert np.allclose(e, [0.5, 1.5, 2.5, 3.5], atol=1e-6)


def test_legendre_dvr_j2_eigenvalues():
    x, w, T, J2 = WP.legendre_dvr(12)
    assert np.allclose(T.T @ T, np.eye(12), atol=1e-10)
    e = np.sort(np.linalg.eigvalsh(J2))
    assert np.allclose(e, [j * (j + 1) for j in range(12)], atol=1e-8)


def test_ch2_pseudo_atom_and_jacobi_round_trip():
    m, d, I = WP.ch2_pseudo_atom(1.08, 120.0)
    assert m == pytest.approx(14.01565, abs=1e-4)
    assert d == pytest.approx(0.0777, abs=2e-4)
    assert 2.0 < I < 2.5
    roo, a, rco = np.array([1.35, 2.0, 3.0]), np.array([118.0, 90.0, 70.0]), np.array([1.27, 1.30, 1.22])
    R, r, c = WP.model_to_jacobi(roo, a, rco, m, d)
    roo2, a2, rco2, dco2 = WP.jacobi_to_model(R, r, c, m, d)
    assert np.allclose(roo2, roo) and np.allclose(a2, a) and np.allclose(rco2, rco)
    # C...O2 distance from the law of cosines
    assert np.allclose(dco2, np.sqrt(roo ** 2 + rco ** 2 - 2 * roo * rco * np.cos(np.radians(a))))


def test_triatomic_coordinates_match_wavepacket_mapping():
    ts = TriatomicSurface(ToyMatrix(), n_states=2)
    R = ts.geometry(1.6, 105.0, 1.31)
    assert np.allclose(ts.coords(R), [1.6, 105.0, 1.31])
    # rotate and translate: coordinates unchanged
    th = 0.7
    Rot = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    assert np.allclose(ts.coords(R @ Rot.T + 0.3), [1.6, 105.0, 1.31])


# ------------------------------------------------------------------------------------------------ wavepacket
@pytest.fixture(scope='module')
def toy_wavepacket():
    g = WP.JacobiGrid.build(R=(1.0, 6.0, 0.03), r=(1.05, 1.65, 12), n_gamma=10)
    V, info = WP.potential_on_grid(g, ToyMatrix().matrix, 2, e_cap=4.0)
    wp = WP.WavepacketModel(g, V)
    gs = g.crop_R(2.6)
    E0, phi = WP.WavepacketModel(gs, V[:len(gs.R)]).ground_state()
    phi_full = np.zeros(g.shape + (2,))
    phi_full[:len(gs.R)] = phi
    mu = np.zeros((2, 2, 2))
    mu[0, 1, 0] = mu[1, 0, 0] = 1.0                       # x-polarized, Condon
    psi, norms = WP.initial_packets(V, phi_full, mu, excited=[1])
    Eph = np.arange(1.0, 4.6, 0.02)
    out = wp.propagate(psi[0], t_max=120.0, dt=1.0, R_cap=5.0, flux_R=4.5, energies=E0 + Eph)
    return g, V, E0, psi, norms, Eph, out


def test_wavepacket_ground_state_is_lowest_and_bound(toy_wavepacket):
    g, V, E0, psi, norms, Eph, out = toy_wavepacket
    assert -2.2 < E0 < -1.9                                   # above the well bottom by the zero-point energy
    assert norms[0] == pytest.approx(1.0, abs=0.02)            # mostly S0: projection onto S1 keeps ~ all of mu phi0
    assert norms[1] == pytest.approx(0.0, abs=1e-12)


def test_wavepacket_spectrum_normalisation_and_flux(toy_wavepacket):
    g, V, E0, psi, norms, Eph, out = toy_wavepacket
    assert out['norm'][-1] < 1e-3                             # everything left through the absorbing region
    S, sig = WP.spectrum_from_autocorrelation(out['t'], out['C'], E0, Eph, window_eV=0.02)
    assert np.trapezoid(S, Eph) == pytest.approx(norms[0], rel=0.03)
    f = np.trapezoid(sig, Eph) / WP.SIGMA_PREFACTOR_CM2_EV
    Ebar = np.trapezoid(S * Eph, Eph) / np.trapezoid(S, Eph)
    assert f == pytest.approx(2 / 3 * Ebar / WP.HARTREE_EV * norms[0], rel=0.03)
    # dissociation probability = 1 where the band is (all absorbed population leaves)
    S0, _ = WP.spectrum_from_autocorrelation(out['t'], out['C'], E0, Eph, window_eV=0.0)
    prods = WP.product_distributions(g, V, out, S0, E0)
    F = sum(p['F'].sum(1) for p in prods)
    band = S0 > 0.2 * S0.max()
    P = F[band] / (2 * np.pi * WP.HBAR_EV_FS * S0[band])
    assert np.allclose(P, 1.0, atol=0.03)
    # TKER distribution: energy conservation, channel shares sum to 1
    i = int(np.argmax(S0))
    d = WP.tker_distribution(prods, E0 + Eph[i], [p['F'][i] for p in prods], np.arange(0, 40000, 50.0))
    assert sum(d['state_shares']) == pytest.approx(1.0)
    assert d['mean_tker_eV'] + d['mean_rot_eV'] + d['mean_vib_eV'] == pytest.approx(d['E_avl_eV'], abs=1e-9)
    assert 0 < d['mean_tker_eV'] < d['E_avl_eV']


# ------------------------------------------------------------------------------------------------ 3-atom FSSH
def test_triatomic_forces_and_fssh_energy_conservation():
    ts = TriatomicSurface(ToyMatrix(), n_states=2)
    R0 = ts.minimize()
    x0 = ts.coords(R0)
    assert x0[0] == pytest.approx(1.35, abs=0.01) and x0[2] == pytest.approx(1.27, abs=0.01)
    s = ts.solve(R0 + 0.01)
    h = 1e-5
    R = R0 + 0.01
    for (i, j) in [(2, 0), (0, 1)]:
        Rp, Rm = R.copy(), R.copy()
        Rp[i, j] += h
        Rm[i, j] -= h
        fd = -(ts.energy(Rp, 1) - ts.energy(Rm, 1)) / (2 * h)
        assert s['F'][1][i, j] == pytest.approx(fd, rel=1e-4, abs=1e-6)
    ens = triatomic_wigner(ts, R0, 4, np.random.default_rng(1))
    assert len(ens['freq_cm']) == 3
    o = run_fssh(ts, ens['positions'][0], ens['velocities'][0], 1, dt=0.25, t_max=200.0, r_diss=4.0,
                 rng=np.random.default_rng(0))
    assert o['outcome'] == 'dissociated'
    assert abs(o['drift_eV']) < 5e-3
    parts = fragment_energies3(ts, np.array(o['R_end']), np.array(o['v_end']), o['state'])
    assert parts['tker'] == pytest.approx(o['tker_eV'])
    assert parts['rot'] >= 0 and parts['co'] >= -1e-9


# ------------------------------------------------------------------------------------------------ band close
def test_band_moments_gaussian():
    E = np.linspace(2.0, 6.0, 4001)
    s = np.exp(-0.5 * ((E - 3.8) / 0.3) ** 2)
    m = band_moments(E, s, 2.0, 6.0)
    assert m['mean_eV'] == pytest.approx(3.8, abs=1e-6)
    assert m['sd_eV'] == pytest.approx(0.3, abs=1e-4)
    assert m['peak_minus_mean_eV'] == pytest.approx(0.0, abs=1e-3)
    assert m['mean_reduced_eV'] < m['mean_eV']                  # sigma/E weights the red side more
    w = band_moments(E, s, 3.0, 4.0)                            # a narrow window pulls the mean to its centre
    assert abs(w['mean_eV'] - 3.5) < abs(m['mean_eV'] - 3.5)


def test_fit_ratio_and_cbs():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 3))
    ratio = np.exp(0.3 + 0.2 * X[:, 0])
    f, sd = fit_ratio(X, ratio, 'linear')
    assert sd < 1e-2
    assert np.allclose(f(X), ratio, rtol=2e-2)
    fc, _ = fit_ratio(X, np.full(20, 1.4), 'constant')
    assert np.allclose(fc(X), 1.4)
    # X^-3 extrapolation: E_X = E_cbs + A / X^3 is recovered exactly
    ecbs, A = 3.70, 0.5
    assert cbs_x3(ecbs + A / 27, ecbs + A / 64) == pytest.approx(ecbs)


# ------------------------------------------------------------------------------------------------ exit check
def test_exit_check_compare_recovers_model_gradient():
    m = ToyMatrix()
    X = np.array([[1.4, 118.0, 1.27], [2.0, 90.0, 1.30], [2.5, 85.0, 1.25]])
    E, G = __import__('diabml.workflow.uv_exit_check', fromlist=['model_gradients']).model_gradients(m, X, 2)
    frames = [{'X': X[i], 'state': 1, 'r_OO': X[i, 0], 'g_ab': 2.0 * G[i], 'gap_ab': E[i] - E[i, 0], 'id': str(i),
               't': 0.0} for i in range(3)]
    s, arr = compare(m, frames, [1.2, 1.8, 3.0], n_states=2)
    b = s['bins']['1.8-3']
    assert b['n'] == 2
    assert b['active_slope_model_vs_ab'] == pytest.approx(0.5, rel=1e-6)
    assert b['gap_rmse_eV'] == pytest.approx(0.0, abs=1e-9)


def test_collect_runs_labels_from_config(tmp_path):
    from pathlib import Path
    """collect_runs reads seed and S1 twist from each run's config and averages over seeds."""
    import importlib.util
    import json
    spec = importlib.util.spec_from_file_location(
        'collect_runs', Path(__file__).resolve().parents[1] / 'examples' / 'closeout' / 'collect_runs.py')
    cr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cr)
    runs = tmp_path / 'runs'
    for seed in (0, 1):
        for k, tker in (('none', 5000.0), ('-1.5', 3600.0)):
            d = runs / f'40_sttw_k{k}_s{seed}'
            (d / 'results').mkdir(parents=True)
            twist = '' if k == 'none' else f'state_twist_near = [2.1, {k}, 3.8, 0.3]   # S0..S3\n'
            (d / 'config.toml').write_text(f'[uv]\nmodel = "../../36/models/coupfit_w0.1_seed{seed}.pt"\n\n'
                                           f'[uv_dyn]\nalign = "eavl"\nfix_energy = true\n{twist}')
            (d / 'results' / 'uv_states.json').write_text(json.dumps({'bright_state': 1}))
            w = {'n_traj': 10, 'dissociated': 9, 'tker_cm': {'mean': tker + 100 * seed},
                 'beta_by_tker': {'central_fwhm': {'beta': 1.2}}}
            (d / 'results' / 'uv_fssh.json').write_text(json.dumps(
                {'wavelengths': {'388.86': w}, 'experiment': {'tker_mean_cm': {'389': 3800.0}, 'beta': [0.93, 0.04]}}))
    (runs / '40_sttw_knone_s2').mkdir()            # unfinished run: listed as missing, not an error
    out = runs / 'collected' / 'sttw'
    res = cr.collect(runs, '40_sttw_k*_s*', out)
    assert res['missing'] == ['40_sttw_knone_s2']
    assert {(r['seed'], r['state_twist_k']) for r in res['rows']} == {(0, 'none'), (1, 'none'), (0, -1.5), (1, -1.5)}
    g = {r['state_twist_k']: r for r in res['grouped']}
    assert g['none']['tker_mean_cm'] == pytest.approx(5050.0) and g['-1.5']['tker_mean_cm_spread'] == pytest.approx(100.0)
    assert [r['state_twist_k'] for r in res['grouped']] == ['none', '-1.5']
    assert (out / '40_sttw_k-1.5_s1' / 'uv_fssh.json').exists() and res['zip'].exists()
    assert '3,800 at 389 nm' in (out / 'summary.md').read_text()
