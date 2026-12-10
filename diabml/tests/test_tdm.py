"""Transition dipoles and the eigenvector test (diabml.tdm, diabml.refs.transition, diabml.workflow.uv*).

The eigenvector test is checked on a synthetic system where the answer is known: a smooth diabatic dipole matrix
mu^d(x) and smooth eigenvectors U(x) (a rotation that sweeps through an avoided crossing). The adiabatic moments
U^T mu^d U change fast near the crossing; the diabatic model, given U, only has to learn the smooth mu^d."""
import numpy as np
import pytest
import torch

from diabml import tdm as T


def _rotation(theta):
    """(N, 3, 3) rotation in the (0, 1) plane by theta, identity on state 2."""
    N = len(theta)
    U = np.zeros((N, 3, 3))
    c, s = np.cos(theta), np.sin(theta)
    U[:, 0, 0], U[:, 0, 1], U[:, 1, 0], U[:, 1, 1], U[:, 2, 2] = c, -s, s, c, 1.0
    return U


def _synthetic(N=400, seed=0, flip_signs=True):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(-1, 1, N))
    X = np.c_[x, rng.uniform(-1, 1, N)]
    theta = 0.5 * np.pi / (1 + np.exp(-X[:, 0] / 0.08))           # sharp avoided crossing at x = 0
    U = _rotation(theta)
    Md = np.zeros((N, 3, 3, 2))
    Md[:, 0, 1] = Md[:, 1, 0] = np.c_[1.0 + 0.2 * X[:, 1], 0.3 + 0.1 * X[:, 0]]
    Md[:, 0, 2] = Md[:, 2, 0] = np.c_[0.2 * np.ones(N), -0.1 * X[:, 1]]
    Md[:, 0, 0] = np.c_[1.5 + 0.1 * X[:, 0], 0.4 * np.ones(N)]
    Ma = np.einsum('nik,nijc,njl->nklc', U, Md, U)
    if flip_signs:                                                    # arbitrary CI phase per state and point
        s = rng.choice([-1.0, 1.0], size=(N, 3))
        Ma = Ma * s[:, :, None, None] * s[:, None, :, None]
    return X, U, Md, Ma


def test_sign_free_loss_ignores_state_signs():
    _, _, _, Ma = _synthetic(50, flip_signs=False)
    s = np.random.default_rng(1).choice([-1.0, 1.0], size=(50, 3))
    flipped = Ma * s[:, :, None, None] * s[:, None, :, None]
    a = T.sign_free_loss(torch.tensor(Ma), torch.tensor(flipped))
    assert float(a) < 1e-12
    b = T.sign_free_loss(torch.tensor(Ma), torch.tensor(Ma * 1.1))
    assert float(b) > 1e-4


def test_pair_errors_and_angle():
    _, _, _, Ma = _synthetic(60)
    err = T.pair_errors(Ma, -Ma)                                      # a global sign: no error at all
    assert all(v['mag_rmse_debye'] < 1e-12 for v in err.values())
    assert all(v['angle_median_deg'] is None or v['angle_median_deg'] < 1e-6 for v in err.values())
    assert np.allclose(T.angle_to_bond(np.array([[1.0, 1.0]]), np.array([[1.0, 0.0]])), 45.0)
    assert np.allclose(T.angle_to_bond(np.array([[-1.0, 0.0]]), np.array([[1.0, 0.0]])), 0.0)


def test_pair_weights_drop_degenerate_states():
    E = np.array([[0.0, 1.0, 1.05, 3.0]])
    W = T.pair_weights(E, 4, min_gap_eV=0.1)[0]
    assert W[0, 3] == 1 and W[0, 1] == 0 and W[1, 2] == 0 and W[0, 0] == 1


def test_diabatic_model_beats_direct_fit_through_a_crossing():
    X, U, Md, Ma = _synthetic(400)
    te = np.arange(0, 400, 5)
    tr = np.setdiff1d(np.arange(400), te)
    kw = dict(hidden=(32, 32), epochs=1500, lr=5e-3, diag_weight=0.1, n_states=3, seed=0)
    md, _ = T.fit_tdm('diabatic', X[tr], U[tr], Ma[tr], ['x', 'y'], **kw)
    ma, _ = T.fit_tdm('adiabatic', X[tr], None, Ma[tr], ['x', 'y'], **kw)
    ed = T.pair_errors(md.adiabatic(X[te], U[te]), Ma[te])['0-1']['mag_rmse_debye']
    ea = T.pair_errors(ma.adiabatic(X[te]), Ma[te])['0-1']['mag_rmse_debye']
    ref = T.pair_errors(np.zeros_like(Ma[te]), Ma[te])['0-1']['mag_rmse_debye']
    assert ed < 0.05 * ref                                     # the diabatic model learns the moments
    assert ed < ea                                             # and does better than the direct fit


def test_save_load_round_trip(tmp_path):
    X, U, _, Ma = _synthetic(80)
    m, _ = T.fit_tdm('diabatic', X, U, Ma, ['x', 'y'], hidden=(8,), epochs=50, n_states=3)
    p = m.save(tmp_path / 'tdm.pt')
    m2 = T.load_tdm(p)
    assert np.allclose(m.adiabatic(X[:5], U[:5]), m2.adiabatic(X[:5], U[:5]))


def test_transition_dipoles_pyscf():
    pytest.importorskip('pyscf')
    from diabml.refs.casscf import CASSpec
    from diabml.refs.transition import sa_casscf, tdm_from_mc, transition_dipoles
    atoms = [('O', [0.0, 0.0, 0.0]), ('H', [0.96, 0.0, 0.0]), ('H', [-0.24, 0.93, 0.0])]
    spec = CASSpec(ncas=4, nelecas=4, nroots=3, basis='sto-3g', symmetry=None, wfnsym=None)
    out = transition_dipoles(atoms, spec)
    D = out['tdm_au']
    assert out['converged']
    assert np.allclose(D, np.transpose(D, (1, 0, 2)))                      # symmetric
    assert np.all(np.diff(out['e_cas']) >= 0)                               # ascending
    # planar molecule: permanent dipoles lie in the plane (no symmetry here, so A'' roots give out-of-plane
    # transition moments, as they should)
    assert np.abs(D[np.arange(3), np.arange(3), 2]).max() < 1e-8
    # the diagonal is the state dipole from each state's own density
    mol, mc = sa_casscf(atoms, spec)
    e, D2 = tdm_from_mc(mol, mc)
    ncore, ncas = mc.ncore, mc.ncas
    Cc, Ca = mc.mo_coeff[:, :ncore], mc.mo_coeff[:, ncore:ncore + ncas]
    r = mol.intor('int1e_r')
    order = np.argsort(np.asarray(mc.e_states))
    dms = mc.fcisolver.states_make_rdm1(mc.ci, ncas, mc.nelecas)
    for k, i in enumerate(order):
        dm = 2 * Cc @ Cc.T + Ca @ dms[i] @ Ca.T
        mu = -np.einsum('xij,ji->x', r, dm) + mol.atom_charges() @ mol.atom_coords()
        assert np.allclose(D2[k, k], mu, atol=1e-6)
    assert out['osc'][0] == 0 and np.all(out['osc'] >= 0)


def test_uv_active_template_and_weights(tmp_path):
    import tomllib
    from diabml.workflow import config as C
    from diabml.workflow.uv_parallel import prepare_al_run
    d = tomllib.loads(C.TEMPLATES['uv_active'])
    assert d['active']['enabled'] and d['active']['bounds']['r_OO'] == [1.22, 2.3]
    er = tmp_path / 'energy'
    (er / 'data').mkdir(parents=True)
    cfg = prepare_al_run(er, tmp_path / 'al', bright=2, threads=3, jobs=3, engine='pyscf')
    d = tomllib.loads(cfg.read_text())
    assert d['active']['state_weights'] == [0.25, 0.5, 1.0, 0.5]
    assert d['run']['threads'] == 3 and d['compute']['engine'] == 'pyscf' and d['compute']['jobs'] == 3
    assert d['refs']['file'] == '../energy/data/refs.npz'
    assert 'uv' in C.DEFAULTS and C.DEFAULTS['uv']['model'] == 'production.pt'


def test_tdm_splits():
    from diabml.workflow.config import DEFAULTS
    from diabml.workflow.uv import summarise_splits, tdm_split
    rng = np.random.default_rng(0)
    X = np.c_[rng.uniform(1.2, 3.0, 200), rng.uniform(100, 135, 200)]
    gaps = np.c_[np.zeros(200), rng.uniform(0.0, 2.0, 200), np.full(200, 3.0), np.full(200, 5.0)]
    E = np.cumsum(gaps, 1)
    uc = dict(DEFAULTS['uv'])
    tr, te, desc = tdm_split('gap', X, E, ['r_OO', 'a_COO'], uc)
    g = np.diff(E, axis=1).min(1)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 200
    assert g[te].min() >= uc['min_gap_eV'] and g[te].max() <= np.sort(g[g >= uc['min_gap_eV']])[len(te) - 1] + 1e-12
    tr, te, _ = tdm_split('r_OO', X, E, ['r_OO', 'a_COO'], uc)
    assert (X[tr, 0] <= uc['split_r_OO']).all() and (X[te, 0] > uc['split_r_OO']).all()
    assert tdm_split('r_OO', X, E, ['a_COO', 'r_CO'], uc) is None
    row = {'seed': 0, 'info': {}, 'errors': {'0-1': {'mag_rmse_debye': 0.2}}}
    res = {'seeds': {'diabatic': [row], 'adiabatic': [row]},
           'splits': {'gap': {'diabatic': [row], 'adiabatic': [row]}}}
    s = summarise_splits(res)
    assert s['gap']['0-1'] == {'diabatic': 0.2, 'adiabatic': 0.2} and 'random' in s
