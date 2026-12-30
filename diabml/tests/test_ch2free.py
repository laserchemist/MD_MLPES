"""Tests for work package 4 (diabml/workflow/ch2_free.py): lifting 3-D data to 5-D, the CH2 asymptote correction,
CH2 sampling and farthest-point selection, and a 5-D model on the restrained photodissociation surface."""
import json

import numpy as np
import pytest
import torch

from diabml.frames import AsymptoteTable
from diabml.refset import RefSet
from diabml.workflow import ch2_free as P
from diabml.workflow import ch2oo as W


def _ref3(n=12, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(1.2, 3.0, n), rng.uniform(100, 130, n), rng.uniform(1.2, 1.35, n)])
    return RefSet('toy', X, rng.normal(size=(n, 4)), ['r_OO', 'a_COO', 'r_CO'],
                  extra={'al_round': np.zeros(n, int)}, meta={'fixed': {'r_CH': 1.08, 'a_HCO': 120.0},
                                                             'grid_axes': ['r_OO', 'a_COO', 'r_CO']})


def test_lift_refset_adds_fixed_columns_in_axes_order():
    r = _ref3()
    L = P.lift_refset(r)
    assert L.coord_names == W.AXES
    assert np.allclose(L.coords[:, :3], r.coords)
    assert np.allclose(L.coords[:, 3], 1.08) and np.allclose(L.coords[:, 4], 120.0)
    assert L.meta['fixed'] == {} and L.meta['grid_axes'] == W.AXES
    assert np.array_equal(L.energies, r.energies)


def test_lift_npz_and_library(tmp_path):
    r = _ref3()
    np.savez(tmp_path / 'tdm.npz', coords=r.coords, coord_names=np.array(r.coord_names),
             fixed=np.array("{'r_CH': 1.08, 'a_HCO': 120.0}"), osc=np.ones(len(r)))
    P.lift_npz(tmp_path / 'tdm.npz', tmp_path / 'tdm5.npz', r.coord_names, r.meta['fixed'])
    z = np.load(tmp_path / 'tdm5.npz')
    assert list(z['coord_names']) == W.AXES and z['coords'].shape == (len(r), 5)
    assert json.loads(str(z['fixed'])) == {}
    (tmp_path / 'lib.json').write_text(json.dumps({'coord_names': r.coord_names, 'points': [
        {'coords': list(map(float, x)), 'gbw': f'p{i}.gbw'} for i, x in enumerate(r.coords)]}))
    P.lift_orca_library(tmp_path / 'lib.json', tmp_path / 'lib5.json', r.meta['fixed'])
    d = json.loads((tmp_path / 'lib5.json').read_text())
    assert d['coord_names'] == W.AXES and d['points'][3]['gbw'] == 'p3.gbw' and len(d['points'][3]['coords']) == 5


def _far_ref(quad_true):
    """5-D far points at r_OO = 8 with energies table(r_CO) + a known quadratic in (r_CH, a_HCO, r_CO)."""
    rows = []
    for rco in (1.2, 1.272, 1.35, 1.45):
        for rch in (1.00, 1.04, 1.08, 1.12, 1.17):
            for a in (108.0, 114.0, 120.0, 126.0, 132.0):
                rows.append([8.0, 117.7, rco, rch, a])
    X = np.array(rows)
    u, w, v = (X[:, 3] - 1.08) / 0.05, (X[:, 4] - 120.0) / 5.0, (X[:, 2] - 1.272) / 0.05
    table = 2.0 * (X[:, 2] - 1.21) ** 2
    E = np.stack([table + quad_true(u, w, v) + k * 0.01 for k in range(4)], 1)
    return RefSet('far', X, E, list(W.AXES)), np.ones(len(X), bool)


def test_asymptote_quad_recovers_quadratic_and_vanishes_at_reference():
    qt = lambda u, w, v: 0.08 * u ** 2 + 0.03 * w ** 2 + 0.01 * u * w - 0.02 * u + 0.005 * u * v
    ref, far = _far_ref(qt)
    asy = W.asymptote_table(ref, dE_ion=7.0)
    assert asy.quad is not None and asy.quad['info']['kind'] == 'least squares'
    assert max(asy.quad['info']['rms_residual_meV']) < 1e-3
    assert min(asy.quad['info']['min_curvature']) > 0
    X = ref.coords
    pred = asy(X)[:, :4]
    assert np.allclose(pred, ref.energies, atol=1e-6)
    at = np.isclose(X[:, 3], 1.08) & np.isclose(X[:, 4], 120.0)          # reference CH2: table only
    asy2 = AsymptoteTable.from_spec(asy.spec())
    assert np.allclose(asy2(X), asy(X))
    q = dict(asy.quad); asy.quad = None
    assert np.allclose(asy(X[at]), asy2(X[at]), atol=1e-10)
    asy.quad = q
    t = torch.tensor(X[:7], requires_grad=True)                           # torch path, differentiable
    y = asy2(t)
    assert np.allclose(y.detach().numpy(), asy2(X[:7]))
    y.sum().backward()
    assert torch.isfinite(t.grad).all()


def test_asymptote_fallback_when_far_points_do_not_vary_ch2():
    r = P.lift_refset(_ref3(30))
    r.coords[:6, 0] = r.coords[:, 0].max() + 1.0                           # six far points, reference CH2
    asy = W.asymptote_table(r, dE_ion=7.0)
    assert asy.quad['info']['kind'].startswith('fallback')
    x0 = r.coords[:1].copy(); x1 = x0.copy(); x1[0, 3] += 0.1
    d = asy(x1)[0, :4] - asy(x0)[0, :4]
    assert np.allclose(d, 30.0 * 0.1 ** 2)                                 # k d^2 of the restraints


def test_ch2_center_and_draws_stay_in_box():
    c = P.ch2_center([1.3, 2.3, 4.0], {'r_CH': 1.105, 'a_HCO': 122.0})
    assert np.allclose(c[0], [1.08, 120.0]) and np.allclose(c[2], [1.105, 122.0])
    assert 1.08 < c[1, 0] < 1.105
    from diabml.workflow.config import DEFAULTS
    cf = DEFAULTS['ch2_free']
    S = np.array([[1.35, 117.7, 1.27], [2.5, 90.0, 1.3]])
    D = P.draw_ch2(S, cf, np.random.default_rng(1))
    assert D.shape == (2 * cf['n_draw'], 5)
    assert np.all(D[:, 3] >= cf['r_CH_box'][0]) and np.all(D[:, 3] <= cf['r_CH_box'][1])
    assert np.all(D[:, 4] >= cf['a_HCO_box'][0]) and np.all(D[:, 4] <= cf['a_HCO_box'][1])
    assert np.allclose(D[:cf['n_draw'], :3], S[0])


def test_farthest_points_respects_min_distance_and_existing():
    rng = np.random.default_rng(0)
    C = rng.uniform(0, 10, (400, 2))
    E = np.array([[5.0, 5.0]])
    idx = P.farthest_points(C, E, np.ones(2), 50, 1.0)
    Z = C[idx]
    assert len(idx) == 50
    assert np.min(np.linalg.norm(Z - E, axis=1)) >= 1.0
    D = np.linalg.norm(Z[:, None] - Z[None], axis=-1) + np.eye(len(Z)) * 99
    assert D.min() >= 1.0
    few = P.farthest_points(C, E, np.ones(2), 10_000, 3.0)                  # stops on min_distance
    assert len(few) < 50


def test_asymptote_block_skips_existing_points():
    X = np.array([[8.0, 117.7, 1.272, 1.08, 120.0], [8.0, 100.0, 1.35, 1.08, 120.0], [1.35, 117.7, 1.27, 1.08, 120.0]])
    base = RefSet('b', X, np.zeros((3, 4)), list(W.AXES))
    cf = {'asym_r_CH': [1.04, 1.08], 'asym_a_HCO': [120.0, 126.0], 'asym_a_COO': 117.7}
    B = P.asymptote_block(base, cf)
    assert len(B) == 2 * 4 - 1                                             # (1.272, 1.08, 120) exists already
    assert np.allclose(B[:, 0], 8.0)


def test_photo_surface_with_5d_model_frees_symmetric_ch2():
    """A CDNN on five coordinates drives the symmetric CH2: the restraints keep only the bond/angle differences."""
    from diabml.dynamics.photo import PhotoSurface
    from diabml.models import CDNN
    torch.manual_seed(0)
    m = CDNN(5, 4, n_matrix=5, hidden=(8,),
             scaler=(np.array([1.6, 115.0, 1.3, 1.08, 120.0]), np.array([0.3, 10.0, 0.05, 0.03, 5.0])))
    ps = PhotoSurface(m, W.AXES, {}, n_states=4)
    kinds = sorted({t[0] for t in ps.surface.terms})
    assert 'bond_diff' in kinds and 'angle_diff' in kinds
    assert not any(t[0] == 'bond' and set(t[1]) & {3, 4} for t in ps.surface.terms)  # no C-H bond restraint
    R = ps.atoms0.positions.copy()
    s = ps.solve(R)
    assert s['F'].shape[1:] == (5, 3) and np.all(np.isfinite(s['F']))


def test_tdm_ignores_coordinates_constant_in_its_data():
    """Transition dipoles fitted on lifted data (r_CH, a_HCO constant) must not blow up when the CH2 moves."""
    from diabml.tdm import AdiabaticTDM
    X = np.column_stack([np.linspace(1.2, 2.0, 20), np.full(20, 117.7), np.full(20, 1.27), np.full(20, 1.08),
                         np.full(20, 120.0)])
    m = AdiabaticTDM(list(W.AXES), 2, (8,), mean=X.mean(0), std=X.std(0) + 1e-12, seed=0)
    a = m.basis_matrix(X[:3]).detach().numpy()
    Y = X[:3].copy(); Y[:, 3] += 0.1; Y[:, 4] -= 8.0
    b = m.basis_matrix(Y).detach().numpy()
    assert np.allclose(a, b) and np.all(np.abs(b) < 1e3)
    Z = X[:3].copy(); Z[:, 0] += 0.2                                       # a varying coordinate still matters
    assert not np.allclose(m.basis_matrix(Z).detach().numpy(), a)


def test_wigner_max_cm_leaves_high_modes_at_rest():
    """max_cm keeps modes above the cutoff (e.g. a 5-D model's C-H stretch) out of the zero-point sampling."""
    from diabml.dynamics.photo import PhotoSurface, wigner_ensemble
    from diabml.models import CDNN
    torch.manual_seed(0)
    m = CDNN(5, 4, n_matrix=5, hidden=(8,),
             scaler=(np.array([1.6, 115.0, 1.3, 1.08, 120.0]), np.array([0.3, 10.0, 0.05, 0.03, 5.0])))
    ps = PhotoSurface(m, W.AXES, {}, n_states=4)
    R0 = ps.atoms0.positions.copy()
    full = wigner_ensemble(ps, R0, 4, np.random.default_rng(0), modes='all')
    cut = wigner_ensemble(ps, R0, 4, np.random.default_rng(0), modes='all', max_cm=2000.0)
    assert all(v < 2000.0 for v in cut['sampled_cm'])
    assert len(cut['sampled_cm']) < len(full['sampled_cm']) and cut['zpe_eV'] < full['zpe_eV']


def _twist_wag(R, t=0.0, w=0.0):
    """R with the two H atoms rotated about the C-O1 axis by t + w (H1) and t - w (H2) radians."""
    R = np.array(R, float)
    ax = (R[1] - R[0]) / np.linalg.norm(R[1] - R[0])
    for h, ang in ((3, t + w), (4, t - w)):
        v = R[h] - R[0]
        R[h] = R[0] + (v * np.cos(ang) + np.cross(ax, v) * np.sin(ang) + ax * (ax @ v) * (1 - np.cos(ang)))
    return R


def test_twist_and_wag_restraint_curvatures():
    """twist_k / wag_k set the out-of-plane CH2 curvatures; equal to 2 k_dihedral they reproduce the old terms."""
    from diabml.dynamics.ch2oo import ch2oo_atoms, reduced_restraints, RestrainedSurface
    R0 = ch2oo_atoms().positions
    Rt = lambda R: torch.tensor(R, dtype=torch.float64)

    def curv(surf, **kw):
        h = 0.02
        e = [float(surf.restraint_energy(Rt(_twist_wag(R0, **{k: v * s * h for k, v in kw.items()})))) for s in (-1, 0, 1)]
        return (e[0] + e[2] - 2 * e[1]) / h ** 2

    for damp in (False, True):
        old = RestrainedSurface(_Dummy(), reduced_restraints(_Dummy(), R0, damp_dihedral=damp).terms)
        same = RestrainedSurface(_Dummy(), reduced_restraints(_Dummy(), R0, damp_dihedral=damp, twist_k=2.0, wag_k=2.0).terms)
        R = _twist_wag(R0, t=0.3, w=-0.2)
        assert np.isclose(float(old.restraint_energy(Rt(R))), float(same.restraint_energy(Rt(R))))
        new = RestrainedSurface(_Dummy(), reduced_restraints(_Dummy(), R0, damp_dihedral=damp, twist_k=0.5, wag_k=6.0).terms)
        assert np.isclose(curv(new, t=1), 0.5, rtol=0.02) and np.isclose(curv(new, w=1), 6.0, rtol=0.02)
        free = RestrainedSurface(_Dummy(), reduced_restraints(_Dummy(), R0, damp_dihedral=damp, twist_k=0.0).terms)
        assert abs(float(free.restraint_energy(Rt(_twist_wag(R0, t=1.0))))) < 1e-10     # free CH2 rotation
        from diabml.dynamics.photo import _restraint_batch
        P = Rt(np.stack([R, _twist_wag(R0, t=-0.4, w=0.1)]))
        assert np.allclose(_restraint_batch(P, new.terms).numpy(), [float(new.restraint_energy(p)) for p in P])


class _Dummy:
    n_states = 1


class _Harmonic5:
    """A 2x2 diagonal 'matrix' harmonic in the five CH2OO coordinates (eV; A and degrees), for sampling tests."""
    n_states = 2
    x0 = torch.tensor([1.35, 117.7, 1.27, 1.08, 120.0], dtype=torch.float64)
    k = torch.tensor([30.0, 0.003, 50.0, 30.0, 0.002], dtype=torch.float64)

    def matrix_t(self, X):
        X = torch.as_tensor(X, dtype=torch.float64).reshape(-1, 5)
        e = 0.5 * (self.k * (X - self.x0) ** 2).sum(-1)
        return torch.diag_embed(torch.stack([e, e + 3.0], -1))

    def matrix(self, X):
        X = torch.as_tensor(X, dtype=torch.float64)
        return self.matrix_t(X)[0] if X.ndim == 1 else self.matrix_t(X)


def test_wigner_out_of_plane_modes_start_non_planar():
    from diabml.dynamics.photo import PhotoSurface, wigner_ensemble
    from diabml.models import CDNN
    ps = PhotoSurface(_Harmonic5(), W.AXES, {}, n_states=2, twist_k=1.0, wag_k=4.0)
    R0 = ps.minimize()
    flat = wigner_ensemble(ps, R0, 6, np.random.default_rng(0))
    ens = wigner_ensemble(ps, R0, 6, np.random.default_rng(0), out_of_plane=True)
    extra = sorted(set(np.round(ens['sampled_cm'], 3)) - set(np.round(flat['sampled_cm'], 3)))
    oop = {round(float(v), 3): f for v, f in zip(ens['freq_cm'], ens['out_of_plane_fraction'])}
    assert len(extra) == 2 and all(oop[v] > 0.5 for v in extra)         # the twist and the wag
    assert np.abs(ens['positions'][:, 3:, 2] - flat['positions'][:, 3:, 2]).max() > 1e-3


def test_state_twist_curvature_and_energy_conservation():
    """State-specific twist: the added curvature along the twist is k_state - k_restraint (none along the wag), it
    switches off with r_OO, and surface hopping on it conserves energy."""
    from diabml.dynamics.photo import PhotoSurface, run_fssh
    spec = {'near': [2.0, -1.5], 'far': [0.0, 0.0], 'switch_A': 2.0, 'width_A': 0.15}
    ps = PhotoSurface(_Harmonic5(), W.AXES, {}, n_states=2, twist_k=2.0, state_twist=spec, damp_dihedral=True)
    R0 = ps.minimize()
    h = 0.02

    def curv(state, **kw):
        e = [ps.solve(_twist_wag(R0, **{k: v * s * h for k, v in kw.items()}), couplings=False)['E'][state]
             for s in (-1, 0, 1)]
        return (e[0] + e[2] - 2 * e[1]) / h ** 2

    assert np.isclose(curv(0, t=1), 2.0, rtol=0.03)               # S0: the restraint (2.0) unchanged
    assert np.isclose(curv(1, t=1), -1.5, rtol=0.05, atol=0.05)   # S1: -1.5
    assert np.isclose(curv(1, w=1), curv(0, w=1), rtol=0.02)      # wag the same on both
    R = _twist_wag(R0, t=0.1)
    s = ps.solve(R)
    eps = 1e-5
    for a, c in ((3, 2), (4, 2), (2, 0)):                         # forces = -dE/dR, state 1
        Rp, Rm = R.copy(), R.copy()
        Rp[a, c] += eps
        Rm[a, c] -= eps
        fd = -(ps.solve(Rp, couplings=False)['E'][1] - ps.solve(Rm, couplings=False)['E'][1]) / (2 * eps)
        assert np.isclose(s['F'][1][a, c], fd, rtol=1e-4, atol=1e-6)
    out = run_fssh(ps, _twist_wag(R0, t=0.05), np.zeros((5, 3)), 1, dt=0.1, t_max=40.0,
                   rng=np.random.default_rng(1))
    assert abs(out['drift_eV']) < 2e-3
