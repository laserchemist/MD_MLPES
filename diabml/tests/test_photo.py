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


def test_uv_ch2_force_with_stub_and_mock_orca(tmp_path, monkeypatch):
    """uv_ch2_force: frames from a rerun trajectory, finite differences of mock ORCA energies (exact gradient known)
    and of the restrained stub surface (restraint forces only for CH2, the learned r_CO force for r_CO)."""
    pytest = __import__('pytest')
    pytest.importorskip('ase')
    import json
    from pathlib import Path
    from diabml.geometry import ch2oo_positions9
    from diabml.workflow import uv_ch2_force as F
    from diabml.workflow.uv_fc_check import HARTREE_EV
    st = _Stub()
    ps = P.PhotoSurface(st, st.meta['coord_names'], st.meta['fixed_coordinates'])
    R0 = ps.minimize()
    R0 = R0 + np.array([[0, 0, 0], [0, 0, 0], [0.1, 0.05, 0], [0.02, 0.01, 0], [-0.01, 0.02, 0]])  # off the minimum
    dc = {'dt_fs': 0.2, 't_max_fs': 20.0, 'r_diss': 4.0, 'decoherence': 0.1, 'record_every': 5,
          'reverse_frustrated': False}
    fr, o = F.rerun_frames(ps, R0, np.zeros((5, 3)), 1, 7, dc, [0.0, 5.0, 10.0, 50.0], 3.0)
    assert np.allclose([f['t'] for f in fr], [0.0, 5.0, 10.0]) and o['outcome'] == 'bound'
    assert np.allclose(fr[0]['R'], R0)
    for f in fr:
        f['id'] = 'x'
    data = Path(__file__).parent / 'data'
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    spec = {'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs', 'wfnsym': "A'",
            'max_cycle': 100}
    opts = {'nel': 8, 'norb': 6, 'basis': 'cc-pVDZ', 'nroots_oop': 4, 'h_bond': 0.01, 'h_angle': 1.0, 'h_oop': 5.0,
            'out_of_plane': True, 'level': 'qd', 'maxcore': 1000, 'keywords': '', 'jobs': 3, 'timeout_s': 60}
    import os
    os.chmod(data / 'mock_orca.py', 0o755)
    rows, recs = F.run_force_test(ps, fr, tmp_path / 'wd', (data / 'mock_orca.py').resolve(), spec, opts,
                                  log=lambda *a: None)
    assert len(recs) == 3 and len(rows) == 12
    # the mock: E = -100 + 0.01 sum(x^2) Eh (+0.1 Eh per root) in the input frame (ch2oo_positions9)
    r = recs[1]
    X = np.array(r['X'])
    from diabml.geometry import NINE
    def e(Y):
        return 0.01 * np.sum(ch2oo_positions9(Y[None])[0] ** 2) * HARTREE_EV
    for n in F.IN_PLANE:
        j = NINE.index(n)
        h, hr = F._step(n, 1e-4, 1e-3)
        Yp, Ym = X.copy(), X.copy()
        Yp[j] += h
        Ym[j] -= h
        exact = (e(Yp) - e(Ym)) / (2 * hr)
        for s in range(4):
            assert abs(r['states'][s]['g_ab'][n] - exact) < 2e-3 * max(1, abs(exact))
        assert abs(r['states'][2]['g_ab_minus_s0'][n]) < 1e-6
    # model: CH2 gradients are restraint forces, equal on every state; r_CO carries the learned surface
    g = [r['states'][s]['g_model']['a_HCO1'] for s in range(4)]
    assert np.ptp(g) < 1e-8 and abs(g[0]) > 1e-4
    assert r['match']['aprime_roots_nosym'] == [0, 1, 2, 3]
    assert all(k > 0 for k in r['states'][1]['k_oop_model'].values()) and 'twist' in r['states'][1]['k_oop_ab']
    inp = (tmp_path / 'wd' / 'g001_r_CH1_p.inp').read_text()
    assert 'MORead' in inp and 'g001_c.gbw' in inp and 'UseSym' in inp
    assert 'UseSym' not in (tmp_path / 'wd' / 'g001_twist.inp').read_text()
    s = F.summarize(recs)
    assert s['excited']['n'] + s.get('s0', {'n': 0})['n'] + s['near_crossing_frames_skipped'] == 3
    assert s['excited']['reorg_eV']['ab_mean'] >= 0
    json.dumps(s)


def test_parse_orca_qd_table_without_irrep_column(tmp_path):
    """No-symmetry ORCA 6.1 prints the QD-NEVPT2 total energies without the irrep column."""
    from diabml.workflow import audit as AU
    t = ("---- THE CAS-SCF GRADIENT HAS CONVERGED ----\nCASSCF RESULTS\n" +
         "".join(f"ROOT   {k}:  E=    -188.{k}000000000 Eh\n" for k in range(3)) +
         "NEVPT2 Results\n" + "".join(f"  Total Energy (E0+dE)    : E  = -189.{k}00000000\n" for k in range(3)) +
         "QD-NEVPT2 Results\n QD-NEVPT2 TOTAL ENERGIES\nSTATE   ROOT MULT  Energy/a.u.   MRCI SOC BLOCK INPUT (cm**-1)\n" +
         "".join(f"   {k}:    {k}    1  -189.07548{k}    EDIAG[{k}] -41497271.730144\n" for k in range(3)) +
         "****ORCA TERMINATED NORMALLY****\n")
    (tmp_path / 'x.out').write_text(t)
    r = AU.parse_orca(tmp_path / 'x.out', 3)
    assert r['qd'] == [-189.075480, -189.075481, -189.075482]


def test_uv_twist_grid_with_mock_orca(tmp_path, monkeypatch):
    """uv_twist: grid frames, no-symmetry runs only at twist / wag of h and 2h (no in-plane displacements), the
    curvature table and its summary. The mock energy depends on the distance from the origin (O1), and the twist and
    wag rotate the H atoms about the C-O1 axis through the origin, so every curvature is exactly zero."""
    pytest = __import__('pytest')
    pytest.importorskip('ase')
    import json
    import os
    from pathlib import Path
    from diabml.workflow import uv_twist as T
    st = _Stub()
    ps = P.PhotoSurface(st, st.meta['coord_names'], st.meta['fixed_coordinates'])
    cf = {'grid_r_OO': [1.35, 2.5], 'grid_a_COO': [117.7], 'grid_r_CO': [1.27]}
    fr = T.grid_frames(cf)
    assert len(fr) == 2 and fr[0]['source'] == 'grid' and fr[0]['state'] == -1
    data = Path(__file__).parent / 'data'
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    os.chmod(data / 'mock_orca.py', 0o755)
    spec = {'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs', 'wfnsym': "A'",
            'max_cycle': 100}
    opts = {'nel': 8, 'norb': 6, 'basis': 'cc-pVDZ', 'nroots_oop': 4, 'h_bond': 0.01, 'h_angle': 1.0, 'h_oop': 5.0,
            'out_of_plane': True, 'in_plane': False, 'oop_steps': [1, 2], 'level': 'qd', 'maxcore': 1000,
            'keywords': '', 'jobs': 3, 'timeout_s': 60}
    _, recs = __import__('diabml.workflow.uv_ch2_force', fromlist=['x']).run_force_test(
        ps, fr, tmp_path / 'wd', (data / 'mock_orca.py').resolve(), spec, opts, log=lambda *a: None)
    names = sorted(p.stem for p in (tmp_path / 'wd').glob('g000_*.inp'))
    assert names == ['g000_c', 'g000_o', 'g000_twist', 'g000_twist2', 'g000_wag', 'g000_wag2']
    for rec in recs:
        rec['source'] = 'grid'
    rows = T._table(recs, [1, 2])
    assert len(rows) == 8
    for r in rows:
        for k in ('k_ab_twist', 'k_ab_twist2', 'k_ab_wag', 'k_ab_wag2'):
            assert abs(r[k]) < 1e-3, (k, r[k])
        assert r['k_model_twist'] > 1.0                       # the dynamics' restraint
    s = T.summarize(rows)
    assert s['grid']['1.2-1.5']['S1']['twist']['median'] == pytest.approx(0.0, abs=1e-3)
    json.dumps(s)
