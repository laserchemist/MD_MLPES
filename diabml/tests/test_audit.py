"""Audit stage: ORCA input/output handling (a real ORCA 6.1 output) and the classification, with a mock ORCA."""
import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

from diabml import RefSet
from diabml.workflow import audit as AU
from diabml.workflow import ch2oo as W

DATA = Path(__file__).parent / 'data'
H = 27.211386245988


def test_parse_real_orca_output():
    r = AU.parse_orca(DATA / 'orca_ch2oo_eq_qdnevpt2.out')
    assert np.allclose(r['casscf'], [-188.6497941349, -188.4922118705, -188.3729493155, -188.2773206549])
    assert np.allclose(r['sc'], [-189.082586472, -188.940269560, -188.814694562, -188.701858914], atol=1e-8)
    assert np.allclose(r['qd'], [-189.083004, -188.939858, -188.814730, -188.701818])
    # ORCA can abort in the QD-NEVPT2 property step after printing the energies: the energies are still used
    t = (DATA / 'orca_ch2oo_eq_qdnevpt2.out').read_text()
    cut = t[:t.index('QD-NEVPT2 UV, CD spectra')] + 'ORCA finished by error termination in CASSCF\n'
    (Path(os.environ.get('TMPDIR', '/tmp')) / 'cut.out').write_text(cut)
    r2 = AU.parse_orca(Path(os.environ.get('TMPDIR', '/tmp')) / 'cut.out')
    assert r2 is not None and np.allclose(r2['qd'], r['qd']) and not r2['terminated_normally']
    inp = AU.orca_input([('C', (0, 0, 0)), ('O', (1.3, 0, 0))], {'basis': 'cc-pvdz', 'ncas': 6, 'nelecas': 8,
                        'nroots': 4, 'symmetry': 'Cs', 'wfnsym': "A'"}, moread='/x/p0001.gbw')
    assert 'MORead' in inp and '%moinp "/x/p0001.gbw"' in inp and 'QD_VanVleck' in inp and 'irrep  0' in inp
    assert 'NoFrozenCore' in inp


def test_audit_stage_with_mock_orca(tmp_path, monkeypatch):
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='casscf')
    ref.extra['E_casscf_eV'] = ref.energies.copy()
    ref.extra['E_nevpt2_eV'] = ref.energies.copy()
    run_dir = tmp_path / 'a'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    Ec = z + ref.energies / H
    table = {f'p{i:04d}': Ec[i].tolist() for i in range(len(ref))}
    table['p0005'] = (Ec[5] - 0.01).tolist()           # ORCA lower: ours on a higher solution
    table['p0007'] = (Ec[7] + 0.02).tolist()           # ORCA higher on the first try ...
    table['p0007_r1'] = Ec[7].tolist()                 # ... and the same solution from a neighbour's orbitals
    table['p0009'] = 'fail'
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'table.json'))
    W.main(['audit', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '4'])
    a = np.load(run_dir / 'results' / 'audit.npz')
    st = a['status']
    assert st[5] == 'ours higher' and st[7] == 'same' and st[9] == 'failed' and st[0] == 'same'
    assert int(a['attempt'][7]) == 1
    assert np.sum(st == 'same') == len(ref) - 2
    assert (run_dir / 'audit.html').exists() and 'Points on a higher solution (1)' in (run_dir / 'audit.html').read_text()
    W.main(['report', str(run_dir)])
    assert 'audit.html' in (run_dir / 'report.html').read_text()


def test_repair_after_audit(tmp_path, monkeypatch):
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2',
                    method='SA4-CASSCF(8,6)/6-31g* + SC-NEVPT2')
    N = len(ref)
    ref.extra['E_casscf_eV'] = ref.energies.copy()
    ref.extra['E_nevpt2_eV'] = ref.energies.copy()
    ref.extra['q_O_terminal'] = np.full((N, 4), -0.3)
    ref.extra['casci_mismatch_hartree'] = np.zeros(N)
    run_dir = tmp_path / 'r'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    np.savez(run_dir / 'data' / 'nacs.npz', idx=np.array([3, 5, 8]), tau=np.ones((3, 2)), pairs=np.array([[0, 1], [1, 2]]),
             r=ref.coords[[3, 5, 8], 0])
    np.savez(run_dir / 'data' / 'orbitals.npz', coords=ref.coords[[3, 5, 8]], mo=np.zeros((3, 2, 2)),
             ref_irr=np.array('null'))
    Ec = z + ref.energies / H
    table = {f'p{i:04d}': Ec[i].tolist() for i in range(N)}
    table['p0005'] = (Ec[5] - 0.01).tolist()           # ours on a higher solution, by 10 mEh
    table['p0009'] = 'fail'
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'table.json'))
    W.main(['audit', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '4', ])
    W.main(['repair', str(run_dir)])
    sc = RefSet.load(run_dir / 'data' / 'repaired' / 'nevpt2' / 'refs.npz')
    qd = RefSet.load(run_dir / 'data' / 'repaired' / 'qd_nevpt2' / 'refs.npz')
    # the repaired point moved down by 10 mEh at both levels; the others are untouched
    assert np.allclose(sc.energies[5], ref.energies[5] - 0.01 * H, atol=1e-6)
    assert np.allclose(np.delete(sc.energies, 5, 0), np.delete(ref.energies, 5, 0))
    assert sc.extra['audit'][5] == 1 and sc.extra['audit'][9] == 3 and sc.extra['from_orca'].sum() == 1
    assert np.isnan(sc.extra['q_O_terminal'][5]).all() and np.isfinite(sc.extra['q_O_terminal'][4]).all()
    assert np.isfinite(sc.energies[9]).all()                           # unverified, kept
    assert np.isnan(qd.energies[9]).all() and qd.meta['energy_level'] == 'qd_nevpt2'
    assert 'qd_nevpt2' in qd.meta['zero_hartree'] and 'QD-NEVPT2' in qd.meta['method']
    # mock QD: S0 is 0.1 mEh below SC, the other states equal (up to the zero shift)
    d = (qd.energies - np.sort(sc.energies, 1)) / H - (qd.meta['zero_hartree']['nevpt2'] - qd.meta['zero_hartree']['qd_nevpt2'])
    ok = np.isfinite(d).all(1)
    assert np.allclose(d[ok][:, 0], -1e-4, atol=1e-6) and np.allclose(d[ok][:, 1:], 0, atol=1e-6)
    # couplings and orbitals at the repaired geometry are gone, in both folders
    for name in ('nevpt2', 'qd_nevpt2'):
        zn = np.load(run_dir / 'data' / 'repaired' / name / 'nacs.npz')
        assert list(zn['idx']) == [3, 8] and zn['tau'].shape == (2, 2) and zn['pairs'].shape == (2, 2)
        zo = np.load(run_dir / 'data' / 'repaired' / name / 'orbitals.npz')
        assert len(zo['coords']) == 2
    lib = json.loads((run_dir / 'data' / 'repaired' / 'nevpt2' / 'orca_orbitals.json').read_text())['points']
    assert len(lib) == N - 1 and all(q['gbw'].endswith('.gbw') for q in lib)          # every point but the failed one
    info = json.loads((run_dir / 'results' / 'repair.json').read_text())
    assert info['n_repaired'] == 1 and info['counts']['failed'] == 1
    assert (run_dir / 'figures' / 'R1_repair.png').exists()
    # a run made from the repaired set with init --refs
    new = tmp_path / 'r_sc'
    W.main(['init', str(new), '--template', 'explore', '--refs', '../r/data/repaired/nevpt2/refs.npz'])
    assert 'file = "../r/data/repaired/nevpt2/refs.npz"' in (new / 'config.toml').read_text()
    # charges missing at a point: no restraint there, and q_ion from the points that have them
    t, m = W.charge_targets(sc, np.arange(N), -0.6, 0.0)
    assert not m[5].any() and np.isfinite(t).all()


def test_compute_with_orca_keeps_the_lowest_solution(tmp_path, monkeypatch):
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    N = len(ref)
    ref.extra['E_casscf_eV'] = ref.energies.copy()
    ref.extra['E_nevpt2_eV'] = ref.energies.copy()
    src = tmp_path / 'base'
    src.mkdir()
    ref.save(src / 'refs.npz')
    from diabml.workflow import orca_compute as OC
    gb = []
    for i in range(3):
        (src / f'g{i}.gbw').write_text('mock')
        gb.append(str(src / f'g{i}.gbw'))
    OC.save_library(src / 'orca_orbitals.json', ref.coord_names, ref.coords[:3], gb)
    run_dir = tmp_path / 'r'
    W.main(['init', str(run_dir), '--template', 'explore', '--refs', str(src / 'refs.npz')])
    assert 'engine = "orca"' in (run_dir / 'config.toml').read_text()
    W.main(['refs', str(run_dir)])
    assert (run_dir / 'data' / 'orca_orbitals_base.json').exists()
    X = ref.coords[[4, 6]] + 0.01
    E = ref.energies[[4, 6]]
    np.savez(run_dir / 'data' / 'proposed.npz', coords=X, score=np.ones(2), mean=E, std=np.full((2, 4), 0.01),
             cand=X, cand_score=np.ones(2), round=1)
    Eh = z + E / H
    table = {'c000_0': (Eh[0] + 0.02).tolist(),         # scratch: a higher solution
             'c000_1': Eh[0].tolist(), 'c000_2': (Eh[0] + 0.001).tolist(),
             'c001_0': 'fail', 'c001_1': 'fail', 'c001_2': 'fail'}
    (tmp_path / 'table.json').write_text(json.dumps(table))
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'table.json'))
    monkeypatch.setenv('ORCA_PATH', str(DATA / 'mock_orca.py'))
    W.main(['compute', str(run_dir)])
    new = RefSet.load(run_dir / 'data' / 'new_refs.npz')
    assert np.allclose(new.energies[0], E[0], atol=1e-6)                   # the lowest of three attempts
    assert np.isnan(new.energies[1]).all() and not new.extra['converged'][1]
    assert new.extra['from_orca'][0] and np.isnan(new.extra['q_O_terminal'][0]).all()
    st = json.loads((run_dir / 'results' / 'active.json').read_text())['compute']
    assert st['engine'] == 'orca' and st['points_with_several_solutions'] == 1 and st['orca_runs'] == 6
    W.main(['merge', str(run_dir)])
    merged = RefSet.load(run_dir / 'data' / 'refs.npz')
    assert len(merged) == N + 2
    lib = json.loads((run_dir / 'data' / 'orca_orbitals.json').read_text())['points']
    assert len(lib) == 4 and lib[-1]['gbw'].endswith('c000_1.gbw')


def test_fill_grid_skips_points_near_the_data(tmp_path):
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z}, energy_level='casscf')
    src = tmp_path / 'base'
    src.mkdir()
    ref.save(src / 'refs.npz')
    run_dir = tmp_path / 'f'
    W.main(['init', str(run_dir), '--template', 'explore', '--refs', str(src / 'refs.npz')])
    r0 = float(ref.coords[0, 0]); a0 = float(ref.coords[0, 1])
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[fill]\ncommittee = false\n\n[[fill.box]]\nr_OO = [0.9, 1.0, {r0}]\na_COO = [{a0}, 200.0]\n')
    W.main(['refs', str(run_dir)])
    W.main(['fill', str(run_dir)])
    p = np.load(run_dir / 'data' / 'proposed.npz')
    X = p['coords']
    assert len(X) == 5                                                   # 6 combinations, one is an existing point
    assert not any(np.allclose(x, [r0, a0]) for x in X)
    assert (run_dir / 'results' / 'proposed.csv').exists()


def test_spanning_tree_and_roughness():
    from diabml.workflow.track import line_roughness, spanning_tree
    g = np.array([[x, y] for x in range(4) for y in range(3)], float)
    parent, depth = spanning_tree(g, 0)
    assert parent[0] == -1 and (parent[1:] >= 0).all() and depth.max() >= 3
    for k in range(1, len(g)):                                  # every edge joins grid neighbours
        assert np.sum(np.abs(g[k] - g[parent[k]])) == 1
    E = g[:, 0] ** 2 + g[:, 1]                                  # smooth (curved): third differences vanish
    r, n = line_roughness(g, E)
    assert n == 3 and np.isclose(r, 0.0)                        # 3 lines of 4 points along x; lines along y too short
    E2 = E.copy(); E2[4] += 1.0                                 # a step raises it
    assert line_roughness(g, E2)[0] > 0.5


def test_track_stage_with_mock_orca(tmp_path, monkeypatch):
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    ref.extra['E_casscf_eV'] = ref.energies.copy()
    ref.extra['E_nevpt2_eV'] = ref.energies.copy()
    run_dir = tmp_path / 't'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    X = ref.coords
    lo, hi = np.sort(np.unique(X[:, 0]))[[1, 4]]
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[track]\njump_eV = 100.0\n[track.box]\nr_OO = [{lo}, {hi}]\na_COO = [100.0, 140.0]\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['track', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    info = json.loads((run_dir / 'results' / 'track.json').read_text())
    assert info['n'] > 3 and info['n_tracked'] == info['n'] and info['n_failed'] == 0
    t = RefSet.load(run_dir / 'data' / 'tracked' / 'refs.npz')
    inb = (X[:, 0] >= lo) & (X[:, 0] <= hi) & (X[:, 1] >= 100) & (X[:, 1] <= 140)
    assert not np.allclose(t.energies[inb], ref.energies[inb])          # replaced inside the box
    assert np.allclose(t.energies[~inb], ref.energies[~inb])            # unchanged outside
    assert (run_dir / 'data' / 'tracked' / 'orca_orbitals.json').exists()
    assert (run_dir / 'figures' / 'TR1_track.png').exists()


def test_gs_grid_stage_with_mock_orca(tmp_path, monkeypatch):
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    run_dir = tmp_path / 'g'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    names = ref.coord_names
    cen = '\n'.join(f'{n} = {v}' for n, v in zip(names, [1.35, 118.0]))
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[gs_grid]\nhalf_points = 2\nbasis = "aug-cc-pVDZ"\n[gs_grid.center]\n{cen}\n'
                 '[gs_grid.step]\nr_OO = 0.03\na_COO = 3.0\n[vib]\nsource = "gs_grid"\norder = 2\npoints = 16\n'
                 'n_states = 4\ncheck_orders = [2]\ncheck_windows_eV = [0.6]\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['gs_grid', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    info = json.loads((run_dir / 'results' / 'gs_grid.json').read_text())
    assert info['n'] == 25 and info['n_done'] == 25 and info['nroots'] == 1
    g = np.load(run_dir / 'data' / 'gs_grid.npz')
    assert g['E_nevpt2_hartree'].shape == (25, 1) and np.isfinite(g['E_nevpt2_hartree']).all()
    inp = (run_dir / 'data' / 'gs_grid' / 'g0000_0.inp').read_text()      # a corner: started from a neighbour
    assert 'nroots 1' in inp and 'QDType' not in inp and 'MORead' in inp and 'aug-cc-pVDZ' in inp
    from diabml.workflow import vib_levels as VL
    run = W.Run(run_dir)
    g = VL._refs(run, run.cfg['vib'])                     # source = "gs_grid": the grid, one state, eV above its minimum
    assert len(g) == 25 and g.energies.shape == (25, 1) and np.isclose(np.nanmin(g.energies), 0.0)
    w, inf = VL._fit(run, g, 2, 0.6)
    assert inf['n_points'] == 25


def test_gs_grid_extra_coordinate(tmp_path, monkeypatch):
    """[gs_grid.extra] a_HCO: a coordinate the data hold fixed becomes a grid axis; geometries follow it."""
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': '6-31g*', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    run_dir = tmp_path / 'g4'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    from diabml.workflow.orca_compute import save_library
    (tmp_path / 'lib.gbw').write_text('mock')
    save_library(run_dir / 'data' / 'orca_orbitals.json', ref.coord_names, ref.coords[:5],
                 [str(tmp_path / 'lib.gbw')] * 5)                 # a 2-D library with a 3-D grid (as 27_gs4d)
    cen = '\n'.join(f'{n} = {v}' for n, v in zip(ref.coord_names, [1.35, 118.0]))
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[gs_grid]\nhalf_points = 1\n[gs_grid.center]\n{cen}\n[gs_grid.step]\nr_OO = 0.03\na_COO = 3.0\n'
                 '[gs_grid.extra.a_HCO]\ncenter = 120.0\nstep = 4.0\nhalf_points = 1\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['gs_grid', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    g = np.load(run_dir / 'data' / 'gs_grid.npz')
    assert list(g['coord_names']) == list(ref.coord_names) + ['a_HCO'] and len(g['coords']) == 27
    assert sorted(set(np.round(g['coords'][:, -1], 6))) == [116.0, 120.0, 124.0]
    assert 'a_HCO' not in json.loads(str(g['fixed']))
    E = g['E_nevpt2_hartree'][:, 0]
    assert np.isfinite(E).all() and np.ptp(E[g['coords'][:, -1] != 120.0]) > 0     # H positions follow a_HCO


def test_method_cut_with_mock_orca(tmp_path, monkeypatch):
    """CCSD(T) and FIC-NEVPT2 along r(O-O) cuts of a gs_grid: inputs, parsing, curvature summary."""
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    run_dir = tmp_path / 'mc'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    cen = '\n'.join(f'{n} = {v}' for n, v in zip(ref.coord_names, [1.35, 118.0]))
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[gs_grid]\nhalf_points = 2\nbasis = "aug-cc-pVDZ"\n[gs_grid.center]\n{cen}\n'
                 '[gs_grid.step]\nr_OO = 0.03\na_COO = 3.0\n[gs_grid.extra.r_CO]\ncenter = 1.272\nstep = 0.025\n'
                 'half_points = 1\n[method_cut]\na_COO = 118.0\nr_CO = [1.247, 1.272]\n'
                 'methods = ["ccsd_t", "fic_nevpt2", "qd_nevpt2"]\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['gs_grid', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    W.main(['method_cut', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    out = json.loads((run_dir / 'results' / 'method_cut.json').read_text())
    assert out['basis'] == 'aug-cc-pVDZ' and len(out['rows']) == 10           # 2 cuts x 5 r_OO values
    r = out['rows'][0]
    assert np.isfinite(r['ccsd_t']) and np.isfinite(r['fic_nevpt2']) and abs(r['T1'] - 0.015) < 1e-9
    assert abs(r['fic_casscf'] - r['casscf']) < 1e-8                         # FIC on the grid's own CASSCF
    inp = next((run_dir / 'data' / 'method_cut').glob('fic*.inp')).read_text()
    assert 'FIC_NEVPT2' in inp and 'MORead' in inp and 'aug-cc-pVDZ' in inp
    assert 'CCSD(T) aug-cc-pVDZ' in next((run_dir / 'data' / 'method_cut').glob('cc*.inp')).read_text()
    assert set(out['summary']['1.247']) >= {'casscf', 'sc_nevpt2', 'ccsd_t', 'fic_nevpt2', 'qd_nevpt2', 'sa_sc_nevpt2'}
    assert np.isfinite(r['qd_nevpt2']) and r['qd_gap_eV'] > 0
    qd = next((run_dir / 'data' / 'method_cut').glob('qd*.inp')).read_text()
    assert 'nroots 3' in qd and 'QDType' in qd and 'MORead' in qd
    assert (run_dir / 'figures' / 'MC1_method_cut.png').exists()


def test_gs_grid_ccsd_t(tmp_path, monkeypatch):
    """[gs_grid] method = "ccsd_t": RHF-CCSD(T) at every point, T1 kept; vib_levels reads E_total_hartree."""
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    run_dir = tmp_path / 'cc'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    cen = '\n'.join(f'{n} = {v}' for n, v in zip(ref.coord_names, [1.35, 118.0]))
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[gs_grid]\nhalf_points = 2\nmethod = "ccsd_t"\nbasis = "aug-cc-pVDZ"\n[gs_grid.center]\n{cen}\n'
                 '[gs_grid.step]\nr_OO = 0.03\na_COO = 3.0\n[vib]\nsource = "gs_grid"\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['gs_grid', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    g = np.load(run_dir / 'data' / 'gs_grid.npz')
    assert str(g['method']) == 'ccsd_t' and np.isfinite(g['E_total_hartree']).all() and np.allclose(g['T1'], 0.015)
    assert 'CCSD(T) aug-cc-pVDZ' in (run_dir / 'data' / 'gs_grid' / 'c0000.inp').read_text()
    info = json.loads((run_dir / 'results' / 'gs_grid.json').read_text())
    assert info['n_done'] == 25 and info['method'] == 'ccsd_t'
    from diabml.workflow import vib_levels as VL
    run = W.Run(run_dir)
    gg = VL._refs(run, run.cfg['vib'])
    assert len(gg) == 25 and np.isclose(np.nanmin(gg.energies), 0.0)
    with pytest.raises(SystemExit):                                   # method_cut needs a NEVPT2 grid
        W.main(['method_cut', str(run_dir), '--orca', str(DATA / 'mock_orca.py')])


def test_gs_grid_delta_correction(tmp_path, monkeypatch):
    """[gs_grid.delta]: a small higher-level grid on a subset of the points; its difference, fitted, corrects the
    dense grid that vib_levels and ir read."""
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    cen = '\n'.join(f'{n} = {v}' for n, v in zip(ref.coord_names, [1.35, 118.0]))
    for name, basis, step, hp in (('dz', 'aug-cc-pVDZ', (0.03, 3.0), 2), ('tz', 'aug-cc-pVTZ', (0.06, 6.0), 1)):
        d = tmp_path / name
        W.stage_init(d, 'quick')
        ref.save(d / 'data' / 'refs.npz')
        with open(d / 'config.toml', 'a') as fh:
            fh.write(f'\n[gs_grid]\nmethod = "ccsd_t"\nbasis = "{basis}"\nhalf_points = {hp}\n[gs_grid.center]\n{cen}\n'
                     f'[gs_grid.step]\nr_OO = {step[0]}\na_COO = {step[1]}\n'
                     + ('[gs_grid.delta]\nrun = "../tz"\norder = 2\n[vib]\nsource = "gs_grid"\n' if name == 'dz' else ''))
        W.main(['gs_grid', str(d), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    # make the "aug-cc-pVTZ" energies differ by a known quadratic in r_OO
    p = tmp_path / 'tz' / 'data' / 'gs_grid.npz'
    g = dict(np.load(p))
    g['E_total_hartree'] = g['E_total_hartree'] + (0.5 * 2.0 * (g['coords'][:, :1] - 1.35) ** 2) / 27.211386
    np.savez(p, **g)
    from diabml.workflow import vib_levels as VL
    from diabml.workflow.gs_grid import load_gs_grid
    run = W.Run(tmp_path / 'dz')
    corr = load_gs_grid(run, W.load_refs(run))
    run.cfg['gs_grid']['delta'] = {}
    base = load_gs_grid(run, W.load_refs(run))
    X = base.coords
    diff = corr.energies[:, 0] - base.energies[:, 0]
    want = 0.5 * 2.0 * (X[:, 0] - 1.35) ** 2
    assert np.allclose(diff - diff.mean(), want - want.mean(), atol=1e-6)    # recovered on all 25 points
    assert 'delta' in corr.meta['method'] and 'aug-cc-pVTZ' in corr.meta['method']


def test_freeze_switch_and_shell(tmp_path, monkeypatch):
    """freeze: a fixed copy of the well surface that vib_levels and ir can use; shell: CCSD(T) on batches of points
    outside the grid; shell_check: compares, changes nothing."""
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    d = tmp_path / 'w'
    W.stage_init(d, 'quick')
    ref.save(d / 'data' / 'refs.npz')
    cen = '\n'.join(f'{n} = {v}' for n, v in zip(ref.coord_names, [1.35, 118.0]))
    with open(d / 'config.toml', 'a') as fh:
        fh.write(f'\n[gs_grid]\nmethod = "ccsd_t"\nhalf_points = 2\n[gs_grid.center]\n{cen}\n'
                 '[gs_grid.step]\nr_OO = 0.03\na_COO = 3.0\n[vib]\nsource = "gs_grid"\norder = 2\n'
                 '[shell]\nn_points = 12\nbatches = 3\n[shell.box]\nr_OO = [1.2, 1.6]\na_COO = [100.0, 136.0]\n'
                 '[shell.step]\nr_OO = 0.05\na_COO = 6.0\n')
    W.main(['gs_grid', str(d), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    W.main(['freeze', str(d), '--name', 'benchmark'])
    assert (d / 'models' / 'surfaces' / 'benchmark.npz').exists()
    man = json.loads((d / 'models' / 'surfaces' / 'benchmark.json').read_text())
    assert man['data']['gs_grid.npz'] and man['order'] == 2
    with pytest.raises(SystemExit):                                         # never overwritten
        W.main(['freeze', str(d), '--name', 'benchmark'])
    from diabml.workflow.shell import design, load_frozen
    run = W.Run(d)
    dz = design(run)
    g = np.load(d / 'data' / 'gs_grid.npz')
    lo, hi = g['coords'].min(0), g['coords'].max(0)
    assert len(dz['coords']) == 12 and not np.all((dz['coords'] >= lo) & (dz['coords'] <= hi), 1).any()
    assert sorted(set(dz['batch'])) == [1, 2, 3] and (np.bincount(dz['batch'])[1:] == 4).all()
    W.main(['shell', str(d), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3', '--batch', '1'])
    s = np.load(d / 'data' / 'shell.npz')
    assert len(s['coords']) == 4 and set(s['batch'].tolist()) == {1}
    W.main(['shell', str(d), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3', '--batch', '2'])
    s = np.load(d / 'data' / 'shell.npz')
    assert len(s['coords']) == 8 and set(s['batch'].tolist()) == {1, 2}              # merged, batch 1 reused
    W.main(['shell_check', str(d)])
    out = json.loads((d / 'results' / 'shell_check.json').read_text())
    assert out['n'] == 8 and 'benchmark' in out
    # the switch: frozen surface for the levels, unchanged by the grid
    w1, _ = load_frozen(run, 'frozen:benchmark')
    assert np.allclose(w1.coef.numpy(), load_frozen(W.Run(d), 'frozen:benchmark')[0].coef.numpy())


def test_uv_fc_parsers_on_orca_output():
    """Absorption tables and NO occupations from a real ORCA 6.1 SA4-CASSCF(8,6) + QD-NEVPT2 output."""
    from diabml.workflow import uv_fc_check as UF
    p = DATA / 'orca_ch2oo_eq_qdnevpt2.out'
    r = UF.parse_cas(p, 4)
    assert r is not None
    qd, sc, cas = r['tables']['qd'], r['tables']['sc'], r['tables']['casscf']
    assert qd[0][0] == 1 and abs(qd[0][1] - 3.895207) < 1e-6 and abs(qd[0][2] - 0.106040720) < 1e-9
    assert abs(sc[0][1] - 3.872640) < 1e-6 and abs(cas[0][1] - 4.288031) < 1e-6 and len(qd) == 3
    assert UF.bright_gap(r, 'qd', 2)[:3] == (3.895207, 0.10604072, 1)          # the table wins over the index
    # EOM-CCSD without an absorption table (ORCA 6.1 prints none): the lowest root leaving the HOMO
    eom = {'roots': [2.355, 3.005, 5.06], 'lead': [(10, 12), (11, 12), (10, 18)], 'homo': 11, 'table': []}
    g = UF.eom_bright(eom, 2.64)
    assert g[0] == 3.005 and g[2] == 'lowest root from the HOMO'
    assert len(r['n_occ']) == 6 and abs(sum(r['n_occ']) - 8.0) < 1e-3
    # MRCI+Q from a real ORCA 6.1.1 run (SA4-CASSCF(8,6)/cc-pVDZ references): the MR-CI table, not the CASSCF one
    m = UF.parse_mrci(DATA / 'orca_ch2oo_mrci.out')
    assert m['roots'] == [0, 1, 2, 3] and abs(m['w0'][1] - 0.893) < 1e-9
    assert abs(m['q'][1] - 3.853419) < 1e-3 and abs(m['ci'][1] - 3.954) < 2e-3 and abs(m['pople'][1] - 3.826) < 2e-3
    g = UF.mrci_bright(m, 2)
    assert g[4] == 1 and g[5] == 'table' and abs(g[3] - 0.1461166) < 1e-9 and abs(g[0] - 3.8534) < 1e-3


def test_uv_fc_check_with_mock_orca(tmp_path, monkeypatch):
    """uv_fc_check: points from the UV ensemble, control + larger levels, EOM, shifts vs the model and the control."""
    from diabml.workflow import uv_fc_check as UF
    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    z = float(ref.meta['zero_hartree'])
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100},
                    zero_hartree={'casscf': z, 'nevpt2': z - 0.43}, energy_level='nevpt2')
    run_dir = tmp_path / 'uvc'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    names = list(ref.coord_names)
    rng = np.random.default_rng(0)
    n = 200
    x0 = {'r_OO': 1.35, 'a_COO': 118.0, 'r_CO': 1.27}
    X = np.array([[x0[nm] for nm in names]] * n) + rng.normal(0, 1, (n, len(names))) * \
        np.array([{'r_OO': 0.03, 'a_COO': 3.0, 'r_CO': 0.02}[nm] for nm in names])
    gap = 0.1 * 2 * UF.HARTREE_EV                                   # the mock's bright root 2 is 0.2 Eh above S0
    dE = np.c_[np.full(n, 3.9), gap - 0.1 + 0.01 * rng.normal(size=n), np.full(n, 7.0)]
    np.savez_compressed(run_dir / 'data' / 'uv_ensemble.npz', coords=X, dE=dE, names=np.array(names),
                        bright_state=2, inside=np.ones(n, bool), shift_eV=0.0)
    (run_dir / 'results' / 'uv_spectrum.json').write_text(json.dumps(
        {'band': {'peak_eV': 3.96, 'peak_nm': 313.0}, 'minimum': x0, 'experiment': {'peak_nm': 335.0}}))
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write('\n[uv_fc_check]\nn_points = 6\neom_points = 2\nmrci = true\nmrci_points = 3\nmrci_basis = "cc-pVDZ"\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_UV', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['uv_fc_check', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    out = json.loads((run_dir / 'results' / 'uv_fc_check.json').read_text())
    assert out['points'] == 6 and out['control'] == 'cas86_ccpvdz' and len(out['levels']) == 4
    lv = out['summary']['levels']
    eV = UF.HARTREE_EV
    assert abs(lv['cas86_ccpvdz']['qd']['gap']['mean'] - gap - 0.0001 * eV) < 1e-4   # mock QD S0 0.1 mEh lower
    assert abs(lv['cas86_augccpvtz']['qd']['minus_control']['mean'] + 0.005 * eV) < 1e-3
    assert abs(lv['cas1210_ccpvdz_mp2no']['sc']['minus_control']['mean'] + 0.002 * eV) < 1e-3
    assert abs(lv['cas1210_augccpvtz_mp2no']['qd']['minus_control']['mean'] + 0.007 * eV) < 1e-3
    assert lv['cas86_ccpvdz']['qd']['minus_control']['sd'] < 1e-6
    assert abs(lv['cas86_ccpvdz']['qd']['minus_model']['mean'] - 0.1) < 0.02
    assert out['summary']['eom']['gap']['n'] == 2 and abs(out['summary']['eom']['gap']['mean'] - 3.95) < 1e-6
    c = out['corrected_band']['cas86_ccpvdz_qd']
    assert abs(c['peak_eV'] - 3.96 - lv['cas86_ccpvdz']['qd']['minus_model']['mean']) < 1e-9
    r0 = out['rows'][0]
    assert r0['cas86_ccpvdz_qd_root'] == 2 and abs(r0['cas86_ccpvdz_qd_f'] - 0.1) < 1e-9
    d = run_dir / 'data' / 'uv_fc_check'
    big = (d / 'p000_cas1210_augccpvtz_mp2no.inp').read_text()
    assert 'MORead' in big and 'p000_mp2_augccpvtz.mp2nat' in big
    assert 'RI-MP2 aug-cc-pVTZ aug-cc-pVTZ/C' in (d / 'p000_mp2_augccpvtz.inp').read_text()
    assert 'MORead' not in (d / 'p000_cas86_augccpvtz.inp').read_text()
    assert 'aug-cc-pVTZ' in big and 'nel    12' in big and 'norb   10' in big and 'QDType' in big and 'UseSym' in big
    eom = (d / 'p000_eom.inp').read_text()
    assert 'EOM-CCSD aug-cc-pVTZ' in eom and 'nroots 6' in eom and not (d / 'p002_eom.inp').exists()
    assert (run_dir / 'figures' / 'UVC1_fc_check.png').exists()
    assert len((run_dir / 'tables' / 'uv_fc_check.csv').read_text().splitlines()) == 7
    # MRCI+Q at the first 3 points, in the control's basis: compared with the control's QD-NEVPT2
    mr = out['summary']['mrci']
    assert mr['gap']['n'] == 3 and mr['same_level_qd'] == 'cas86_ccpvdz'
    assert abs(mr['gap']['mean'] - (0.2 - 0.003) * eV) < 1e-3
    assert abs(mr['no_q_minus_model']['mean'] - mr['minus_model']['mean'] - 0.003 * eV) < 1e-3
    assert 'mrci_q' in out['corrected_band'] and out['rows'][0]['mrci_root'] == 2 and out['rows'][4]['mrci_how'] == ''
    mi = (d / 'p000_mrci.inp').read_text()
    assert '%mrci' in mi and 'refs cas(8,6) end' in mi and 'PTMethod' not in mi and 'NoFrozenCore' not in mi
    assert not (d / 'p003_mrci.inp').exists()


def test_uv_band9_with_mock_orca(tmp_path, monkeypatch):
    """uv_band9: 9-D Wigner geometries from a PolyWell, skeletal-only control, ab initio band per set, paired gaps."""
    from diabml.geometry import NINE, NINE_REF
    from diabml.wellfit import PolyWell
    from diabml.workflow import uv_band9 as B
    # a harmonic 9-D well in its stored units (A, degrees): 0.05 eV per (scale)^2 in every coordinate
    scale = np.array([0.05, 5.0, 0.05, 0.05, 0.05, 5.0, 5.0, 10.0, 10.0])
    pw = np.eye(9, dtype=int) * 2
    well = PolyWell(NINE, [NINE_REF[n] for n in NINE], scale, pw, np.full(9, 0.05),
                    {n: [-1e3, 1e3] for n in NINE}, meta={'order': 2})
    well.save(tmp_path / 'well9d.npz')
    xm, P0, modes, labels, share, dev = B.well_modes(well)
    assert np.allclose(xm, [NINE_REF[n] for n in NINE], atol=1e-6) and dev < 1.0 and (modes.omega > 0).all()
    assert (share > 0.5).sum() == 3                       # r_OO, a_COO, r_CO
    q, P = B.wigner_positions(modes, 4000, np.random.default_rng(1))
    assert abs(np.var(q) - 0.5) < 0.02
    X = B.internal(P)
    assert abs(X[:, 0].mean() - NINE_REF['r_OO']) < 0.01 and X[:, 7].std() > 1.0
    Xc = B.internal(B.positions(modes, q * (share > 0.5)))
    assert Xc[:, 7].std() < 1e-6 and Xc[:, 3].std() < 0.01 and Xc[:, 0].std() > 0.01

    ref = RefSet.load(W.C.PACKAGE_ROOT / 'data' / 'ch2oo_casscf.npz')
    ref.meta = dict(ref.meta, spec={'ncas': 6, 'nelecas': 8, 'nroots': 4, 'basis': 'cc-pVDZ', 'symmetry': 'Cs',
                                    'wfnsym': "A'", 'spin_ss': 0.0, 'max_cycle': 100})
    run_dir = tmp_path / 'b9'
    W.stage_init(run_dir, 'quick')
    ref.save(run_dir / 'data' / 'refs.npz')
    (run_dir / 'results' / 'uv_spectrum.json').write_text(json.dumps({'band': {'peak_eV': 5.0, 'peak_nm': 248.0}}))
    with open(run_dir / 'config.toml', 'a') as fh:
        fh.write(f'\n[uv_band9]\nwell_model = "{tmp_path / "well9d.npz"}"\nn_points = 8\nn_control = 4\nnroots = 4\n')
    monkeypatch.setenv('MOCK_ORCA_GEOM', '1')
    monkeypatch.setenv('MOCK_ORCA_UV', '1')
    monkeypatch.setenv('MOCK_ORCA_TABLE', str(tmp_path / 'empty.json'))
    (tmp_path / 'empty.json').write_text('{}')
    W.main(['uv_band9', str(run_dir), '--orca', str(DATA / 'mock_orca.py'), '--jobs', '3'])
    out = json.loads((run_dir / 'results' / 'uv_band9.json').read_text())
    assert out['sets']['full']['n'] == 8 and out['sets']['control']['n'] == 4
    gap = 0.2 * UF_HARTREE_EV()                            # the mock's bright root is 0.2 Eh up
    assert abs(out['sets']['control']['bright_gap_eV']['mean'] - gap) < 0.05
    assert out['full_minus_control']['paired_bright_gap_eV']['n'] == 4
    assert 'control_minus_model_peak_eV' in out and out['sets']['full']['band']['peak_bootstrap_sd_eV'] >= 0
    be = out['best_estimate']
    assert abs(be['peak_eV'] - 5.0 - out['full_minus_control']['paired_bright_gap_eV']['mean']) < 1e-9
    inp = (run_dir / 'data' / 'uv_band9' / 'f0000.inp').read_text()
    assert 'UseSym' not in inp and 'irrep' not in inp and 'nroots 4' in inp and 'QDType' in inp
    assert (run_dir / 'figures' / 'UVB9_band9.png').exists()


def UF_HARTREE_EV():
    from diabml.workflow import uv_fc_check as UF
    return UF.HARTREE_EV
