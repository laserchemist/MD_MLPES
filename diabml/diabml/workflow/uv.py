"""UV band of CH2OO: which state is bright, transition dipoles at the reference points, and the eigenvector test.

Code family: Fjell (diabatic network fit); see docs/code_names.md.

These stages implement steps 2, 4 and 5 of the UV plan ("Plan: testing the CH2OO diabatic surface against the UV
excitation profile"); step 6 is an active-learning round made with the "uv_active" template, and
diabml.workflow.uv_parallel runs steps 4-5 and 6 side by side. All three stages run inside an energy run folder that
holds data/refs.npz and models/production.pt (or the model named in [uv] model).

    python -m diabml.workflow.ch2oo uv_states RUN             # step 2: label the states at the Franck-Condon point
    python -m diabml.workflow.ch2oo tdm       RUN --jobs 4    # step 4: SA-CASSCF transition dipoles -> data/tdm.npz
    python -m diabml.workflow.ch2oo tdm_fit   RUN             # step 5: diabatic TDM through frozen eigenvectors

uv_states   Diagonalises the energy model at the Franck-Condon (FC) point and along the r(O-O) cut through it, and
            reports each adiabatic state's vertical energy and diabatic make-up (weights of the five structures).
            The bright state is the one with the largest ab initio |mu_0k|: from data/tdm.npz near FC once it
            exists, else from one SA-CASSCF at FC at the data's level (seconds; [uv] fc_abinitio), else (no PySCF)
            the state with the largest CH2O(T1) + O(3P) biradical weight, the diabatic picture of B (pi pi*).
            -> results/uv_states.json, figures/UV1_states.png
tdm         For every reference point: the same SA-CASSCF as the data (PySCF, field-free), checked against the
            stored SA-CASSCF energies (tol_uEh) so the moments belong to the data's solution; a point that does not
            match is retried from the orbitals of a matched neighbour. Transition and permanent dipoles of all roots
            (diabml/refs/transition.py). Parallel (jobs processes, one thread each) and resumable
            (data/tdm_checkpoint.npz).                                       -> data/tdm.npz, results/tdm.json
tdm_fit     The eigenvector test (diabml/tdm.py): a diabatic dipole matrix mu^d(R) learned through the frozen
            eigenvectors U(R) of the energy model, against the same-size network fitted directly to the adiabatic
            moments (control), on a fixed held-out test set; learning curves of both; the bright-state moment at
            FC and its angle to the O-O bond (experiment: 37(1) deg to the recoil, Vansco et al. 2017).
            -> models/tdm_diabatic.pt, models/tdm_adiabatic.pt, results/tdm_fit.json, figures/UV2-UV4

State order. The energy models learn energies in ascending order (adiabatic_order); the moments from PySCF come in
ascending SA-CASSCF order, which is the stored per-root order of the reference data. Where SC-NEVPT2 reorders two
roots, ref.extra['state_order'] maps them, and the moments are permuted the same way. The moments are SA-CASSCF
moments even when the energies are NEVPT2: a QD-NEVPT2 check of a few points with ORCA is the next refinement.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import os
import time

import numpy as np

from . import ch2oo as W

HARTREE_EV = 27.211386245988
DEBYE = 2.541746
BIRADICAL, ION = 3, 4                      # structure indices in the CH2OO frame (build_frame in ch2oo.py)
STRUCT = ['O(1D) a', 'O(1D) b', 'O(1D) c', 'biradical CH2O(T1)+O(3P)', 'zwitterion CH2O+ O-']


# ------------------------------------------------------------------------------------------------ helpers
def _uv(run):
    return run.cfg['uv']


def _model(run):
    from ..models import load_model
    path = run.p('models', _uv(run)['model'])
    if not path.exists():
        raise SystemExit(f'{path} not found: train the energy model first (production stage), or set [uv] model')
    return load_model(path)


def fc_point(run, names):
    """The Franck-Condon geometry in the model's coordinates: [uv] fc, else the CH2OO reference geometry."""
    from ..geometry import CH2OO_REF
    fc = {k.lower(): float(v) for k, v in _uv(run).get('fc', {}).items()}
    return np.array([fc.get(n.lower(), CH2OO_REF.get(W.KW.get(n, n.lower()), np.nan)) for n in names])


def _member(model, k):
    return model.members[k] if hasattr(model, 'members') else model


def diabatic_weights(model, X, member=0):
    """(N, n_diabats, n_diabats) squared eigenvector components V[:, i, k]^2 = weight of structure i in state k."""
    from ..tdm import eigenvectors
    V = eigenvectors(model, X, member)
    return V ** 2


def _zero_casscf(ref):
    z = ref.meta.get('zero_hartree')
    return float(z['casscf']) if isinstance(z, dict) else float(z)


def _ref_casscf_hartree(ref):
    """(N, nroots) stored SA-CASSCF energies per root (hartree), the numbers the tdm stage must reproduce."""
    E = ref.extra.get('E_casscf_eV')
    E = np.asarray(ref.energies if E is None else E, float)
    return _zero_casscf(ref) + E / HARTREE_EV


def bright_state(run, ref=None):
    """Index of the bright adiabatic state from results/uv_states.json (written by uv_states)."""
    p = run.p('results', 'uv_states.json')
    if not p.exists():
        raise SystemExit('results/uv_states.json not found: run the uv_states stage first')
    return int(json.loads(p.read_text())['bright_state'])


# ------------------------------------------------------------------------------------------------ uv_states
def stage_uv_states(run):
    """Step 2: vertical energies and diabatic make-up of the model's states at FC; which state is bright."""
    run.threads()
    uc = _uv(run)
    ref = W.load_refs(run)
    model = _model(run)
    names = ref.coord_names
    x0 = fc_point(run, names)
    if not np.all(np.isfinite(x0)):
        raise SystemExit(f'no FC value for some of {names}: set them in [uv] fc')
    E0 = model.predict(x0[None])[0]
    w0 = diabatic_weights(model, x0[None], int(uc['member']))[0]          # (5, 5): structure x state
    n = len(E0)
    states = []
    for k in range(n):
        states.append({'state': k, 'E_eV': float(E0[k]), 'vertical_eV': float(E0[k] - E0[0]),
                       'vertical_nm': float(1239.84193 / (E0[k] - E0[0])) if k else None,
                       'weights': {s: float(w0[i, k]) for i, s in enumerate(STRUCT)}})
    how = 'largest biradical weight at FC'
    bright = 1 + int(np.argmax(w0[BIRADICAL, 1:n]))
    tdm_path = run.p('data', 'tdm.npz')
    if tdm_path.exists():
        z = np.load(tdm_path, allow_pickle=False)
        ok = z['status'] == 'ok'
        if ok.any():
            sc = np.array([{'r_OO': 0.1, 'a_COO': 10.0, 'r_CO': 0.05}.get(nm, 1.0) for nm in names])
            d = np.sum(((z['coords'] - x0) / sc) ** 2, 1)
            d[~ok] = np.inf
            near = np.argsort(d)[:5]
            mag = np.linalg.norm(z['tdm_au'][near, 0, 1:n, :2], axis=-1).mean(0) * DEBYE    # (n - 1,)
            for k in range(1, n):
                states[k]['abinitio_mu0k_debye_near_fc'] = float(mag[k - 1])
            bright = 1 + int(np.argmax(mag))
            how = 'largest ab initio |mu_0k| at the 5 reference points nearest FC (data/tdm.npz)'
    elif ref.meta.get('spec') and uc.get('fc_abinitio', True):
        # no tdm.npz yet: one SA-CASSCF at FC (seconds) decides, at the data's own level
        try:
            from ..geometry import ch2oo_xyz
            from ..refs.transition import transition_dipoles
            o = transition_dipoles(ch2oo_xyz(**W._geometry_kwargs(ref, x0)), ref.meta['spec'])
            mag = np.linalg.norm(o['tdm_au'][0, 1:n, :2], axis=-1) * DEBYE
            for k in range(1, min(n, len(mag) + 1)):
                states[k]['abinitio_mu0k_debye_at_fc'] = float(mag[k - 1])
                states[k]['abinitio_vertical_casscf_eV'] = float((o['e_cas'][k] - o['e_cas'][0]) * HARTREE_EV)
            bright = 1 + int(np.argmax(mag))
            how = 'largest ab initio |mu_0k| from one SA-CASSCF at FC (the data\'s level; PySCF)'
        except ImportError:
            pass
    # the r(O-O) cut through FC
    r = np.linspace(1.2, 3.0, 91)
    Xc = np.repeat(x0[None], len(r), 0)
    Xc[:, 0] = r
    Ec = model.predict(Xc)
    wc = diabatic_weights(model, Xc, int(uc['member']))
    out = {'fc': {nm: float(v) for nm, v in zip(names, x0)}, 'states': states, 'bright_state': bright,
           'bright_how': how, 'member': int(uc['member']), 'model': uc['model'],
           'experiment': {'band_peak_nm': 335, 'band_peak_eV': 3.70, 'source': 'Beames et al., JACS 134, 20045 (2012)'}}
    run.p('results', 'uv_states.json').write_text(json.dumps(out, indent=1))
    run.log(f'FC point {out["fc"]}')
    for s in states:
        top = max(s['weights'], key=s['weights'].get)
        run.log(f'  S{s["state"]}: {s["vertical_eV"]:.2f} eV above S0'
                + (f' ({s["vertical_nm"]:.0f} nm)' if s['vertical_nm'] else '')
                + f'; mostly {top} ({s["weights"][top]:.2f}); biradical {s["weights"][STRUCT[BIRADICAL]]:.2f}, '
                  f'zwitterion {s["weights"][STRUCT[ION]]:.2f}')
    run.log(f'bright state: S{bright} ({how}); experiment: band peak 3.70 eV (335 nm)')
    _figure_states(run, r, Ec, wc, bright)


def _figure_states(run, r, E, w, bright):
    plt = W._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for k in range(E.shape[1]):
        ax[0].plot(r, E[:, k], color=W.SCOL[k % 4], lw=2 if k == bright else 1.2,
                   label=f'S{k}' + (' (bright)' if k == bright else ''))
    ax[0].set(xlabel='r(O–O) (Å)', ylabel='E (eV, CH₂O + O(¹D) = 0)', title='Model states along r(O–O) through FC')
    ax[0].legend(fontsize=9)
    ax[1].plot(r, w[:, BIRADICAL, bright], color=W.BLUE, label=f'S{bright}: biradical weight')
    ax[1].plot(r, w[:, ION, bright], color=W.ORANGE, label=f'S{bright}: zwitterion weight')
    ax[1].plot(r, w[:, ION, 0], color=W.INK, ls='--', label='S0: zwitterion weight')
    ax[1].set(xlabel='r(O–O) (Å)', ylabel='weight', ylim=(-0.03, 1.03), title='Diabatic make-up')
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UV1_states.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    run.log('figures/UV1_states.png')


# ------------------------------------------------------------------------------------------------ tdm
def _worker_init():
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'


def _tdm_worker(task):
    i, atoms, spec, guess = task
    _worker_init()
    from pyscf import gto, lib
    lib.num_threads(1)
    from ..refs.transition import transition_dipoles
    g = None
    if guess is not None:
        mo, gatoms = guess
        gmol = gto.M(atom=[(a, tuple(x)) for a, x in gatoms], basis=spec['basis'],
                     symmetry=spec.get('symmetry') or False, verbose=0, unit='Angstrom')
        g = (mo, gmol)
    t0 = time.time()
    try:
        r = transition_dipoles(atoms, spec, guess=g)
    except Exception as exc:                                  # a failed point is recorded, not fatal
        return i, {'error': f'{exc.__class__.__name__}: {exc}', 'seconds': time.time() - t0}
    r.pop('mol')
    r['seconds'] = time.time() - t0
    return i, r


def stage_tdm(run, jobs=None):
    """Step 4: SA-CASSCF transition dipoles at every reference point, on the data's own SA-CASSCF solution."""
    from ..geometry import ch2oo_xyz
    from ..refset import RefSet
    uc = _uv(run)
    jobs = int(jobs or uc['jobs'])
    ref = RefSet.load(run.p('data', 'refs.npz'))              # stored root order (no adiabatic sorting here)
    spec = ref.meta.get('spec')
    if spec is None:
        raise SystemExit('refs.npz has no meta["spec"] (the CAS settings): rerun refs with this version of diabml')
    nr = int(spec['nroots'])
    Ec = _ref_casscf_hartree(ref)
    N = len(ref)
    pts = [i for i in range(N) if np.all(np.isfinite(Ec[i, :nr]))]
    tol = float(uc['tol_uEh']) * 1e-6
    ck = run.p('data', 'tdm_checkpoint.npz')
    keys = ('e_cas', 'tdm_au', 'osc')
    res = {}
    if ck.exists():
        z = np.load(ck, allow_pickle=False)
        for j, i in enumerate(z['done']):
            res[int(i)] = {k: z[k][j] for k in keys + ('min_gap', 'seconds', 'mo')}
            res[int(i)]['converged'] = bool(z['converged'][j])
        run.log(f'resuming: {len(res)} points from {ck.name}')
    atoms = {i: [(a, np.asarray(x, float).tolist()) for a, x in ch2oo_xyz(**W._geometry_kwargs(ref, ref.coords[i]))]
             for i in pts}

    def matches(i):
        r = res.get(i)
        return r is not None and 'e_cas' in r and np.max(np.abs(np.sort(r['e_cas']) - np.sort(Ec[i, :nr]))) <= tol

    def save():
        done = sorted(i for i in res if 'e_cas' in res[i])
        if not done:
            return
        tmp = str(ck) + '.tmp.npz'
        np.savez(tmp, done=np.array(done), converged=np.array([res[i]['converged'] for i in done]),
                 **{k: np.array([res[i][k] for i in done]) for k in keys + ('min_gap', 'seconds', 'mo')})
        os.replace(tmp, ck)

    def batch(tasks, label):
        t0, n = time.time(), 0
        with cf.ProcessPoolExecutor(max_workers=jobs, initializer=_worker_init) as ex:
            for fut in cf.as_completed([ex.submit(_tdm_worker, t) for t in tasks]):
                i, r = fut.result()
                n += 1
                if 'error' in r:
                    run.log(f'  point {i}: {r["error"]}')
                elif i not in res or not matches(i):              # never replace a matched result
                    res[i] = r
                if n % 25 == 0 or n == len(tasks):
                    el = time.time() - t0
                    run.log(f'  {label}: {n}/{len(tasks)} points, {el / 60:.1f} min, about '
                            f'{el / n * (len(tasks) - n) / 60:.0f} min left')
                    save()
        save()

    run.log(f'{len(pts)} points; SA{nr}-CASSCF({spec["nelecas"]},{spec["ncas"]})/{spec["basis"]} transition dipoles '
            f'(PySCF); same solution if every root is within {uc["tol_uEh"]} µEh of the data; {jobs} processes')
    todo = [i for i in pts if i not in res]
    if todo:
        batch([(i, atoms[i], spec, None) for i in todo], 'pass 1')
    sc = np.array([{'r_OO': 0.1, 'a_COO': 10.0, 'r_CO': 0.05}.get(n, 1.0) for n in ref.coord_names])
    for k in range(1, int(uc['retries']) + 1):
        good = [i for i in pts if matches(i)]
        bad = [i for i in pts if not matches(i)]
        if not bad or not good:
            break
        G = ref.coords[good] / sc
        tasks = []
        for i in bad:
            d = np.sum((G - ref.coords[i] / sc) ** 2, 1)
            j = good[int(np.argsort(d)[min(k - 1, len(good) - 1)])]          # k-th nearest matched neighbour
            tasks.append((i, atoms[i], spec, (res[j]['mo'], atoms[j])))
        run.log(f'retry {k}: {len(tasks)} points that did not reach the data\'s solution, from a matched neighbour')
        batch(tasks, f'retry {k}')
    ok = np.array([matches(i) for i in range(N)])

    def arr(key, shape):
        a = np.full((N,) + shape, np.nan)
        for i, r in res.items():
            if key in r and r[key] is not None:
                a[i] = r[key]
        return a
    e_cas, T, osc, gap = arr('e_cas', (nr,)), arr('tdm_au', (nr, nr, 3)), arr('osc', (nr,)), arr('min_gap', ())
    status = np.where(ok, 'ok', np.where(np.isfinite(e_cas).all(1), 'other solution', 'failed'))
    np.savez(run.p('data', 'tdm.npz'), coords=ref.coords, coord_names=np.array(ref.coord_names), status=status,
             e_cas=e_cas, tdm_au=T, osc=osc, min_gap_hartree=gap, spec=json.dumps(spec),
             fixed=json.dumps(ref.meta.get('fixed', {})),
             note='tdm_au[i, k, l]: dipole matrix of SA-CASSCF roots in ascending energy (a.u.), molecular frame of '
                  'ch2oo_xyz; off-diagonal = transition moments (sign arbitrary), diagonal = unrelaxed state dipoles')
    secs = np.array([r.get('seconds', 0.0) for r in res.values()])
    f01 = osc[ok, 1] if ok.any() else np.array([])
    info = {'n': int(len(pts)), 'n_ok': int(ok.sum()), 'n_other_solution': int((status == 'other solution').sum()),
            'n_failed': int((status == 'failed').sum()), 'cpu_hours': float(secs.sum() / 3600),
            'max_out_of_plane_au': float(np.nanmax(np.abs(T[ok][..., 2]))) if ok.any() else None,
            'f_01_median': float(np.median(f01)) if len(f01) else None}
    run.p('results', 'tdm.json').write_text(json.dumps(info, indent=1))
    run.log(f'{info["n_ok"]}/{len(pts)} points on the data\'s solution ({info["n_other_solution"]} on another, '
            f'{info["n_failed"]} failed); largest out-of-plane component {info["max_out_of_plane_au"]} a.u. '
            f'(should be ~0 for A\' states); {info["cpu_hours"]:.1f} CPU h -> data/tdm.npz')


# ------------------------------------------------------------------------------------------------ tdm_fit
def load_tdm_data(run, ref):
    """(idx, MU, E) for tdm_fit: reference rows with a matched tdm result, the dipole matrix (N, n, n, 2) in a.u.
    permuted into the model's (ascending-energy) state order, and the energies (eV) of those rows."""
    path = run.p('data', 'tdm.npz')
    if not path.exists():
        raise SystemExit(f'{path} not found: run the tdm stage first')
    z = np.load(path, allow_pickle=False)
    if z['coords'].shape != ref.coords.shape or not np.allclose(z['coords'], ref.coords):
        raise SystemExit('data/tdm.npz does not belong to data/refs.npz (different points): rerun tdm')
    uc = _uv(run)
    n = int(uc['n_states'])
    T = np.asarray(z['tdm_au'], float)[:, :n, :n, :2]
    if 'state_order' in ref.extra:                     # model state k = SA-CASSCF root P[i, k]
        P = np.asarray(ref.extra['state_order'])[:, :n]
        rows = np.arange(len(T))[:, None]
        T = T[rows[:, :, None], P[:, :, None], P[:, None, :]]
    ok = (z['status'] == 'ok') & np.isfinite(T).all((1, 2, 3)) & (ref.coords[:, 0] <= float(uc['r_max']))
    ok &= np.isfinite(ref.energies[:, :n]).all(1)
    idx = np.where(ok)[0]
    return idx, T[idx], np.asarray(ref.energies, float)[idx, :n]


def stage_tdm_fit(run):
    """Step 5: the eigenvector test (diabatic TDM through frozen eigenvectors vs a direct adiabatic fit)."""
    from ..geometry import ch2oo_xyz
    from ..tdm import (DEBYE as D, angle_to_bond, eigenvectors, fit_tdm, learning_curve, pair_errors,
                       pair_weights)
    run.threads()
    uc = _uv(run)
    ref = W.load_refs(run)
    model = _model(run)
    names = ref.coord_names
    idx, MU, E = load_tdm_data(run, ref)
    X = ref.coords[idx]
    n = int(uc['n_states'])
    U = eigenvectors(model, X, int(uc['member']))
    Wt = pair_weights(E, n, float(uc['min_gap_eV']))
    kw = dict(hidden=tuple(uc['hidden']), epochs=int(uc['epochs']), lr=float(uc['lr']),
              diag_weight=float(uc['diag_weight']), n_states=n)
    p = np.random.default_rng(0).permutation(len(X))
    nte = max(1, int(float(uc['test_fraction']) * len(X)))
    te, tr = p[:nte], p[nte:]
    run.log(f'{len(X)} reference points with matched transition dipoles (r_OO <= {uc["r_max"]} Å); test {nte}, '
            f'train {len(tr)}; eigenvectors of {uc["model"]} member {uc["member"]}; pairs dropped where a state is '
            f'within {uc["min_gap_eV"]} eV of another: {int((Wt[:, 0, 1] == 0).sum())} points for S0-S1')
    results = {'n_points': int(len(X)), 'n_test': int(nte), 'kw': {k: (list(v) if isinstance(v, tuple) else v)
                                                                    for k, v in kw.items()}, 'seeds': {}}
    run.log('split "random" (interpolation)')
    results['seeds'], best = _compare(run, X, U, MU, Wt, names, tr, te, uc, kw)
    # harder splits, where a smooth diabatic matrix should help most (the random split rarely probes them)
    results['splits'] = {}
    for name in uc.get('splits', []):
        sp = tdm_split(name, X, E, names, uc)
        if sp is None:
            run.log(f'split "{name}": not available for these data, skipped')
            continue
        tr2, te2, desc = sp
        run.log(f'split "{name}": {desc}; train {len(tr2)}, test {len(te2)}')
        per, _ = _compare(run, X, U, MU, Wt, names, tr2, te2, uc, kw)
        results['splits'][name] = {'description': desc, 'n_train': int(len(tr2)), 'n_test': int(len(te2)), **per}
    if results['splits']:
        results['summary'] = summarise_splits(results)
        for name, row in results['summary'].items():
            run.log(f'  summary {name:8s} ' + ', '.join(
                f'{pair} dia {v["diabatic"]:.3f} / adia {v["adiabatic"]:.3f} D' for pair, v in row.items()))
    for kind, (_, m, _) in best.items():
        m.meta = {'energy_model': uc['model'], 'member': int(uc['member']), 'n_states': n,
                  'units': 'a.u. (e*bohr), x 2.5417 = Debye', 'frame': 'ch2oo_xyz molecular frame, components x, y',
                  'test_rmse_01_debye': float(best[kind][0])}
        m.save(run.p('models', f'tdm_{kind}.pt'))
    run.log('wrote models/tdm_diabatic.pt and models/tdm_adiabatic.pt (best seed on the test set)')
    # learning curve
    lc = [float(f) for f in uc.get('learning_curve', [])]
    if lc:
        run.log(f'learning curve: fractions {lc} of the {len(tr)} non-test points, seeds {list(uc["seeds"])[:2]}')
        results['learning_curve'] = learning_curve(X, U, MU, names, Wt, te, lc, seeds=list(uc['seeds'])[:2],
                                                   log=run.log, **kw)
    # bright state at FC: magnitude, oscillator strength and angle to the O-O bond
    x0 = fc_point(run, names)
    try:
        kb = bright_state(run)
    except SystemExit:
        kb = 1
    U0 = eigenvectors(model, x0[None], int(uc['member']))
    E0 = model.predict(x0[None])[0]
    mu0 = best['diabatic'][1].adiabatic(x0[None], U0)[0, 0, kb]           # a.u., (2,)
    atoms = ch2oo_xyz(**W._geometry_kwargs(ref, x0))
    oo = np.asarray(atoms[2][1]) - np.asarray(atoms[1][1])
    dE_au = (E0[kb] - E0[0]) / HARTREE_EV
    fc = {'bright_state': kb, 'vertical_eV': float(E0[kb] - E0[0]), 'mu_debye': float(np.linalg.norm(mu0) * D),
          'f': float(2.0 / 3.0 * dE_au * np.sum(mu0 ** 2)),
          'angle_to_OO_deg': float(angle_to_bond(mu0[None], oo[None, :2])[0]),
          'experiment': {'chi_deg': '37(1), transition moment to recoil (Vansco et al. 2017)',
                         'theory_deg': 'about 30 to the O-O bond (Lehman 2013; Wadt & Goddard 1975)'}}
    results['fc'] = fc
    run.log(f'FC: S{kb} {fc["vertical_eV"]:.2f} eV, |mu_0{kb}| {fc["mu_debye"]:.2f} D, f = {fc["f"]:.3f}, '
            f'{fc["angle_to_OO_deg"]:.0f}° to the O-O bond (experiment: 37(1)° to the recoil)')
    run.p('results', 'tdm_fit.json').write_text(json.dumps(results, indent=1, default=float))
    run.log('wrote results/tdm_fit.json')
    _figures_tdm(run, X, MU, Wt, te, best, results, kb)


# ------------------------------------------------------------------------------------------------ test splits
SPLITS = ('gap', 'r_OO')


def tdm_split(name, X, E, names, uc):
    """(train_idx, test_idx, description) for a named hard split, or None if it cannot be made.

    gap   the test set is the gap_fraction of points with the smallest gap between any two of the n_states adiabatic
          states (still above min_gap_eV, so every moment there is defined): near avoided crossings, where adiabatic
          moments change fastest and a diabatic matrix rotated by U(R) should carry them better.
    r_OO  extrapolation: train on r_OO <= split_r_OO, test beyond it (toward dissociation)."""
    X = np.asarray(X, float)
    n = int(uc['n_states'])
    if name == 'gap':
        Es = np.sort(np.asarray(E, float)[:, :n], axis=1)
        g = np.diff(Es, axis=1).min(1)
        ok = np.where(g >= float(uc['min_gap_eV']))[0]
        if len(ok) < 10:
            return None
        nte = max(1, int(float(uc.get('gap_fraction', 0.15)) * len(ok)))
        te = ok[np.argsort(g[ok])[:nte]]
        tr = np.setdiff1d(np.arange(len(X)), te)
        return tr, te, (f'test = {nte} points with the smallest adjacent-state gap '
                        f'({g[te].min():.2f}-{g[te].max():.2f} eV)')
    if name == 'r_OO':
        lower = [c.lower() for c in names]
        if 'r_oo' not in lower:
            return None
        r = X[:, lower.index('r_oo')]
        cut = float(uc.get('split_r_OO', 1.8))
        tr, te = np.where(r <= cut)[0], np.where(r > cut)[0]
        if len(tr) < 10 or len(te) < 5:
            return None
        return tr, te, f'train r_OO <= {cut} Å, test r_OO > {cut} Å (up to {r.max():.2f})'
    raise ValueError(f'unknown split {name!r} (choose from {SPLITS})')


def summarise_splits(results):
    """{split: {pair: {'diabatic': mean RMSE, 'adiabatic': mean RMSE}}} over seeds, for 'random' and each split."""
    def mean_rmse(per_kind):
        out = {}
        for kind, rows in per_kind.items():
            for r in rows:
                for pair, e in r['errors'].items():
                    out.setdefault(pair, {}).setdefault(kind, []).append(e['mag_rmse_debye'])
        return {pair: {k: float(np.mean(v)) for k, v in d.items()} for pair, d in out.items()}
    summ = {'random': mean_rmse(results['seeds'])}
    for name, sp in results.get('splits', {}).items():
        summ[name] = mean_rmse({k: sp[k] for k in ('diabatic', 'adiabatic') if k in sp})
    return summ


def _compare(run, X, U, MU, Wt, names, tr, te, uc, kw):
    """Fit the diabatic (frozen U) and adiabatic TDM models on tr for each seed; errors on te.
    Returns ({kind: [per-seed dicts]}, {kind: (score, model, prediction)})."""
    from ..tdm import fit_tdm, pair_errors
    out, best = {}, {}
    for kind in ('diabatic', 'adiabatic'):
        per_seed = []
        for s in uc['seeds']:
            m, info = fit_tdm(kind, X[tr], U[tr] if kind == 'diabatic' else None, MU[tr], names, Wt[tr], seed=int(s),
                              log=run.log, **kw)
            P = m.adiabatic(X[te], U[te] if kind == 'diabatic' else None)
            err = pair_errors(P, MU[te], Wt[te])
            per_seed.append({'seed': int(s), 'info': info, 'errors': err})
            score = err.get('0-1', {}).get('mag_rmse_debye', np.inf)
            if kind not in best or score < best[kind][0]:
                best[kind] = (score, m, P)
        out[kind] = per_seed
        e = [r['errors'] for r in per_seed]
        for pair in e[0]:
            mags = [x[pair]['mag_rmse_debye'] for x in e if pair in x]
            angs = [x[pair]['angle_median_deg'] for x in e if pair in x and x[pair]['angle_median_deg'] is not None]
            run.log(f'  {kind:9s} pair {pair}: |mu| RMSE {np.mean(mags):.3f} ± {np.std(mags):.3f} D'
                    + (f', median angle error {np.mean(angs):.1f}°' if angs else '')
                    + f' (reference mean |mu| {e[0][pair]["mag_ref_mean_debye"]:.2f} D)')
    return out, best


def _figures_tdm(run, X, MU, Wt, te, best, results, kb):
    from ..tdm import DEBYE as D
    plt = W._mpl()
    n = MU.shape[1]
    # UV2: parity of |mu_0k| on the test set, both models
    fig, ax = plt.subplots(1, n - 1, figsize=(4.4 * (n - 1), 4.2))
    for k in range(1, n):
        a = ax[k - 1]
        ok = Wt[te, 0, k] > 0
        ref = np.linalg.norm(MU[te][ok, 0, k], axis=1) * D
        for kind, col in (('diabatic', W.GREEN), ('adiabatic', W.ORANGE)):
            pr = np.linalg.norm(best[kind][2][ok, 0, k], axis=1) * D
            a.plot(ref, pr, 'o', ms=3.5, color=col, alpha=0.8, label=kind)
        lim = [0, max(ref.max() if len(ref) else 1, 0.1) * 1.05]
        a.plot(lim, lim, 'k--', lw=0.8)
        a.set(xlabel=f'|μ₀{k}| SA-CASSCF (D)', ylabel='model (D)', title=f'S0–S{k}' + (' (bright)' if k == kb else ''))
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UV2_tdm_parity.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    # UV3: learning curve
    rows = results.get('learning_curve')
    if rows:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        pair = f'0-{kb}'
        for kind, col in (('diabatic', W.GREEN), ('adiabatic', W.ORANGE)):
            pts = [(r['n_train'], r['errors'][pair]['mag_rmse_debye']) for r in rows
                   if r['kind'] == kind and pair in r['errors']]
            if pts:
                nn = sorted({p[0] for p in pts})
                mean = [np.mean([p[1] for p in pts if p[0] == v]) for v in nn]
                ax.plot(nn, mean, 'o-', color=col, label=f'{kind} ({"eigenvectors" if kind == "diabatic" else "control"})')
        ax.set(xscale='log', yscale='log', xlabel='training points', ylabel=f'|μ_{pair.replace("-", "")}| test RMSE (D)',
               title='Learning curve: eigenvector model vs direct fit')
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(run.p('figures', 'UV3_tdm_learning_curve.png'), dpi=130, bbox_inches='tight')
        plt.close(fig)
    # UV4: |mu_0k| of the reference points against r_OO, with the diabatic model on the test points
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for k in range(1, n):
        ok = Wt[:, 0, k] > 0
        ax.plot(X[ok, 0], np.linalg.norm(MU[ok, 0, k], axis=1) * D, '.', ms=3, color=W.SCOL[k % 4], alpha=0.5,
                label=f'|μ₀{k}| SA-CASSCF')
    ax.set(xlabel='r(O–O) (Å)', ylabel='|μ| (D)', title='Transition dipoles at the reference points')
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UV4_tdm_vs_rOO.png'), dpi=130, bbox_inches='tight')
    plt.close(fig)
    run.log('figures/UV2_tdm_parity.png, UV3_tdm_learning_curve.png, UV4_tdm_vs_rOO.png')
