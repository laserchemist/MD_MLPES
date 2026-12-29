"""Does the restrained CH2 group miss real forces after excitation? Ab initio finite-difference forces on the CH2
coordinates at geometries along the model's own FSSH trajectories, against what the model's restraints give there.

    python -m diabml.workflow.ch2oo uv_ch2_force RUN [--jobs 12] [--orca /path/to/orca_folder]
        # needs RUN/data/fssh.jsonl and data/uv_ensemble.npz (uv_fssh) and RUN/data/refs.npz (CASSCF spec)
        # -> results/uv_ch2_force.json, tables/uv_ch2_force.csv, figures/UVCH2_force.png

Why: the photodissociation trajectories (uv_fssh) give a TKER about twice the experiment's at 389 nm (6,700 against
3,800 cm-1), and halving the sampled zero-point energy barely changes it, so zero-point leakage is not the cause. The
model describes r_OO, a_COO and r_CO only; the C-H bonds, H-C-O angles and H-C-O-O dihedrals are held by harmonic
restraints that are the same on every state. If the real excited (or hot ground) state pushes on the CH2 group, that
energy would end up in H2CO vibration instead of in recoil, and the model cannot show it. This stage measures that
push before anyone builds a higher-dimensional surface.

Geometries: [uv_ch2_force] n_traj dissociating trajectories at wavelength_nm, spread over their dissociation times
(fast and slow), are run again with the model (same start and seed as in fssh.jsonl, positions recorded); frames
are kept at times_fs while r_OO <= r_max. The trajectories are planar.

At each frame (nine internal coordinates, diabml.geometry.ch2oo_internal9):
  in plane: SA-CASSCF + SC/QD-NEVPT2 in ORCA with the data's symmetry and roots (A', energy order = the model's
      states) at the frame and at +-h along r_CH1, r_CH2, a_HCO1, a_HCO2 and r_CO (r_CO is a skeletal coordinate the
      model does describe: a check that model and ab initio forces are comparable). Displaced runs start from the
      frame's orbitals (MORead).
      gradient g = (E+ - E-) / 2h, curvature k = (E+ + E- - 2 E0) / h^2 of every state.
  out of plane (out_of_plane = true): the dihedral forces vanish at planar geometries by symmetry, so only the
      curvature is measured, along the CH2 twist (d_H1 = d_H2 = h) and wag (d_H1 = -d_H2 = h): one no-symmetry run
      (nroots_oop roots, A' and A'' together) at the frame and one at +h for each (E(+h) = E(-h)); the A' roots of
      the no-symmetry frame are matched to the symmetric run by energy, then followed to +h by energy.
The model's values come from the same displaced geometries on the restrained surface (PhotoSurface), state by state.
The learned matrix does not depend on the CH2 coordinates, so for them the model's gradient is the restraint force,
the same on every state.

Reading:
  g_k - g_0 (ab initio) is the state-specific push on CH2 that the model sets to zero by construction.
  reorganization energy, sum over the four in-plane CH2 coordinates of g^2 / 2k (diagonal estimate, k > 0): the
      energy the CH2 group could take from relaxing on the active state; ab initio minus model, against the
      ~0.36 eV (2,900 cm-1) excess TKER at 389 nm, says whether the restraints can explain it.
  a negative out-of-plane curvature on the active state means the planar trajectory sits on a ridge (the real
      molecule would twist or pyramidalize): a case for non-planar (stage B) surfaces.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time

import numpy as np

from . import audit as AU
from . import ch2oo as W
from .method_cut import _run
from .uv_fc_check import HARTREE_EV, cas_input

SYMBOLS = ('C', 'O', 'O', 'H', 'H')
IN_PLANE = ('r_CH1', 'r_CH2', 'a_HCO1', 'a_HCO2', 'r_CO')
CH2_IN_PLANE = IN_PLANE[:4]
OUT_OF_PLANE = {'twist': (1.0, 1.0), 'wag': (1.0, -1.0)}       # multipliers of h on (d_H1, d_H2)
EXCESS_TKER_389_EV = (6740.0 - 3800.0) / 8065.54393             # run 28 model minus experiment (Vansco 2017)


# ------------------------------------------------------------------------------------------------ geometries
def select_trajectories(results, wavelength_nm, n):
    """n dissociated, stable trajectories at one wavelength, spread evenly over their dissociation times."""
    rs = [r for r in results if abs(float(r['wavelength_nm']) - float(wavelength_nm)) < 0.01
          and r.get('outcome') == 'dissociated' and not r.get('unstable')]
    rs.sort(key=lambda r: r['t_end'])
    if not rs:
        return []
    idx = np.unique(np.round(np.linspace(0, len(rs) - 1, min(n, len(rs)))).astype(int))
    return [rs[i] for i in idx]


def rerun_frames(ps, R0, V0, state, seed, dc, times, r_max):
    """Run one trajectory again (as uv_fssh's worker does) with positions recorded; frames at `times` (fs) while
    r_OO <= r_max: [{'t', 'state', 'R', 'r_OO', 'E_model'}], plus the run's summary (t_end, hops) for comparison."""
    from ..dynamics.photo import run_fssh
    o = run_fssh(ps, np.asarray(R0, float), np.asarray(V0, float), int(state), dt=float(dc['dt_fs']),
                 t_max=float(dc['t_max_fs']), r_diss=float(dc['r_diss']), decoherence=float(dc['decoherence']),
                 rng=np.random.default_rng(int(seed)), every=int(dc['record_every']),
                 reverse_frustrated=bool(dc['reverse_frustrated']), record_positions=True)
    rec = o['record']
    t = np.asarray(rec['t'])
    out = []
    for T in times:
        j = int(np.argmin(np.abs(t - T)))
        if abs(t[j] - T) > 0.51 * float(dc['dt_fs']) * int(dc['record_every']) or rec['r_OO'][j] > r_max:
            continue
        out.append({'t': float(t[j]), 'state': int(rec['state'][j]), 'R': np.asarray(rec['R'][j]),
                    'r_OO': float(rec['r_OO'][j]), 'E_model': np.asarray(rec['E'][j], float)})
    return out, {'t_end': float(o['t_end']), 'n_hops': len(o['hops']), 'outcome': o['outcome']}


def displacements(X, h_bond, h_angle, h_oop, out_of_plane=True, in_plane=True, oop_steps=(1,)):
    """[(label, X', kind)] for one frame X (9 internal coordinates, A and degrees): 'c' the frame (symmetric run),
    with in_plane '<coord>_p'/'_m' +-h, and with out_of_plane 'o' (the frame, no symmetry), 'twist', 'wag' (+h)
    and for each further multiple n in oop_steps 'twist<n>', 'wag<n>' (+n h)."""
    from ..geometry import NINE
    X = np.asarray(X, float)
    jobs = [('c', X.copy(), 'sym')]
    for n in (IN_PLANE if in_plane else ()):
        j = NINE.index(n)
        h = h_bond if n.startswith('r_') else h_angle
        for sg, tag in ((1, 'p'), (-1, 'm')):
            Y = X.copy()
            Y[j] += sg * h
            jobs.append((f'{n}_{tag}', Y, 'sym'))
    if out_of_plane:
        jobs.append(('o', X.copy(), 'nosym'))
        for n_ in oop_steps:
            for name, (a, b) in OUT_OF_PLANE.items():
                Y = X.copy()
                Y[7] += a * h_oop * n_
                Y[8] += b * h_oop * n_
                jobs.append((_oop_label(name, n_), Y, 'nosym'))
    return jobs


def _oop_label(name, n):
    return name if n == 1 else f'{name}{int(n)}'


def _step(n, h_bond, h_angle):
    """(h in the coordinate's own unit, h in A or rad)."""
    return (h_bond, h_bond) if n.startswith('r_') else (h_angle, np.radians(h_angle))


# ------------------------------------------------------------------------------------------------ the calculation
def _energies(r, level, nroots):
    if r is None:
        return None
    e = r.get(level) or []
    if level == 'sc':
        e = sorted(e)
    return np.array(e, float) * HARTREE_EV if len(e) >= nroots else None


def model_values(ps, frame_jobs, n_states, h_bond, h_angle, h_oop):
    """The model's restrained energies at the displaced geometries -> per state {coord: (g, k)} in plane and
    {mode: curvature} out of plane (eV, A, rad)."""
    from ..geometry import ch2oo_positions9
    labels = [l for l, _, _ in frame_jobs]
    P = ch2oo_positions9(np.array([x for _, x, _ in frame_jobs]))
    E = np.stack([ps.energies_forces_batch(P, state=s)[0] for s in range(n_states)], 1)     # (n_jobs, n_states)
    ix = {l: i for i, l in enumerate(labels)}
    out = []
    for s in range(n_states):
        e0 = E[ix['c'], s]
        d = {'g': {}, 'k': {}, 'k_oop': {}}
        for n in IN_PLANE:
            if f'{n}_p' not in ix:
                continue
            _, hr = _step(n, h_bond, h_angle)
            ep, em = E[ix[f'{n}_p'], s], E[ix[f'{n}_m'], s]
            d['g'][n] = (ep - em) / (2 * hr)
            d['k'][n] = (ep + em - 2 * e0) / hr ** 2
        for m in OUT_OF_PLANE:
            for lab in [l for l in ix if l == m or (l.startswith(m) and l[len(m):].isdigit())]:
                n_ = int(lab[len(m):] or 1)
                d['k_oop'][lab] = 2 * (E[ix[lab], s] - e0) / np.radians(h_oop * n_) ** 2
        out.append(d)
    return out, E[ix['c']]


def ab_initio_values(res, nroots, nroots_oop, level, h_bond, h_angle, h_oop, match_tol=0.15):
    """Ab initio per state {coord: (g, k)}, out-of-plane curvatures and the symmetric run's energies, from parsed
    runs res[label]; None where the frame itself failed."""
    E = {l: _energies(r, level, nroots if l in ('c',) or l.endswith(('_p', '_m')) else nroots_oop)
         for l, r in res.items()}
    if E.get('c') is None:
        return None, None, {}
    e0 = E['c']
    out = []
    for s in range(nroots):
        d = {'g': {}, 'k': {}, 'k_oop': {}}
        for n in IN_PLANE:
            _, hr = _step(n, h_bond, h_angle)
            ep, em = E.get(f'{n}_p'), E.get(f'{n}_m')
            if ep is None or em is None:
                continue
            d['g'][n] = (ep[s] - em[s]) / (2 * hr)
            d['k'][n] = (ep[s] + em[s] - 2 * e0[s]) / hr ** 2
        out.append(d)
    info = {}
    eo = E.get('o')
    if eo is not None:
        # A' roots of the no-symmetry frame: nearest in energy to the symmetric run's roots (relative to root 0,
        # since the state averaging differs), each used once
        rel_c, rel_o = e0 - e0[0], eo - eo[0]
        free, amap, mis = list(range(len(eo))), [], []
        for s in range(nroots):
            j = min(free, key=lambda j: abs(rel_o[j] - rel_c[s]))
            free.remove(j)
            amap.append(j)
            mis.append(float(rel_o[j] - rel_c[s]))
        info = {'aprime_roots_nosym': amap, 'match_error_eV': mis,
                # the other no-symmetry roots are A'': their energies relative to S0 (the twist and wag mix them
                # with the A' states at first order, which lowers the A' curvature by 2 |lambda|^2 / gap)
                'a2prime_rel_eV': [float(rel_o[j]) for j in range(len(eo)) if j not in amap]}
        for s in range(nroots):
            if abs(mis[s]) > match_tol:
                continue
            for lab in [l for l in E if any(l == m or (l.startswith(m) and l[len(m):].isdigit())
                                            for m in OUT_OF_PLANE)]:
                ed = E.get(lab)
                if ed is None:
                    continue
                n_ = int(''.join(c for c in lab if c.isdigit()) or 1)
                j = int(np.argmin(np.abs(ed - eo[amap[s]])))
                out[s]['k_oop'][lab] = 2 * (ed[j] - eo[amap[s]]) / np.radians(h_oop * n_) ** 2
    return out, e0, info


def reorganization(g, k, coords=CH2_IN_PLANE):
    """Diagonal estimate sum g^2 / 2k over coords with k > 0 (eV)."""
    return float(sum(g[n] ** 2 / (2 * k[n]) for n in coords if n in g and n in k and k[n] > 1e-6))


def run_force_test(ps, frames, wd, exe, spec, opts, log=print):
    """ORCA at every frame's displacements, then ab initio vs model. frames: [{'id', 't', 'state', 'R', ...}].
    opts: the [uv_ch2_force] table with basis and active space resolved. Returns (rows, per-frame records)."""
    from ..geometry import ch2oo_internal9, ch2oo_positions9
    nel, norb, basis = int(opts['nel']), int(opts['norb']), str(opts['basis'])
    nroots, nroots_oop = int(spec['nroots']), int(opts['nroots_oop'])
    hb, ha, ho = float(opts['h_bond']), float(opts['h_angle']), float(opts['h_oop'])
    oop, level = bool(opts['out_of_plane']), str(opts['level'])
    inp, steps = bool(opts.get('in_plane', True)), tuple(int(n) for n in (opts.get('oop_steps') or (1,)))
    maxcore, kw, jobs = int(opts['maxcore']), str(opts.get('keywords') or ''), int(opts['jobs'])
    spec_s = dict(spec)
    spec_n = dict(spec, symmetry=None, wfnsym=None, nroots=nroots_oop)
    wd.mkdir(parents=True, exist_ok=True)
    plan = []
    for i, fr in enumerate(frames):
        X = ch2oo_internal9(fr['R'][None])[0]
        X[7:] = 0.0                                          # planar trajectories: exact zeros, not 1e-14 noise
        fr['X'] = X
        fr['jobs'] = displacements(X, hb, ha, ho, oop, inp, steps)
        for lab, Y, kind in fr['jobs']:
            plan.append((i, lab, Y, kind))
    nm = lambda i, lab: f'g{i:03d}_{lab}'
    centers = {'sym': 'c', 'nosym': 'o'}
    check = {'sym': lambda p: AU.parse_orca(p, nroots), 'nosym': lambda p: AU.parse_orca(p, nroots_oop)}

    def write(i, lab, Y, kind):
        name = nm(i, lab)
        if (wd / f'{name}.inp').exists():
            return
        atoms = list(zip(SYMBOLS, ch2oo_positions9(Y[None])[0]))
        c = centers[kind]
        mo = None if lab == c else str((wd / f'{nm(i, c)}.gbw').resolve())
        if mo and not (wd / f'{nm(i, c)}.gbw').exists():
            mo = None
        (wd / f'{name}.inp').write_text(cas_input(atoms, spec_s if kind == 'sym' else spec_n, nel, norb, basis,
                                                  nroots if kind == 'sym' else nroots_oop, maxcore, kw, moread=mo))

    def go(items):
        for it in items:
            write(*it)
        with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = [ex.submit(_run, exe, wd, nm(i, lab), float(opts['timeout_s']), check[kind])
                    for i, lab, _, kind in items]
            for n, fu in enumerate(cf.as_completed(futs), 1):
                fu.result()
                if n % 100 == 0:
                    log(f'  {n}/{len(items)} runs ({(time.time() - t0) / 60:.1f} min)')

    t0 = time.time()
    first = [p for p in plan if p[0] == 0 and p[1] in ('c', 'o')]
    go(first)
    for i, lab, _, kind in first:
        if check[kind](wd / f'{nm(i, lab)}.out') is None:
            raise SystemExit(f'{nm(i, lab)}: ORCA failed; see {wd / nm(i, lab)}.out')
    go([p for p in plan if p[1] in ('c', 'o') and p[0] != 0])      # frames first: displaced runs read their orbitals
    rest = [p for p in plan if p[1] not in ('c', 'o')]
    log(f'{len(frames)} frames: {len(plan) - len(rest)} frame runs done; {len(rest)} displaced runs '
        f'({(time.time() - t0) / 60:.1f} min)')
    go(rest)

    ns = min(nroots, ps.n_states)
    rows, recs = [], []
    for i, fr in enumerate(frames):
        res = {lab: check[kind](wd / f'{nm(i, lab)}.out') for lab, _, kind in fr['jobs']}
        ab, e0, info = ab_initio_values(res, nroots, nroots_oop, level, hb, ha, ho)
        if ab is None:
            log(f'  frame {i} ({fr["id"]} at {fr["t"]:.0f} fs): ORCA failed at the frame, skipped')
            continue
        mo, em = model_values(ps, fr['jobs'], ns, hb, ha, ho)
        k = fr['state']
        gaps_ab, gaps_mo = e0[:ns] - e0[0], em - em[0]
        rec = {'frame': i, 'id': fr['id'], 't': fr['t'], 'state': k, 'r_OO': fr['r_OO'],
               'X': fr['X'].tolist(), 'gap_ab_eV': gaps_ab.tolist(), 'gap_model_eV': gaps_mo.tolist(),
               'match': info, 'states': []}
        for s in range(ns):
            a, m = ab[s], mo[s]
            near = float(min([abs(e0[s] - e0[j]) for j in range(ns) if j != s] or [np.inf]))
            st = {'state': s, 'active': s == k, 'g_ab': a['g'], 'k_ab': a['k'], 'g_model': m['g'], 'k_model': m['k'],
                  'k_oop_ab': a['k_oop'], 'k_oop_model': m['k_oop'], 'nearest_gap_eV': near,
                  'g_ab_minus_s0': {n: a['g'][n] - ab[0]['g'][n] for n in a['g'] if n in ab[0]['g']},
                  'reorg_ab_eV': reorganization(a['g'], a['k']), 'reorg_model_eV': reorganization(m['g'], m['k'])}
            rec['states'].append(st)
            row = {'frame': i, 'id': fr['id'], 't_fs': fr['t'], 'r_OO': fr['r_OO'], 'state': s, 'active': int(s == k),
                   'gap_ab_eV': float(gaps_ab[s]), 'gap_model_eV': float(gaps_mo[s]), 'nearest_gap_eV': near,
                   'reorg_ab_eV': st['reorg_ab_eV'], 'reorg_model_eV': st['reorg_model_eV']}
            for n in IN_PLANE:
                row[f'g_ab_{n}'] = a['g'].get(n, np.nan)
                row[f'g_model_{n}'] = m['g'].get(n, np.nan)
                row[f'k_ab_{n}'] = a['k'].get(n, np.nan)
            for o in OUT_OF_PLANE:
                row[f'k_ab_{o}'] = a['k_oop'].get(o, np.nan)
                row[f'k_model_{o}'] = m['k_oop'].get(o, np.nan)
            rows.append(row)
        recs.append(rec)
    return rows, recs


def summarize(recs, near_tol=0.05):
    """Means over frames of the active state's values (frames whose active state is within near_tol eV of another
    state are counted apart: finite differences of adiabats across a near-crossing are not forces)."""
    groups = {'all': [], 'excited': [], 's0': []}
    skipped = 0
    for r in recs:
        st = r['states'][r['state']] if r['state'] < len(r['states']) else None
        if st is None:
            continue
        if st['nearest_gap_eV'] < near_tol:
            skipped += 1
            continue
        groups['all'].append(st)
        groups['excited' if r['state'] > 0 else 's0'].append(st)
    out = {'near_crossing_frames_skipped': skipped, 'near_tol_eV': near_tol}
    for gname, ss in groups.items():
        if not ss:
            continue
        d = {'n': len(ss)}
        for n in IN_PLANE:
            ga = np.array([s['g_ab'].get(n, np.nan) for s in ss])
            gm = np.array([s['g_model'].get(n, np.nan) for s in ss])
            gd = np.array([s['g_ab_minus_s0'].get(n, np.nan) for s in ss])
            d[n] = {'rms_g_ab': float(np.sqrt(np.nanmean(ga ** 2))), 'rms_g_model': float(np.sqrt(np.nanmean(gm ** 2))),
                    'rms_g_ab_minus_model': float(np.sqrt(np.nanmean((ga - gm) ** 2))),
                    'rms_g_ab_minus_s0': float(np.sqrt(np.nanmean(gd ** 2))),
                    'unit': 'eV/A' if n.startswith('r_') else 'eV/rad'}
        ra = np.array([s['reorg_ab_eV'] for s in ss])
        rm = np.array([s['reorg_model_eV'] for s in ss])
        d['reorg_eV'] = {'ab_mean': float(ra.mean()), 'model_mean': float(rm.mean()),
                         'ab_minus_model_mean': float((ra - rm).mean()), 'ab_max': float(ra.max())}
        for o in OUT_OF_PLANE:
            ka = np.array([s['k_oop_ab'].get(o, np.nan) for s in ss])
            km = np.array([s['k_oop_model'].get(o, np.nan) for s in ss])
            if np.isfinite(ka).any():
                d[o] = {'k_ab_mean': float(np.nanmean(ka)), 'k_ab_min': float(np.nanmin(ka)),
                        'k_model_mean': float(np.nanmean(km)), 'n_negative_ab': int(np.sum(ka < 0)),
                        'unit': 'eV/rad^2'}
        out[gname] = d
    out['excess_tker_389nm_eV'] = EXCESS_TKER_389_EV
    return out


# ------------------------------------------------------------------------------------------------ the stage
def stage_uv_ch2_force(run, jobs=None, orca=None):
    from .uv_dyn import _dyn, _photo_surface
    fc, cc = run.cfg['uv_ch2_force'], run.cfg['compute']
    zp, fp = run.p('data', 'uv_ensemble.npz'), run.p('data', 'fssh.jsonl')
    if not zp.exists() or not fp.exists():
        raise SystemExit(f'{zp} or {fp} not found: run uv_spectrum and uv_fssh first')
    ps, ref = _photo_surface(run)
    spec = ref.meta.get('spec')
    if not spec:
        raise SystemExit('refs.npz has no CASSCF spec in its meta: cannot write the ORCA inputs')
    nel, norb = [int(v) for v in (fc.get('active_space') or (spec['nelecas'], spec['ncas']))]
    opts = dict(fc, nel=nel, norb=norb, basis=str(fc.get('basis') or spec['basis']),
                jobs=int(jobs or fc.get('jobs') or cc['jobs']))
    z = np.load(zp, allow_pickle=False)
    results = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
    sel = select_trajectories(results, fc['wavelength_nm'], int(fc['n_traj']))
    if not sel:
        raise SystemExit(f'no dissociated trajectory at {fc["wavelength_nm"]} nm in {fp}')
    dc = _dyn(run)
    kb = int(z['bright_state'])
    frames, traj = [], []
    for r in sel:
        # the start state is the bright state (r['state'] in fssh.jsonl is the state the trajectory dissociated on)
        fr, o = rerun_frames(ps, z['positions'][r['sample']], z['velocities'][r['sample']], kb, r['seed'],
                             dc, [float(t) for t in fc['times_fs']], float(fc['r_max']))
        same = abs(o['t_end'] - r['t_end']) < 1e-6 and o['n_hops'] == len(r['hops'])
        traj.append({'id': r['id'], 't_end': r['t_end'], 'rerun_t_end': o['t_end'], 'hops': len(r['hops']),
                     'rerun_hops': o['n_hops'], 'reproduced': same, 'tker_eV': r.get('tker_eV'),
                     'frames': [round(f['t'], 2) for f in fr]})
        for f in fr:
            f['id'] = r['id']
        frames += fr
        run.log(f'  {r["id"]}: dissociated at {r["t_end"]:.0f} fs ({len(r["hops"])} hops); rerun '
                f'{"identical" if same else "differs: " + str(round(o["t_end"], 1)) + " fs, " + str(o["n_hops"]) + " hops"}; '
                f'{len(fr)} frames, states ' + ''.join(str(f['state']) for f in fr))
    n_runs = len(frames) * (1 + 2 * len(IN_PLANE) + (1 + len(OUT_OF_PLANE) if fc['out_of_plane'] else 0))
    run.log(f'{len(sel)} trajectories at {fc["wavelength_nm"]} nm, {len(frames)} frames, {n_runs} ORCA runs; '
            f'SA-CASSCF({nel},{norb})/{opts["basis"]} + NEVPT2 ({fc["level"]}); h {fc["h_bond"]} A, {fc["h_angle"]} deg, '
            f'out of plane {fc["h_oop"]} deg ({"on" if fc["out_of_plane"] else "off"}), {opts["jobs"]} jobs')
    exe = AU._orca_exe(run, orca or cc.get('orca') or run.cfg['audit'].get('orca') or None)
    t0 = time.time()
    rows, recs = run_force_test(ps, frames, run.p('data', 'uv_ch2_force'), exe, spec, opts, run.log)
    summ = summarize(recs)
    out = {'wavelength_nm': fc['wavelength_nm'], 'basis': opts['basis'], 'active_space': [nel, norb],
           'level': fc['level'], 'steps': {'h_bond_A': fc['h_bond'], 'h_angle_deg': fc['h_angle'],
                                           'h_oop_deg': fc['h_oop']},
           'trajectories': traj, 'summary': summ, 'frames': recs, 'minutes': (time.time() - t0) / 60}
    run.p('results', 'uv_ch2_force.json').write_text(json.dumps(out, indent=1, default=float))
    if rows:
        keys = list(rows[0])
        with open(run.p('tables', 'uv_ch2_force.csv'), 'w') as fh:
            fh.write(','.join(keys) + '\n')
            for r in rows:
                fh.write(','.join(f'{r[k]:.6f}' if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')
    _log_summary(run, summ)
    if recs:
        _figure(run, recs)
    run.log('wrote results/uv_ch2_force.json, tables/uv_ch2_force.csv, figures/UVCH2_force.png')


def _log_summary(run, s):
    for g in ('excited', 's0'):
        if g not in s:
            continue
        d = s[g]
        run.log(f'{g} active-state frames ({d["n"]}): rms gradient ab initio / model / (ab - model) / (state - S0, ab):')
        for n in IN_PLANE:
            x = d[n]
            run.log(f'    {n:7s} {x["rms_g_ab"]:7.3f} / {x["rms_g_model"]:7.3f} / {x["rms_g_ab_minus_model"]:7.3f} / '
                    f'{x["rms_g_ab_minus_s0"]:7.3f} {x["unit"]}')
        r = d['reorg_eV']
        run.log(f'    CH2 reorganization energy (diagonal): ab initio {r["ab_mean"]:.3f} eV (max {r["ab_max"]:.3f}), '
                f'model {r["model_mean"]:.3f}, difference {r["ab_minus_model_mean"]:+.3f} eV '
                f'(excess TKER at 389 nm {s["excess_tker_389nm_eV"]:.2f} eV)')
        for o in OUT_OF_PLANE:
            if o in d:
                x = d[o]
                run.log(f'    {o}: curvature ab initio mean {x["k_ab_mean"]:.2f} (min {x["k_ab_min"]:.2f}, '
                        f'{x["n_negative_ab"]} negative), model {x["k_model_mean"]:.2f} eV/rad^2')
    run.log(f'{s["near_crossing_frames_skipped"]} frames skipped: active state within {s["near_tol_eV"]} eV of another')


def _figure(run, recs):
    plt = W._mpl()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    col = {0: '#5D6778', 1: '#2F6DB5', 2: '#A34E12', 3: '#3A8F5C'}
    for j, (n, a) in enumerate((('a_HCO1', ax[0]), ('r_CH1', ax[1]))):
        for r in recs:
            st = r['states'][r['state']]
            gm, ga = st['g_model'].get(n), st['g_ab'].get(n)
            if ga is None:
                continue
            a.scatter(r['t'], ga, c=col.get(r['state'], 'k'), s=22)
            a.scatter(r['t'], gm, c=col.get(r['state'], 'k'), s=22, marker='x')
        a.axhline(0, color='0.7', lw=0.8)
        a.set_xlabel('time (fs)')
        a.set_ylabel(f'dE/d{n} on the active state ({"eV/rad" if n.startswith("a_") else "eV/A"})')
        a.set_title(f'{n}: ab initio (dots) vs model restraint (x)')
    for r in recs:
        st = r['states'][r['state']]
        ax[2].scatter(r['t'], st['reorg_ab_eV'], c=col.get(r['state'], 'k'), s=22)
        ax[2].scatter(r['t'], st['reorg_model_eV'], c=col.get(r['state'], 'k'), s=22, marker='x')
    ax[2].axhline(EXCESS_TKER_389_EV, color='#A34E12', ls='--', lw=1)
    ax[2].text(0.02, EXCESS_TKER_389_EV, ' excess TKER at 389 nm', va='bottom', color='#A34E12', fontsize=8,
               transform=ax[2].get_yaxis_transform())
    ax[2].set_xlabel('time (fs)')
    ax[2].set_ylabel('CH2 reorganization energy (eV)')
    ax[2].set_title('in-plane CH2 relaxation available on the active state')
    for s, c in col.items():
        ax[2].scatter([], [], c=c, label=f'S{s}')
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVCH2_force.png'), dpi=130)
    plt.close(fig)
