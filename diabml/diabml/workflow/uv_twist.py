"""How stiff is the CH2 group against leaving the molecular plane, state by state, along the dissociation?
Ab initio twist and wag curvatures of every A' state on a grid over the skeleton and along FSSH trajectories.

Code family: Kilde (reference points: point selection, ORCA and PySCF jobs, audit); see docs/code_names.md.

    python -m diabml.workflow.ch2oo uv_twist RUN [--jobs 12] [--orca /path/to/orca_folder]
        # needs RUN/data/refs.npz (CASSCF spec); trajectory frames also need data/uv_ensemble.npz + data/fssh.jsonl
        # -> results/uv_twist.json, tables/uv_twist.csv, figures/UVTW_twist.png

Why: the surfaces are planar (A' states only). The dynamics hold the CH2 out-of-plane motion with one restraint,
2 eV/rad^2 on the twist (both H atoms rotating about the C-O bond the same way) and on the wag (opposite ways), the
same on every state. The force test (uv_ch2_force) found the ab initio twist curvature of the bright state near zero
or negative at most frames, and the recoil energy (TKER) is still ~1,300 cm-1 above experiment after the symmetric
CH2 motion was freed (package 4). A soft or unstable twist could take energy out of the recoil. This stage measures
the curvatures systematically, so that the dynamics can be rerun with them (uv_dyn twist_k / wag_k sweep, and later
state-dependent curvatures).

Geometries: (1) a grid r_OO x a_COO x r_CO ([uv_twist] grid_*) with the CH2 at its reference (C-H 1.08 A,
H-C-O 120 deg, planar); (2) with n_traj > 0, frames along dissociating trajectories of this run (as uv_ch2_force).

At each geometry: SA-CASSCF + NEVPT2 in ORCA in the data's symmetry (A' roots, the model's states), one run without
symmetry at the planar geometry (nroots_oop roots: the A' states and the lowest A'' states), and runs without
symmetry at twist and wag of +h and +2h ([uv_twist] h_oop, oop_steps). E(+h) = E(-h) by symmetry, so
    k(h) = 2 (E(h) - E(0)) / h^2      (eV/rad^2)
and k(h) against k(2h) shows the anharmonicity (a quartic term changes k(2h) - k(h) by 3 c4 h^2).
A' roots of the no-symmetry runs are matched to the symmetric run by energy (relative to the ground state) and
followed by energy; the unmatched roots are the A'' states, reported relative to S0. To second order a twist mixes
an A' state with A'' states through a coupling linear in the angle, lambda t, so k(A') = k_diabatic - 2 lambda^2 /
(E(A'') - E(A')): a low A'' state makes the A' twist curvature small or negative.

Reading: k_twist and k_wag of the active (bright) state against r_OO, against the dynamics' restraint (2 eV/rad^2);
the A'' energies tell where the softening comes from. A state that goes negative only near an A'' crossing needs the
A'' states in the dynamics (non-planar surface); a uniformly soft twist can be represented by twist_k.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import audit as AU
from . import ch2oo as W
from .uv_ch2_force import OUT_OF_PLANE, rerun_frames, run_force_test, select_trajectories


def grid_frames(cf):
    """Planar frames on the grid: [{'id', 't', 'state', 'R', 'r_OO', 'source'}] (state -1: no active state)."""
    from ..geometry import NINE_REF, ch2oo_positions9
    out = []
    for r in cf['grid_r_OO']:
        for a in cf['grid_a_COO']:
            for c in cf['grid_r_CO']:
                X = np.array([r, a, c, NINE_REF['r_CH1'], NINE_REF['r_CH2'], NINE_REF['a_HCO1'], NINE_REF['a_HCO2'],
                              0.0, 0.0])
                out.append({'id': f'grid_{r:.2f}_{a:.1f}_{c:.3f}', 't': 0.0, 'state': -1, 'r_OO': float(r),
                            'R': ch2oo_positions9(X[None])[0], 'source': 'grid'})
    return out


def trajectory_frames(run, ps, cf, log):
    """Frames along dissociating trajectories of this run (the uv_ch2_force selection), or [] without them."""
    from .uv_dyn import _dyn
    zp, fp = run.p('data', 'uv_ensemble.npz'), run.p('data', 'fssh.jsonl')
    if int(cf['n_traj']) <= 0 or not zp.exists() or not fp.exists():
        if int(cf['n_traj']) > 0:
            log(f'no {zp.name} / {fp.name}: grid only')
        return []
    z = np.load(zp, allow_pickle=False)
    results = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
    sel = select_trajectories(results, cf['wavelength_nm'], int(cf['n_traj']))
    dc, kb, out = _dyn(run), int(z['bright_state']), []
    for r in sel:
        fr, _ = rerun_frames(ps, z['positions'][r['sample']], z['velocities'][r['sample']], kb, r['seed'], dc,
                             [float(t) for t in cf['times_fs']], float(cf['r_max']))
        for f in fr:
            f['id'], f['source'] = r['id'], 'trajectory'
        out += fr
    log(f'{len(sel)} trajectories at {cf["wavelength_nm"]} nm: {len(out)} frames')
    return out


def _table(recs, steps):
    """Rows (one per frame and A' state) with the twist / wag curvatures at each step."""
    rows = []
    for rec in recs:
        for st in rec['states']:
            row = {'id': rec['id'], 'source': rec['source'], 't_fs': rec['t'], 'r_OO': rec['X'][0],
                   'a_COO': rec['X'][1], 'r_CO': rec['X'][2], 'state': st['state'], 'active': int(st['active']),
                   'gap_ab_eV': rec['gap_ab_eV'][st['state']], 'nearest_gap_eV': st['nearest_gap_eV'],
                   'lowest_a2prime_eV': min(rec['match'].get('a2prime_rel_eV') or [np.nan])}
            for m in OUT_OF_PLANE:
                for n in steps:
                    lab = m if n == 1 else f'{m}{n}'
                    row[f'k_ab_{lab}'] = st['k_oop_ab'].get(lab, np.nan)
                row[f'k_model_{m}'] = st['k_oop_model'].get(m, np.nan)
            rows.append(row)
    return rows


def summarize(rows, bins=(1.2, 1.5, 1.8, 2.2, 2.8, 4.5)):
    """Median (and 10th percentile) twist / wag curvature per state and r_OO bin, grid and trajectory frames apart;
    the share of negative values; and the bright-state values along trajectories (active frames)."""
    out = {}
    for src in ('grid', 'trajectory'):
        R = [r for r in rows if r['source'] == src]
        if not R:
            continue
        tab = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            key = f'{lo:.1f}-{hi:.1f}'
            tab[key] = {}
            for s in sorted({r['state'] for r in R}):
                sel = [r for r in R if r['state'] == s and lo <= r['r_OO'] < hi]
                ent = {'n': len(sel)}
                for m in OUT_OF_PLANE:
                    v = np.array([r[f'k_ab_{m}'] for r in sel], float)
                    v = v[np.isfinite(v)]
                    if len(v):
                        ent[m] = {'median': float(np.median(v)), 'p10': float(np.percentile(v, 10)),
                                  'negative_fraction': float(np.mean(v < 0))}
                tab[key][f'S{s}'] = ent
        out[src] = tab
    act = [r for r in rows if r['active']]
    if act:
        out['active'] = {m: {'median': float(np.nanmedian([r[f'k_ab_{m}'] for r in act])),
                             'negative_fraction': float(np.nanmean([r[f'k_ab_{m}'] < 0 for r in act]))}
                         for m in OUT_OF_PLANE}
    return out


def stage_uv_twist(run, jobs=None, orca=None):
    from .uv_dyn import _photo_surface
    cf, cc = run.cfg['uv_twist'], run.cfg['compute']
    ps, ref = _photo_surface(run)
    spec = ref.meta.get('spec')
    if not spec:
        raise SystemExit('refs.npz has no CASSCF spec in its meta: cannot write the ORCA inputs')
    nel, norb = [int(v) for v in (cf.get('active_space') or (spec['nelecas'], spec['ncas']))]
    steps = [int(n) for n in cf['oop_steps']]
    opts = dict(cf, nel=nel, norb=norb, basis=str(cf.get('basis') or spec['basis']), in_plane=False,
                out_of_plane=True, h_bond=0.01, h_angle=1.0, jobs=int(jobs or cf.get('jobs') or cc['jobs']))
    frames = grid_frames(cf) + trajectory_frames(run, ps, cf, run.log)
    n_runs = len(frames) * (2 + 2 * len(steps))
    run.log(f'{len(frames)} geometries ({sum(f["source"] == "grid" for f in frames)} grid), {n_runs} ORCA runs; '
            f'SA-CASSCF({nel},{norb})/{opts["basis"]} + NEVPT2 ({cf["level"]}), {cf["nroots_oop"]} roots without '
            f'symmetry; twist and wag at {", ".join(f"{n * float(cf["h_oop"]):g}" for n in steps)} deg; '
            f'{opts["jobs"]} jobs')
    exe = AU._orca_exe(run, orca or cc.get('orca') or run.cfg['audit'].get('orca') or None)
    t0 = time.time()
    _, recs = run_force_test(ps, frames, run.p('data', 'uv_twist'), exe, spec, opts, run.log)
    src = {f['id'] + f'@{f["t"]:.2f}': f['source'] for f in frames}
    for rec in recs:
        rec['source'] = src.get(rec['id'] + f'@{rec["t"]:.2f}', 'grid')
    rows = _table(recs, steps)
    summ = summarize(rows)
    out = {'basis': opts['basis'], 'active_space': [nel, norb], 'level': cf['level'], 'h_oop_deg': cf['h_oop'],
           'oop_steps': steps, 'restraint_eV_rad2': {m: 2.0 for m in OUT_OF_PLANE}, 'summary': summ,
           'frames': recs, 'minutes': (time.time() - t0) / 60}
    run.p('results', 'uv_twist.json').write_text(json.dumps(out, indent=1, default=float))
    if rows:
        keys = list(rows[0])
        with open(run.p('tables', 'uv_twist.csv'), 'w') as fh:
            fh.write(','.join(keys) + '\n')
            for r in rows:
                fh.write(','.join(f'{r[k]:.6f}' if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')
    _log_summary(run, summ)
    if rows:
        _figure(run, rows)
    run.log(f'wrote results/uv_twist.json, tables/uv_twist.csv, figures/UVTW_twist.png '
            f'({(time.time() - t0) / 60:.0f} min)')


def _log_summary(run, s):
    for src in ('grid', 'trajectory'):
        if src not in s:
            continue
        run.log(f'{src}: median twist / wag curvature (eV/rad^2; restraint 2.0), [share negative]')
        for b, tab in s[src].items():
            run.log(f'  r_OO {b} A: ' + '; '.join(
                f'{st} ' + ' / '.join(f'{e[m]["median"]:+.2f}' if m in e else 'n/a' for m in OUT_OF_PLANE)
                + (f' [{e["twist"]["negative_fraction"]:.0%}]' if 'twist' in e else '')
                for st, e in tab.items() if e['n']))
    if 'active' in s:
        a = s['active']
        run.log(f'active state along trajectories: twist {a["twist"]["median"]:+.2f} '
                f'({a["twist"]["negative_fraction"]:.0%} negative), wag {a["wag"]["median"]:+.2f} eV/rad^2')


def _figure(run, rows):
    plt = W._mpl()
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    col = {0: '#5D6778', 1: '#2F6DB5', 2: '#A34E12', 3: '#3A8F5C'}
    for j, m in enumerate(OUT_OF_PLANE):
        a = ax[j]
        for s in sorted({r['state'] for r in rows}):
            for src, mk in (('grid', 'o'), ('trajectory', '^')):
                sel = [r for r in rows if r['state'] == s and r['source'] == src]
                if sel:
                    a.scatter([r['r_OO'] for r in sel], [r[f'k_ab_{m}'] for r in sel], s=12, marker=mk,
                              color=col.get(s, 'k'), alpha=0.7, label=f'S{s} {src}')
        a.axhline(2.0, color='k', ls='--', lw=1, label='restraint')
        a.axhline(0.0, color='k', lw=0.5)
        a.set_xlabel('r(O-O) / A')
        a.set_ylabel(f'{m} curvature / eV rad$^{{-2}}$')
        a.set_ylim(-8, 10)
        a.set_title(f'CH2 {m}')
    ax[0].legend(fontsize=7, ncol=2)
    a = ax[2]
    for s in sorted({r['state'] for r in rows}):
        sel = [r for r in rows if r['state'] == s and r['source'] == 'grid']
        a.scatter([r['r_OO'] for r in sel], [r['gap_ab_eV'] for r in sel], s=10, color=col.get(s, 'k'), label=f"S{s} (A')")
    sel = [r for r in rows if r['state'] == 0 and r['source'] == 'grid']
    a.scatter([r['r_OO'] for r in sel], [r['lowest_a2prime_eV'] for r in sel], s=14, marker='x', color='m',
              label="lowest A''")
    a.set_xlabel('r(O-O) / A')
    a.set_ylabel('energy above S0 / eV')
    a.set_title("A' states and the lowest A'' state (grid)")
    a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVTW_twist.png'), dpi=150)
    plt.close(fig)
