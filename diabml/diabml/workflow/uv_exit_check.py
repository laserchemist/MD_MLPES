"""Work package 2 check: does a retrained model get the exit-channel C-O force right? No new electronic structure:
the ab initio C-O gradients and state gaps that uv_ch2_force computed along run-28 FSSH trajectories (QD-NEVPT2,
the data's level) are compared with each candidate model's.

    python -m diabml.workflow.ch2oo uv_exit_check RUN
        # [uv_exit_check] source = uv_ch2_force results json (path relative to RUN)
        # [uv_exit_check] models = model files relative to RUN/models (empty: every RUN/models/coupfit_*_seed*.pt),
        #                 baseline = the run-28 model (reported first)
        # -> results/uv_exit_check.json, tables/uv_exit_check.csv, figures/UVX1_exit_check.png

Why: uv_ch2_force found the ab initio dE/dr_CO on the FSSH paths 3-4 times the model's at r_OO 1.8-3.0 A (+2.8 vs
+0.7 eV/A at 1.8-2.2 A, -2.9 vs -0.7 at 2.2-3.0 A) while it agreed at Franck-Condon. A force that weak lets the
C-O stretch soak up too little, and the O atom too much, of the available energy. The exit-channel grid (run
33_exit2) adds reference points there; this stage tells whether the retrained models now follow the ab initio
force, per r_OO bin, before any dynamics is run.

Model values: dE_k/dr_CO of adiabat k at the frame's (r_OO, a_COO, r_CO) by automatic differentiation of the
learned matrix's eigenvalues (no restraints: the model coordinates are the internal coordinates the ab initio
finite differences step, with the CH2 frame at its reference values). Ab initio: the central differences of
uv_ch2_force (the CH2 at the trajectory's values; the difference is part of what is measured). Gaps: model
E_k - E_0 against the ab initio QD-NEVPT2 gaps at the frame.

Ranking: models are ordered by the RMS error of the active state's C-O gradient over the frames with r_OO >= 1.8 A
(the exit channel); 'best' in the json is the first. Its gap RMSE in the same frames is reported next to it: a
model that gets the force right by getting the gaps wrong is not better.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

STATE_KEYS = ('g_ab',)


def model_gradients(model, X, n_states):
    """(E (N, n_states) eV, dE/dr_CO (N, n_states) eV/A) of the model's adiabats at model coordinates X (N, 3)."""
    import torch
    Xt = torch.tensor(np.asarray(X, float), dtype=torch.float64, requires_grad=True)
    E = torch.linalg.eigvalsh(model.matrix_t(Xt))[:, :n_states]
    G = np.stack([torch.autograd.grad(E[:, k].sum(), Xt, retain_graph=True)[0][:, 2].numpy()
                  for k in range(n_states)], 1)
    return E.detach().numpy(), G


def frame_table(src):
    """Per frame: model coordinates (3,), active state, r_OO, ab initio dE/dr_CO per state (nan if missing) and
    ab initio gaps (eV, relative to S0)."""
    out = []
    for f in src['frames']:
        ns = len(f['gap_ab_eV'])
        g = np.full(ns, np.nan)
        for s in f['states']:
            v = (s.get('g_ab') or {}).get('r_CO')
            if v is not None and s['state'] < ns:
                g[s['state']] = float(v)
        out.append({'X': np.array(f['X'][:3], float), 'state': int(f['state']), 'r_OO': float(f['r_OO']),
                    'g_ab': g, 'gap_ab': np.array(f['gap_ab_eV'], float), 'id': f['id'], 't': f['t']})
    return out


def compare(model, frames, bins, n_states=4):
    """Metrics of one model on the frames: per r_OO bin, active-state and all-state C-O gradient statistics and
    gap RMSE. Returns (summary dict, per-frame arrays)."""
    X = np.array([f['X'] for f in frames])
    E, G = model_gradients(model, X, n_states)
    gap_m = E - E[:, [0]]
    act = np.array([f['state'] for f in frames])
    roo = np.array([f['r_OO'] for f in frames])
    gab = np.array([f['g_ab'][:n_states] for f in frames])
    gapab = np.array([f['gap_ab'][:n_states] for f in frames])
    ga = gab[np.arange(len(act)), act]
    gm = G[np.arange(len(act)), act]
    rows = {}
    edges = list(bins)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (roo >= lo) & (roo < hi) & np.isfinite(ga)
        if not m.any():
            continue
        allm = (roo >= lo) & (roo < hi)
        e = (G[allm] - gab[allm])
        e = e[np.isfinite(e)]
        dg = (gap_m[allm][:, 1:] - gapab[allm][:, 1:])
        dg = dg[np.isfinite(dg)]
        k = float(np.sum(gm[m] * ga[m]) / max(np.sum(ga[m] ** 2), 1e-12))
        rows[f'{lo:g}-{hi:g}'] = {'n': int(m.sum()), 'active_ab_mean': float(ga[m].mean()),
                                  'active_model_mean': float(gm[m].mean()),
                                  'active_rmse': float(np.sqrt(np.mean((gm[m] - ga[m]) ** 2))),
                                  'active_slope_model_vs_ab': k,
                                  'all_states_rmse': float(np.sqrt(np.mean(e ** 2))) if len(e) else None,
                                  'gap_rmse_eV': float(np.sqrt(np.mean(dg ** 2))) if len(dg) else None}
    ex = (roo >= 1.8) & np.isfinite(ga)
    dgx = gap_m[roo >= 1.8][:, 1:] - gapab[roo >= 1.8][:, 1:]
    dgx = dgx[np.isfinite(dgx)]
    summ = {'bins': rows, 'exit_active_rmse': float(np.sqrt(np.mean((gm[ex] - ga[ex]) ** 2))) if ex.any() else None,
            'exit_gap_rmse_eV': float(np.sqrt(np.mean(dgx ** 2))) if len(dgx) else None,
            'fc_active_rmse': float(np.sqrt(np.mean((gm[(roo < 1.5) & np.isfinite(ga)] - ga[(roo < 1.5) & np.isfinite(ga)]) ** 2)))
            if ((roo < 1.5) & np.isfinite(ga)).any() else None}
    return summ, {'r_OO': roo, 'g_ab': ga, 'g_model': gm}


def stage_uv_exit_check(run):
    from ..models import load_model
    from .uv import _member
    xc = run.cfg['uv_exit_check']
    src = (run.path / xc['source']).resolve()
    if not src.exists():
        raise SystemExit(f'{src} not found: set [uv_exit_check] source to a uv_ch2_force results json')
    frames = frame_table(json.loads(src.read_text()))
    paths = [run.p('models', m) for m in xc['models']] if xc['models'] else \
        [Path(p) for p in sorted(glob.glob(str(run.p('models', 'coupfit_*_seed*.pt'))))]
    if xc.get('baseline'):
        b = run.p('models', xc['baseline'])
        if b.exists():
            paths = [b] + [p for p in paths if p.resolve() != b.resolve()]
        else:
            run.log(f'baseline {b} not found: skipped')
    if not paths:
        raise SystemExit('no models to check (train first, or set [uv_exit_check] models)')
    run.log(f'{len(frames)} frames from {src} (r_OO {min(f["r_OO"] for f in frames):.2f}-'
            f'{max(f["r_OO"] for f in frames):.2f} A); {len(paths)} models')
    out = {'source': str(src), 'models': {}, 'bins_A': list(xc['bins'])}
    per = {}
    for p in paths:
        m = _member(load_model(p), 0)
        s, arr = compare(m, frames, xc['bins'], n_states=int(run.cfg['uv'].get('n_states', 4)))
        name = str(Path(p).resolve().relative_to(run.path.parent)) if str(Path(p).resolve()).startswith(
            str(run.path.parent)) else str(p)
        out['models'][name] = s
        per[name] = arr
        run.log(f'{name}: exit-channel (r_OO >= 1.8) active-state dE/dr_CO RMSE {s["exit_active_rmse"]:.2f} eV/A, '
                f'gap RMSE {s["exit_gap_rmse_eV"]:.2f} eV; Franck-Condon RMSE {s["fc_active_rmse"] or float("nan"):.2f}')
        for k, b in s['bins'].items():
            run.log(f'    r_OO {k} A ({b["n"]} frames): ab {b["active_ab_mean"]:+.2f}, model {b["active_model_mean"]:+.2f} '
                    f'eV/A (slope {b["active_slope_model_vs_ab"]:.2f}), RMSE {b["active_rmse"]:.2f}; gaps '
                    f'{b["gap_rmse_eV"] if b["gap_rmse_eV"] is not None else float("nan"):.2f} eV')
    rank = sorted(out['models'], key=lambda k: out['models'][k]['exit_active_rmse'] or 1e9)
    out['ranking'] = rank
    out['best'] = rank[0]
    run.log(f'best (exit-channel C-O force): {rank[0]}')
    run.p('results', 'uv_exit_check.json').write_text(json.dumps(out, indent=1, default=float))
    lines = ['model,bin,n,ab_mean,model_mean,slope,rmse,gap_rmse']
    for k, s in out['models'].items():
        for b, v in s['bins'].items():
            lines.append(f'{k},{b},{v["n"]},{v["active_ab_mean"]:.3f},{v["active_model_mean"]:.3f},'
                         f'{v["active_slope_model_vs_ab"]:.3f},{v["active_rmse"]:.3f},{v["gap_rmse_eV"]}')
    run.p('tables', 'uv_exit_check.csv').write_text('\n'.join(lines) + '\n')
    _figure(run, per, out)
    run.log('wrote results/uv_exit_check.json, tables/uv_exit_check.csv, figures/UVX1_exit_check.png')
    return out


def _figure(run, per, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    first = True
    for name, a in per.items():
        o = np.argsort(a['r_OO'])
        if first:
            ax.plot(a['r_OO'][o], a['g_ab'][o], 'ko', ms=3, label='ab initio (QD-NEVPT2/DZ, uv_ch2_force)')
            first = False
        ax.plot(a['r_OO'][o], a['g_model'][o], '.', ms=4, label=Path(name).name)
    ax.axhline(0, color='0.7', lw=0.5)
    ax.set(xlabel='r_OO along the FSSH trajectories (A)', ylabel='dE(active)/dr_CO (eV/A)')
    ax.legend(fontsize=7)
    ax.set_title('Exit-channel C-O force: models vs ab initio', fontsize=10)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVX1_exit_check.png'), dpi=150)
    plt.close(fig)
