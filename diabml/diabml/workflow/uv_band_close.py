"""Work package 1: close the UV band position. Compare like with like (first moments over the same wavelength window,
room temperature for room-temperature data), carry the reference-method corrections to the basis-set limit, and say
whether anything is left to explain.

    python -m diabml.workflow.ch2oo uv_band_close RUN [--jobs 6] [--orca /path/to/orca_folder]
        # needs (from earlier stages in RUN): tables/uv_spectrum.csv (uv_spectrum, temperatures_K [0, 295]),
        # data/uv_ensemble.npz, results/uv_fc_check.json (uv_fc_check with mrci = true)
        # -> results/uv_band_close.json, tables/uv_band_close_budget.csv, figures/UVBC1_band_close.png
        # ORCA runs (resumable) in data/uv_band_close/

What it computes, in order:

1. Window-matched moments. Ting et al. (2014, room temperature) cover 279-484 nm; the model's band is cut to the same
   window. First moment <E>, the sigma/E-weighted moment (removes the E factor of the cross section, the quantity the
   reflection principle ties to <V1 - V0>), standard deviation, peak, and peak minus mean (shape), for Ting, the
   model at 0 K and at 295 K. A peak-to-peak comparison mixes position and shape; the first moment does not.
2. Non-Condon shift: the f-weighted minus the unweighted mean bright-state gap of the 0 K ensemble (diagnostic: it
   is already in the model's spectrum).
3. Oscillator strengths at the reference level: MRCI+Q / QD-NEVPT2 (same basis) f ratio at the uv_fc_check MRCI
   points, fitted ([uv_band_close] ratio_fit linear in the coordinates, or a constant) and applied to every ensemble
   sample's f; the reweighted band's moment shift is the f correction.
4. Basis-set limit: QD-NEVPT2 (data active space) and, with qz_mrci, MRCI+Q in [uv_band_close] qz_basis (cc-pVQZ) at
   the first qz_points uv_fc_check points; two-point X^-3 extrapolation with the cc-pVTZ values
   (E_CBS = E_Q + (E_Q - E_T) 27/37 for X = 3, 4; Helgaker et al., J. Chem. Phys. 106, 9639 (1997)). The gap
   correction at each point is the best available level minus the model: MRCI+Q/CBS if MRCI ran in both bases,
   else MRCI+Q/TZ + (QD/CBS - QD/TZ) (additive). Means over points and their sd.
5. Budget: predicted first moment = model 295 K + gap correction + f correction, against Ting's. If |miss| <
   [uv_band_close] stop_eV (0.05 eV), the band is closed within the electronic-structure uncertainty: stop
   (decision rule of the wrap-up plan). Otherwise the remaining miss is a target for packages 3 (vibronic
   envelope) and 5 (experiment-implied correction).

Without ORCA (or with qz = false) items 1-3 and a TZ-only budget are written; QZ items are filled in when the runs
exist. Everything is resumable: finished ORCA outputs are reused.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time

import numpy as np

from . import audit as AU
from . import ch2oo as W
from .method_cut import _run
from .uv_dyn import EV_NM, EXP, experimental_bands
from .uv_fc_check import bright_gap, cas_input, level_name, mrci_bright, mrci_input, parse_cas, parse_mrci


# ------------------------------------------------------------------------------------------------ pieces
def ting_curve():
    """(E eV ascending, sigma cm^2) of the digitized Ting et al. 2014 band, or None."""
    b = experimental_bands().get('ting2014')
    if b is None:
        return None
    nm, s = b
    E = EV_NM / np.asarray(nm, float)
    o = np.argsort(E)
    return E[o], np.asarray(s, float)[o]


def band_moments(E, sigma, lo_eV, hi_eV):
    """Moments of a band over lo_eV <= E <= hi_eV (trapezoid, sigma clipped at 0): mean, sd, sigma/E-weighted mean,
    peak, peak minus mean, integral (cm^2 eV if sigma is in cm^2)."""
    E, s = np.asarray(E, float), np.clip(np.asarray(sigma, float), 0.0, None)
    m = (E >= lo_eV) & (E <= hi_eV)
    E, s = E[m], s[m]
    tz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
    I = tz(s, E)
    mean = tz(s * E, E) / I
    sd = np.sqrt(tz(s * (E - mean) ** 2, E) / I)
    r = s / E
    mean_r = tz(r * E, E) / tz(r, E)
    pk = float(E[np.argmax(s)])
    return {'mean_eV': float(mean), 'sd_eV': float(sd), 'mean_reduced_eV': float(mean_r), 'peak_eV': pk,
            'peak_minus_mean_eV': float(pk - mean), 'integral_cm2_eV': float(I), 'window_eV': [float(lo_eV),
                                                                                                float(hi_eV)]}


def fit_ratio(X, ratio, kind='linear', ridge=1e-3):
    """log(ratio) as a constant or linear function of the coordinates X (n, d) (scaled by their spread); returns a
    callable X -> ratio, and the fit's residual sd of log(ratio)."""
    X, y = np.atleast_2d(np.asarray(X, float)), np.log(np.asarray(ratio, float))
    if kind == 'constant' or len(y) < X.shape[1] + 2:
        c = float(y.mean())
        return (lambda Z: np.full(len(np.atleast_2d(Z)), np.exp(c))), float(y.std())
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    A = np.c_[np.ones(len(y)), (X - mu) / sd]
    coef = np.linalg.solve(A.T @ A + ridge * np.diag([0.0] + [1.0] * X.shape[1]), A.T @ y)
    res = y - A @ coef

    def f(Z):
        Z = np.atleast_2d(np.asarray(Z, float))
        return np.exp(np.c_[np.ones(len(Z)), (Z - mu) / sd] @ coef)
    return f, float(res.std())


def cbs_x3(e_tz, e_qz):
    """Two-point X^-3 extrapolation from cc-pVTZ (X = 3) and cc-pVQZ (X = 4)."""
    return np.asarray(e_qz, float) + (np.asarray(e_qz, float) - np.asarray(e_tz, float)) * 27.0 / 37.0


def _stats(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return {'n': int(len(v)), 'mean': float(v.mean()), 'sd': float(v.std()), 'min': float(v.min()),
            'max': float(v.max())}


# ------------------------------------------------------------------------------------------------ stage
def stage_uv_band_close(run, jobs=None, orca=None):
    from ..dynamics.photo import ensemble_spectrum
    from ..geometry import ch2oo_xyz
    bc, cc = run.cfg['uv_band_close'], run.cfg['compute']
    run.threads()
    t0 = time.time()
    lo, hi = sorted(EV_NM / np.asarray(bc['window_nm'], float))
    tab = run.p('tables', 'uv_spectrum.csv')
    if not tab.exists():
        raise SystemExit(f'{tab} not found: run uv_spectrum (temperatures_K [0, 295]) first')
    d = np.genfromtxt(tab, delimiter=',', names=True)
    temps = [n for n in d.dtype.names if n.startswith('sigma_') and n.endswith('K_cm2') and '_S' not in n]
    res = {'window_nm': list(map(float, bc['window_nm'])), 'window_eV': [lo, hi], 'moments': {}}
    ting = ting_curve()
    if ting is None:
        raise SystemExit('Ting et al. 2014 digitized band not found (data/reference/dawes2015_fig2_ting2014.csv)')
    res['moments']['ting2014_295K'] = band_moments(*ting, lo, hi)
    for n in temps:
        res['moments'][f'model_{n[6:-4]}'] = band_moments(d['E_eV'], d[n], lo, hi)
    mt = res['moments']['ting2014_295K']
    model_key = 'model_295K' if 'model_295K' in res['moments'] else f'model_{temps[0][6:-4]}'
    mm = res['moments'][model_key]
    res['model_key'] = model_key
    for k, v in res['moments'].items():
        run.log(f'{k:16s} <E> {v["mean_eV"]:.3f}  <E>_sigma/E {v["mean_reduced_eV"]:.3f}  sd {v["sd_eV"]:.3f}  '
                f'peak {v["peak_eV"]:.3f}  peak-mean {v["peak_minus_mean_eV"]:+.3f} eV')
    res['moment_miss_eV'] = mm['mean_eV'] - mt['mean_eV']
    res['shape_difference_eV'] = mm['peak_minus_mean_eV'] - mt['peak_minus_mean_eV']
    run.log(f'model ({model_key}) minus Ting: first moment {res["moment_miss_eV"]:+.3f} eV, peak '
            f'{mm["peak_eV"] - mt["peak_eV"]:+.3f} eV, of which shape (peak - mean) {res["shape_difference_eV"]:+.3f}')

    # 2. non-Condon
    z = np.load(run.p('data', 'uv_ensemble.npz'), allow_pickle=False)
    kb = int(z['bright_state'])
    dE, f, X = np.asarray(z['dE'], float), np.asarray(z['f'], float), np.asarray(z['coords'], float)
    g, fb = dE[:, kb - 1], f[:, kb - 1]
    res['non_condon'] = {'mean_gap_eV': float(g.mean()), 'f_weighted_mean_gap_eV': float((g * fb).sum() / fb.sum()),
                         'shift_eV': float((g * fb).sum() / fb.sum() - g.mean())}
    run.log(f'non-Condon: f-weighted bright gap {res["non_condon"]["f_weighted_mean_gap_eV"]:.3f} vs mean '
            f'{g.mean():.3f} eV ({res["non_condon"]["shift_eV"]:+.3f}; already in the model band)')

    # 3. oscillator-strength reweighting from MRCI+Q
    fcj = run.p('results', 'uv_fc_check.json')
    fc = json.loads(fcj.read_text()) if fcj.exists() else None
    tz = str(bc['tz_level'])
    Eg = np.arange(2.4, 6.0, 0.002)
    delta = float(bc['broadening_eV'])
    s0 = ensemble_spectrum(dE, f, Eg, delta)
    s0 = s0[0] if isinstance(s0, tuple) else s0
    m0 = band_moments(Eg, s0, lo, hi)
    res['f_reweighting'] = None
    fcorr = 0.0
    if fc:
        names = fc['coords']
        rows = [r for r in fc['rows'] if np.isfinite(r.get('mrci_f', np.nan)) and np.isfinite(r.get(f'{tz}_qd_f', np.nan))
                and r.get(f'{tz}_qd_f', 0) > 0]
        if len(rows) >= 2:
            Xp = np.array([[r[n] for n in names] for r in rows])
            ratio = np.array([r['mrci_f'] / r[f'{tz}_qd_f'] for r in rows])
            fn, rsd = fit_ratio(Xp, ratio, str(bc['ratio_fit']))
            w = fn(X)
            f2 = f.copy()
            f2[:, kb - 1] = fb * w
            s2 = ensemble_spectrum(dE, f2, Eg, delta)
            s2 = s2[0] if isinstance(s2, tuple) else s2
            m2 = band_moments(Eg, s2, lo, hi)
            fcorr = m2['mean_eV'] - m0['mean_eV']
            res['f_reweighting'] = {'n_points': len(rows), 'ratio': _stats(ratio), 'fit': str(bc['ratio_fit']),
                                    'log_ratio_residual_sd': rsd, 'ensemble_ratio': _stats(w),
                                    'moment_shift_eV': fcorr, 'f_total_before': m0['integral_cm2_eV'] / 1.0975e-16,
                                    'f_total_after': m2['integral_cm2_eV'] / 1.0975e-16,
                                    'note': 'MRCI+Q f / QD-NEVPT2 f in the same basis, applied to the bright state'}
            run.log(f'f reweighting: MRCI+Q/QD f ratio {ratio.mean():.2f} +- {ratio.std():.2f} at {len(rows)} points '
                    f'({bc["ratio_fit"]} fit, residual sd of log {rsd:.2f}); band moment shift {fcorr:+.3f} eV, f in '
                    f'window {m0["integral_cm2_eV"] / 1.0975e-16:.3f} -> {m2["integral_cm2_eV"] / 1.0975e-16:.3f}')
        else:
            run.log('f reweighting skipped: uv_fc_check has no MRCI+Q oscillator strengths paired with ' + tz)
    else:
        run.log('results/uv_fc_check.json not found: gap and f corrections skipped (run uv_fc_check with mrci = true)')

    # 4. QZ points
    qz_rows = []
    if fc and bc.get('qz'):
        ref = W.load_refs(run)
        spec = ref.meta.get('spec')
        fixed = ref.meta.get('fixed', {})
        nel, norb = int(spec['nelecas']), int(spec['ncas'])
        qb = str(bc['qz_basis'])
        qk = level_name(nel, norb, qb)
        nroots = int(fc.get('nroots', 4))
        pts = fc['rows'][:int(bc['qz_points'])]
        exe = AU._orca_exe(run, orca or cc.get('orca') or run.cfg['audit'].get('orca') or None)
        wd = run.p('data', 'uv_band_close')
        wd.mkdir(exist_ok=True)
        maxcore = int(bc['maxcore'])
        jobs = int(jobs or bc.get('jobs') or cc['jobs'])
        tasks = []
        for r in pts:
            kw = {W.KW.get(k, k.lower()): float(v) for k, v in fixed.items()}
            kw.update({W.KW[n]: float(r[n]) for n in fc['coords']})
            atoms = ch2oo_xyz(**kw)
            i = int(r['point'])
            nm = f'p{i:03d}_{qk}'
            if not (wd / f'{nm}.inp').exists():
                (wd / f'{nm}.inp').write_text(cas_input(atoms, spec, nel, norb, qb, nroots, maxcore))
            tasks.append((i, 'qd', nm))
            if bc.get('qz_mrci'):
                nm = f'p{i:03d}_mrci_{qk.split("_", 1)[1]}'
                if not (wd / f'{nm}.inp').exists():
                    (wd / f'{nm}.inp').write_text(mrci_input(atoms, spec, nel, norb, qb, nroots, maxcore))
                tasks.append((i, 'mrci', nm))
        check = {'qd': lambda p: parse_cas(p, nroots), 'mrci': parse_mrci}
        run.log(f'{len(pts)} points x {qb}: QD-NEVPT2 ({nel},{norb})' + (' + MRCI+Q' if bc.get('qz_mrci') else '')
                + f' = {len(tasks)} ORCA runs ({sum((wd / f"{t[2]}.out").exists() for t in tasks)} outputs exist), '
                f'{jobs} parallel, maxcore {maxcore} MB; ORCA {exe}')
        # QD first (fast), MRCI after
        tasks.sort(key=lambda t: (t[1] != 'qd', t[0]))
        done = 0
        with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
            futs = {ex.submit(_run, exe, wd, t[2], float(bc['timeout_s']), check[t[1]]): t for t in tasks}
            for fu in cf.as_completed(futs):
                fu.result()
                done += 1
                t = futs[fu]
                run.log(f'  {done}/{len(tasks)} {t[2]} ({(time.time() - t0) / 60:.1f} min)')
        for r in pts:
            i = int(r['point'])
            row = {'point': i, **{n: r[n] for n in fc['coords']}, 'model_gap_eV': r['model_gap_eV'],
                   'qd_tz_gap_eV': r.get(f'{tz}_qd_gap_eV'), 'mrci_tz_gap_eV': r.get('mrci_q_gap_eV'),
                   'mrci_tz_f': r.get('mrci_f'), 'qd_tz_f': r.get(f'{tz}_qd_f')}
            o = parse_cas(wd / f'p{i:03d}_{qk}.out', nroots)
            row['qd_qz_gap_eV'], row['qd_qz_f'] = (bright_gap(o, 'qd', kb)[:2] if o else (None, None))
            if bc.get('qz_mrci'):
                o = parse_mrci(wd / f'p{i:03d}_mrci_{qk.split("_", 1)[1]}.out')
                if o:
                    q = mrci_bright(o, kb)
                    row['mrci_qz_gap_eV'], row['mrci_qz_f'] = q[0], q[3]
            row = {k: (float(v) if isinstance(v, (int, float, np.floating)) and k != 'point' else v)
                   for k, v in row.items()}
            if row.get('qd_qz_gap_eV') is not None and row.get('qd_tz_gap_eV') is not None:
                row['qd_cbs_gap_eV'] = float(cbs_x3(row['qd_tz_gap_eV'], row['qd_qz_gap_eV']))
            if row.get('mrci_qz_gap_eV') is not None and row.get('mrci_tz_gap_eV') is not None:
                row['mrci_cbs_gap_eV'] = float(cbs_x3(row['mrci_tz_gap_eV'], row['mrci_qz_gap_eV']))
            qz_rows.append(row)
        res['qz_points'] = qz_rows

    # 5. budget
    budget = {}
    if fc:
        allrows = fc['rows']
        m_tz = [r['mrci_q_gap_eV'] - r['model_gap_eV'] for r in allrows if np.isfinite(r.get('mrci_q_gap_eV', np.nan))]
        budget['mrci_tz_minus_model'] = _stats(m_tz)
        budget['qd_tz_minus_model'] = _stats([r[f'{tz}_qd_gap_eV'] - r['model_gap_eV'] for r in allrows
                                              if np.isfinite(r.get(f'{tz}_qd_gap_eV', np.nan))])
        best, how = None, 'MRCI+Q/cc-pVTZ minus model (all uv_fc_check points)'
        if budget['mrci_tz_minus_model']:
            best = budget['mrci_tz_minus_model']['mean']
        if qz_rows:
            d_qd = [r['qd_cbs_gap_eV'] - r['qd_tz_gap_eV'] for r in qz_rows if 'qd_cbs_gap_eV' in r]
            d_mr = [r['mrci_cbs_gap_eV'] - r['model_gap_eV'] for r in qz_rows if 'mrci_cbs_gap_eV' in r]
            budget['qd_cbs_minus_tz'] = _stats(d_qd)
            budget['mrci_cbs_minus_model'] = _stats(d_mr)
            if len(d_mr) >= 2:
                best, how = budget['mrci_cbs_minus_model']['mean'], 'MRCI+Q/CBS(TZ,QZ) minus model'
            elif d_qd and best is not None:
                best, how = best + float(np.mean(d_qd)), 'MRCI+Q/TZ minus model + (QD-NEVPT2 CBS - TZ)'
        budget['gap_correction_eV'] = best
        budget['gap_correction_from'] = how
    budget['f_correction_eV'] = fcorr
    if budget.get('gap_correction_eV') is not None:
        pred = mm['mean_eV'] + budget['gap_correction_eV'] + fcorr
        miss = pred - mt['mean_eV']
        budget.update({'model_moment_eV': mm['mean_eV'], 'predicted_moment_eV': pred, 'ting_moment_eV': mt['mean_eV'],
                       'remaining_miss_eV': miss, 'stop_eV': float(bc['stop_eV']),
                       'decision': ('closed: within the electronic-structure uncertainty; stop band work'
                                    if abs(miss) < float(bc['stop_eV']) else
                                    'open: remaining miss is larger than stop_eV (see packages 3 and 5)')})
        run.log(f'budget: model {model_key} moment {mm["mean_eV"]:.3f} + gap {budget["gap_correction_eV"]:+.3f} '
                f'({how}) + f {fcorr:+.3f} = {pred:.3f} eV vs Ting {mt["mean_eV"]:.3f}: miss {miss:+.3f} eV -> '
                f'{budget["decision"]}')
    res['budget'] = budget
    res['minutes'] = (time.time() - t0) / 60
    run.p('results', 'uv_band_close.json').write_text(json.dumps(res, indent=1, default=float))
    keys = ['model_moment_eV', 'gap_correction_eV', 'f_correction_eV', 'predicted_moment_eV', 'ting_moment_eV',
            'remaining_miss_eV']
    run.p('tables', 'uv_band_close_budget.csv').write_text(
        'item,eV\n' + ''.join(f'{k},{budget[k]:.4f}\n' for k in keys if budget.get(k) is not None))
    _figure(run, d, temps, ting, lo, hi, budget, res)
    run.log(f'wrote results/uv_band_close.json, tables/uv_band_close_budget.csv, figures/UVBC1_band_close.png '
            f'({res["minutes"]:.1f} min)')
    return res


def _figure(run, d, temps, ting, lo, hi, budget, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ting[0], ting[1] * 1e17, 'k', lw=1.8, label='Ting et al. 2014 (295 K)')
    for n in temps:
        ax.plot(d['E_eV'], d[n] * 1e17, lw=1, label=f'model {n[6:-4]}')
    shift = (budget.get('gap_correction_eV') or 0.0) + (budget.get('f_correction_eV') or 0.0)
    key = 'sigma_295K_cm2' if 'sigma_295K_cm2' in d.dtype.names else temps[0]
    if shift:
        ax.plot(d['E_eV'] + shift, d[key] * 1e17, 'r--', lw=1.2, label=f'model {key[6:-4]} {shift:+.3f} eV (budget)')
    for k, c in (('ting2014_295K', 'k'), (res['model_key'], 'C1')):
        ax.axvline(res['moments'][k]['mean_eV'], color=c, ls=':', lw=0.8)
    if budget.get('predicted_moment_eV'):
        ax.axvline(budget['predicted_moment_eV'], color='r', ls=':', lw=0.8)
    ax.axvspan(lo, hi, color='0.95', zorder=0)
    ax.set(xlabel='photon energy (eV)', ylabel='sigma (1e-17 cm^2)', xlim=(2.4, 5.2))
    t = f'first moments (dotted); miss {budget["remaining_miss_eV"]:+.3f} eV' if budget.get('remaining_miss_eV') is not None else 'first moments (dotted)'
    ax.set_title(t, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVBC1_band_close.png'), dpi=150)
    plt.close(fig)
