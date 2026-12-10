"""UV band of CH2OO, steps 7-8: the nuclear-ensemble absorption spectrum and surface hopping from the bright state.

Both stages run in an energy run folder after tdm_fit (they need models/tdm_<kind>.pt and results/uv_states.json):

    python -m diabml.workflow.ch2oo uv_spectrum RUN            # Wigner ensemble -> UV band vs Ting/Beames/Sheps
    python -m diabml.workflow.ch2oo uv_fssh     RUN --jobs 6   # FSSH at the [uv_dyn] wavelengths -> O(1D) TKER, beta

uv_spectrum  The S0 minimum of one ensemble member's matrix ([uv] member) on the restrained planar molecule, its
             normal modes, and n_samples geometries and velocities from the harmonic v = 0 Wigner distribution. At
             each: the model's vertical energies and the transition moments mu_0k from models/tdm_<tdm_kind>.pt
             (through the energy model's eigenvectors when tdm_kind = diabatic), f_0k, and mu_0k rotated into the
             sample's Cartesian frame (kept for the anisotropy). The cross section is the Gaussian-broadened sum
             (diabml.dynamics.photo.ensemble_spectrum), in absolute units, compared with the digitized Ting 2014
             band (scaled to sigma(340 nm) = 1.23e-17 cm^2) and the Beames 2012 and Sheps 2013 shapes. Reported:
             peak, FWHM, peak cross section and f over the band, and the shift that puts the computed peak on the
             experimental one (used by uv_fssh with align = "peak").
             -> data/uv_ensemble.npz, results/uv_spectrum.json, tables/uv_spectrum.csv, figures/UV5_spectrum.png
uv_fssh      For each wavelength in [uv_dyn] wavelengths_nm: initial conditions are ensemble members whose bright-
             state vertical energy is within window_eV of the photon energy (minus the alignment shift), drawn with
             probability proportional to f; FSSH on the same matrix (diabml.dynamics.photo.run_fssh) until r(O-O)
             passes r_diss or t_max. Parallel over trajectories (jobs processes, one thread each) and resumable
             (data/fssh.jsonl, one line per finished trajectory).
             Reported per wavelength: dissociation yield and time, final states and the diabatic structure they
             end in, populations against time, TKER distribution (cm-1), TKER / E_avl, and
             beta = 2 <P2(cos chi)> with chi the angle between mu_0B(t = 0) and the O recoil velocity; compared
             with Vansco et al. 2017 (beta 0.93(4), chi 37(1) deg, TKER / E_avl 0.43(3), TKER at 389 and 417 nm).
             -> results/uv_fssh.json, tables/uv_fssh.csv, figures/UV6_fssh_populations.png, UV7_fssh_tker.png

Caveats, also printed in the results: the dynamics is planar (A' states only, no out-of-plane motion); classical
nuclei carry the sampled zero-point energy, so E_avl and TKER include it; FSSH runs on one ensemble member's matrix,
whose couplings are those of the model (exactly diabatic only if the matrix is).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from . import ch2oo as W
from .uv import STRUCT, _member, _model, _uv, bright_state

EV_NM = 1239.84198
EV_CM = 8065.543937
REF_DIR = Path(__file__).resolve().parents[2] / 'data' / 'reference'
EXP = {'peak_nm': 335.0, 'beta': 0.93, 'beta_unc': 0.04, 'chi_deg': 37.0, 'tker_fraction': 0.43,
       'tker_fraction_unc': 0.03, 'tker_mean_cm': {389: 3800.0, 417: 3400.0}, 'D0_kcal': 49.0}


def _dyn(run):
    return run.cfg['uv_dyn']


def _photo_surface(run, ref=None):
    from ..dynamics.photo import PhotoSurface
    ref = ref or W.load_refs(run)
    uc = _uv(run)
    model = _member(_model(run), int(uc['member']))
    return PhotoSurface(model, ref.coord_names, ref.meta.get('fixed', {}), n_states=int(uc['n_states'])), ref


# ------------------------------------------------------------------------------------------------ experiment
def experimental_bands():
    """Digitized bands: {'ting2014': (nm, sigma cm^2), 'beames2012': (nm, relative), 'sheps2013': ...}."""
    from ..digitize import absolute_scale
    out = {}
    for key in ('ting2014', 'beames2012', 'sheps2013'):
        p = REF_DIR / f'dawes2015_fig2_{key}.csv'
        if not p.exists():
            continue
        d = np.loadtxt(p, delimiter=',', skiprows=1, comments='#', usecols=(0, 1))
        d = d[np.argsort(d[:, 0])]
        y = absolute_scale(d[:, 0], d[:, 1]) if key == 'ting2014' else d[:, 1]
        out[key] = (d[:, 0], y)
    return out


# ------------------------------------------------------------------------------------------------ uv_spectrum
def stage_uv_spectrum(run):
    from ..dynamics.photo import band_stats, ensemble_spectrum, oscillator_strength, wigner_ensemble
    from ..tdm import DEBYE, eigenvectors, load_tdm
    run.threads()
    uc, dc = _uv(run), _dyn(run)
    ps, ref = _photo_surface(run)
    kind = dc['tdm_kind']
    tpath = run.p('models', f'tdm_{kind}.pt')
    if not tpath.exists():
        raise SystemExit(f'{tpath} not found: run tdm_fit first')
    tdm = load_tdm(tpath)
    kb = bright_state(run)
    ns = ps.n_states
    t0 = time.time()
    R0 = ps.minimize()
    x0 = ps.coords(R0)
    run.log(f'S0 minimum of {uc["model"]} member {uc["member"]}: '
            + ', '.join(f'{n} {v:.3f}' for n, v in zip(ps.names, x0)))
    rng = np.random.default_rng(int(dc['seed']))
    ens = wigner_ensemble(ps, R0, int(dc['n_samples']), rng, min_cm=float(dc['min_cm']))
    run.log(f'Wigner ensemble: {dc["n_samples"]} samples, modes ' + ', '.join(f'{v:.0f}' for v in ens['sampled_cm'])
            + f' cm-1, harmonic ZPE {ens["zpe_eV"]:.3f} eV (restrained C-H frame modes included)')
    X, E, U = ps.batch(ens['positions'])
    if kind == 'diabatic':
        Ue = eigenvectors(ps.model, X)
        MU = tdm.adiabatic(X, Ue)
    else:
        MU = tdm.adiabatic(X)
    dE = E[:, 1:ns] - E[:, [0]]
    mu0 = MU[:, 0, 1:ns, :]                                              # (N, ns - 1, 2) a.u.
    f = oscillator_strength(dE, mu0)
    mu_lab = np.zeros((len(X), ns - 1, 3))
    for i in range(len(X)):
        Rot = ps.lab_frame(X[i], ens['positions'][i])
        mu_lab[i] = np.c_[mu0[i], np.zeros(ns - 1)] @ Rot.T
    lo, hi = ref.coords.min(0), ref.coords.max(0)
    inside = np.all((X >= lo) & (X <= hi), 1)
    run.log(f'{inside.mean() * 100:.1f} % of the samples inside the range of the reference data')
    Eg = np.arange(float(dc['E_min_eV']), float(dc['E_max_eV']), 0.002)
    delta = float(dc['broadening_eV'])
    sig_k = np.array([ensemble_spectrum(dE[:, j], f[:, j], Eg, delta) for j in range(ns - 1)])
    sig = sig_k.sum(0)
    st = band_stats(Eg, sig)
    shift = EV_NM / EXP['peak_nm'] - st['peak_eV']
    res = {'model': uc['model'], 'member': int(uc['member']), 'tdm_kind': kind, 'bright_state': kb,
           'n_samples': int(len(X)), 'broadening_eV': delta, 'minimum': dict(zip(ps.names, map(float, x0))),
           'zpe_eV': ens['zpe_eV'], 'sampled_modes_cm': ens['sampled_cm'].tolist(),
           'inside_data_fraction': float(inside.mean()), 'band': st,
           'per_state_f_mean': {f'S{k}': float(f[:, k - 1].mean()) for k in range(1, ns)},
           'bright_vertical_eV': {'mean': float(dE[:, kb - 1].mean()), 'sd': float(dE[:, kb - 1].std())},
           'bright_mu_debye_mean': float(np.linalg.norm(mu0[:, kb - 1], axis=-1).mean() * DEBYE),
           'shift_to_experiment_eV': float(shift),
           'experiment': {'peak_nm': EXP['peak_nm'], 'source': 'Beames et al. 2012 (jet-cooled)'}}
    exp = experimental_bands()
    if 'ting2014' in exp:
        lam, sy = exp['ting2014']
        Ee = EV_NM / lam
        o = np.argsort(Ee)
        f_exp = float(np.trapezoid(sy[o], Ee[o]) / 1.0975e-16)
        sel = (Eg >= Ee.min()) & (Eg <= Ee.max())
        res['ting2014'] = {'peak_nm': float(lam[np.argmax(sy)]), 'sigma_peak_cm2': float(sy.max()),
                           'f_over_digitized_range': f_exp,
                           'range_nm': [float(lam.min()), float(lam.max())],
                           'model_f_same_range': float(np.trapezoid(sig[sel], Eg[sel]) / 1.0975e-16),
                           'model_sigma_340nm_cm2': float(np.interp(EV_NM / 340.0, Eg, sig)),
                           'model_shifted_sigma_340nm_cm2': float(np.interp(EV_NM / 340.0 - shift, Eg, sig))}
    run.log(f'band: peak {st["peak_eV"]:.3f} eV ({st["peak_nm"]:.0f} nm), FWHM {st["fwhm_eV"]:.2f} eV, '
            f'sigma_max {st["sigma_peak_cm2"]:.2e} cm^2, f {st["f_integrated"]:.3f}; experiment peak 335 nm '
            f'(shift {shift:+.3f} eV to match)')
    if 'ting2014' in res:
        t = res['ting2014']
        run.log(f'Ting 2014 (digitized, {t["range_nm"][0]:.0f}-{t["range_nm"][1]:.0f} nm): peak {t["peak_nm"]:.0f} nm, '
                f'sigma {t["sigma_peak_cm2"]:.2e} cm^2, f {t["f_over_digitized_range"]:.3f}; model over the same '
                f'range f {t["model_f_same_range"]:.3f}')
    np.savez_compressed(run.p('data', 'uv_ensemble.npz'), positions=ens['positions'], velocities=ens['velocities'],
                        coords=X, dE=dE, f=f, mu0_au=mu0, mu_lab_au=mu_lab, R0=R0, names=np.array(ps.names),
                        freq_cm=ens['freq_cm'], inside=inside, bright_state=kb, shift_eV=shift)
    run.p('results', 'uv_spectrum.json').write_text(json.dumps(res, indent=1))
    hdr = 'E_eV,nm,sigma_cm2,' + ','.join(f'sigma_S{k}_cm2' for k in range(1, ns))
    np.savetxt(run.p('tables', 'uv_spectrum.csv'), np.c_[Eg, EV_NM / Eg, sig, sig_k.T], delimiter=',', header=hdr,
               comments='')
    _figure_spectrum(run, Eg, sig, sig_k, shift, exp, X, dE[:, kb - 1], f[:, kb - 1], ps.names, kb)
    run.log(f'wrote data/uv_ensemble.npz, results/uv_spectrum.json, tables/uv_spectrum.csv, '
            f'figures/UV5_spectrum.png ({time.time() - t0:.0f} s)')


def _figure_spectrum(run, Eg, sig, sig_k, shift, exp, X, dEb, fb, names, kb):
    plt = W._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    lam = EV_NM / Eg
    a = ax[0]
    a.plot(lam, sig * 1e17, color='#3D2C58', lw=2.2, label='model (nuclear ensemble)')
    a.plot(EV_NM / (Eg + shift), sig * 1e17, color='#3D2C58', lw=1.2, ls='--',
           label=f'model shifted {shift:+.2f} eV')
    if len(sig_k) > 1:
        for j, s in enumerate(sig_k):
            if j + 1 != kb and s.max() > 0.02 * sig.max():
                a.plot(lam, s * 1e17, lw=1, alpha=0.6, label=f'S0→S{j + 1}')
    if 'ting2014' in exp:
        l, y = exp['ting2014']
        a.plot(l, y * 1e17, color='k', lw=1.5, label='Ting 2014 (absolute)')
        ymax = y.max()
        for key, col in (('beames2012', '#C8873A'), ('sheps2013', '#2E9A6B')):
            if key in exp:
                l2, y2 = exp[key]
                a.plot(l2, y2 / y2.max() * ymax * 1e17, 'o', ms=3, color=col, label=f'{key[:-4].title()} '
                       f'{key[-4:]} (scaled to Ting peak)')
    a.set_xlim(250, 480)
    a.set_xlabel('wavelength (nm)')
    a.set_ylabel('σ (10⁻¹⁷ cm²)')
    a.legend(fontsize=8)
    a.set_title('B–X band of CH₂OO')
    b = ax[1]
    i = names.index('r_OO') if 'r_OO' in names else 0
    sc = b.scatter(X[:, i], dEb, c=fb, s=6, cmap='viridis')
    fig.colorbar(sc, ax=b, label=f'f(S0→S{kb})')
    b.set_xlabel(f'{names[i]} (Å)')
    b.set_ylabel(f'vertical energy S{kb} (eV)')
    b.set_title('Wigner samples: reflection of the ground-state spread')
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UV5_spectrum.png'))
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ uv_fssh
_W = {}


def _worker_init(run_path):
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    run = W.Run(run_path)
    ps, _ = _photo_surface(run)
    _W.update(ps=ps, dc=_dyn(run))


def _worker(task):
    from ..dynamics.photo import run_fssh
    ps, dc = _W['ps'], _W['dc']
    rng = np.random.default_rng(task['seed'])
    o = run_fssh(ps, np.array(task['R']), np.array(task['V']), task['state'], dt=float(dc['dt_fs']),
                 t_max=float(dc['t_max_fs']), r_diss=float(dc['r_diss']), decoherence=float(dc['decoherence']),
                 rng=rng, every=int(dc['record_every']), reverse_frustrated=bool(dc['reverse_frustrated']))
    rec = o.pop('record')
    o['record'] = {k: np.asarray(v).tolist() for k, v in rec.items()}
    return {**{k: task[k] for k in ('id', 'wavelength_nm', 'sample', 'seed', 'state', 'E_photon_model_eV')}, **o}


def _initial_conditions(z, E_ph, window, n, kb, rng):
    """Indices of ensemble samples to start from: |dE_0B - E_ph| < window, drawn with probability ~ f (with
    replacement). The window doubles until it holds at least 20 samples."""
    dE, f = z['dE'][:, kb - 1], z['f'][:, kb - 1]
    w = float(window)
    for _ in range(8):
        cand = np.where(np.abs(dE - E_ph) < w)[0]
        if len(cand) >= 20:
            break
        w *= 2
    if len(cand) == 0:
        return np.array([], int), w
    p = f[cand] / f[cand].sum()
    return rng.choice(cand, size=n, replace=True, p=p), w


def stage_uv_fssh(run, jobs=None):
    dc, uc = _dyn(run), _uv(run)
    zpath = run.p('data', 'uv_ensemble.npz')
    if not zpath.exists():
        raise SystemExit(f'{zpath} not found: run uv_spectrum first')
    z = np.load(zpath, allow_pickle=False)
    kb = int(z['bright_state'])
    shift = float(z['shift_eV']) if dc['align'] == 'peak' else 0.0
    rng = np.random.default_rng(int(dc['seed']))
    tasks = []
    for lam in dc['wavelengths_nm']:
        E_ph = EV_NM / float(lam) - shift
        idx, w = _initial_conditions(z, E_ph, dc['window_eV'], int(dc['n_traj']), kb, rng)
        run.log(f'{lam} nm: photon {EV_NM / float(lam):.3f} eV, on the model scale {E_ph:.3f} eV '
                f'(align = {dc["align"]}, shift {shift:+.3f} eV); {len(set(idx.tolist()))} distinct starts within '
                f'{w:.3f} eV')
        for j, i in enumerate(idx):
            tasks.append({'id': f'{lam}_{j}', 'wavelength_nm': float(lam), 'sample': int(i),
                          'seed': int(dc['seed']) * 100003 + j + int(lam) * 1009, 'state': kb,
                          'E_photon_model_eV': float(E_ph),
                          'R': z['positions'][i].tolist(), 'V': z['velocities'][i].tolist()})
    out = run.p('data', 'fssh.jsonl')
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['id']] = r
    todo = [t for t in tasks if t['id'] not in done]
    jobs = int(jobs or dc['jobs'])
    run.log(f'{len(tasks)} trajectories ({len(done)} already done), {jobs} processes, dt {dc["dt_fs"]} fs, '
            f't_max {dc["t_max_fs"]} fs, dissociated at r_OO > {dc["r_diss"]} Å')
    t0 = time.time()
    if todo:
        ctx = mp.get_context('spawn')
        with ctx.Pool(jobs, initializer=_worker_init, initargs=(str(run.path),)) as pool, open(out, 'a') as fh:
            for n, r in enumerate(pool.imap_unordered(_worker, todo), 1):
                fh.write(json.dumps(r, default=float) + '\n'); fh.flush()
                done[r['id']] = r
                if n % max(1, len(todo) // 20) == 0 or n == len(todo):
                    run.log(f'  {n}/{len(todo)} trajectories ({time.time() - t0:.0f} s)')
    results = [done[t['id']] for t in tasks if t['id'] in done]
    summary = analyse_fssh(run, results, z, kb)
    run.p('results', 'uv_fssh.json').write_text(json.dumps(summary, indent=1, default=float))
    _figures_fssh(run, results, summary, z)
    run.log('wrote results/uv_fssh.json, tables/uv_fssh.csv, figures/UV6_fssh_populations.png, UV7_fssh_tker.png')


def _asymptotes(ps, z):
    """Model energies of every state with the O atom removed (r_OO = 8 A) at the S0 minimum's other coordinates."""
    import torch
    x = np.array(ps.coords(z['R0']), float)
    x[ps.names.index('r_OO')] = 8.0
    with torch.no_grad():
        M = ps.model.matrix(x[None])
        M = M.detach().numpy() if hasattr(M, 'detach') else np.asarray(M)
    return np.linalg.eigvalsh(M)[0]


def _end_character(ps, results):
    """Dominant diabatic structure of the final active state at the end geometry of each dissociated trajectory."""
    import torch
    out = []
    for r in results:
        if r.get('outcome') != 'dissociated':
            out.append(None)
            continue
        x = np.array(r['coords_end'], float)
        with torch.no_grad():
            M = ps.model.matrix(x[None])
            M = M.detach().numpy() if hasattr(M, 'detach') else np.asarray(M)
        _, V = np.linalg.eigh(M[0])
        w = V[:, r['state']] ** 2
        out.append(STRUCT[int(np.argmax(w))] if len(w) == len(STRUCT) else f'structure {int(np.argmax(w))}')
    return out


def analyse_fssh(run, results, z, kb):
    dc = _dyn(run)
    ps, _ = _photo_surface(run)
    Easym = _asymptotes(ps, z)
    chars = _end_character(ps, results)
    mu = z['mu_lab_au'][:, kb - 1, :]
    summ = {'bright_state': kb, 'align': dc['align'], 'asymptote_eV': Easym.tolist(),
            'caveats': ['planar dynamics (A\' states only)', 'classical nuclei carry the sampled zero-point energy '
                        '(E_avl and TKER include it)', 'FSSH on one ensemble member\'s matrix'],
            'experiment': {'beta': [EXP['beta'], EXP['beta_unc']], 'chi_deg': EXP['chi_deg'],
                           'tker_fraction': [EXP['tker_fraction'], EXP['tker_fraction_unc']],
                           'tker_mean_cm': EXP['tker_mean_cm'], 'source': 'Vansco, Li, Lester, JCP 147, 013907 (2017)'},
            'wavelengths': {}}
    rows = []
    for lam in dc['wavelengths_nm']:
        rs = [(r, c) for r, c in zip(results, chars) if abs(r['wavelength_nm'] - float(lam)) < 1e-9]
        if not rs:
            continue
        n = len(rs)
        diss = [(r, c) for r, c in rs if r['outcome'] == 'dissociated' and not r['unstable']]
        st = {}
        for r, c in diss:
            st[f'S{r["state"]}'] = st.get(f'S{r["state"]}', 0) + 1
        ch = {}
        for r, c in diss:
            ch[c] = ch.get(c, 0) + 1
        tker = np.array([r['tker_eV'] for r, _ in diss])
        Eavl = np.array([r['E_tot'] - Easym[r['state']] for r, _ in diss])
        cosx = []
        for r, _ in diss:
            m = mu[r['sample']]
            u = np.array(r['recoil'])
            cosx.append(abs(float(m @ u)) / (np.linalg.norm(m) + 1e-30))
        cosx = np.array(cosx)
        # where the anisotropy comes from: the moment's angle to the initial O-O bond, and the recoil's
        oo_mu, oo_rec = [], []
        for r, _ in diss:
            R = z['positions'][r['sample']]
            b_ = (R[2] - R[1]) / np.linalg.norm(R[2] - R[1])
            m = mu[r['sample']]
            oo_mu.append(np.degrees(np.arccos(min(1.0, abs(float(m @ b_)) / (np.linalg.norm(m) + 1e-30)))))
            oo_rec.append(np.degrees(np.arccos(min(1.0, abs(float(np.array(r['recoil']) @ b_))))))
        P2 = 0.5 * (3 * cosx ** 2 - 1) if len(cosx) else np.array([])
        beta = 2 * P2.mean() if len(P2) else np.nan
        beta_se = 2 * P2.std(ddof=1) / np.sqrt(len(P2)) if len(P2) > 1 else np.nan
        hops = [len(r['hops']) for r, _ in rs]
        w = {'n_traj': n, 'dissociated': len(diss), 'unstable': int(sum(r['unstable'] for r, _ in rs)),
             'bound_at_t_max': int(sum(r['outcome'] == 'bound' for r, _ in rs)),
             'final_states': st, 'end_structure': ch,
             't_diss_fs': {'mean': float(np.mean([r['t_end'] for r, _ in diss])) if diss else None,
                           'median': float(np.median([r['t_end'] for r, _ in diss])) if diss else None},
             'hops_per_traj': float(np.mean(hops)), 'frustrated_per_traj': float(np.mean([r['frustrated'] for r, _ in rs])),
             'energy_drift_eV_max': float(np.max([abs(r['drift_eV']) for r, _ in rs])),
             'tker_cm': ({'mean': float(tker.mean() * EV_CM), 'sd': float(tker.std() * EV_CM),
                          'median': float(np.median(tker) * EV_CM)} if len(tker) else None),
             'Eavl_cm_mean': float(Eavl.mean() * EV_CM) if len(Eavl) else None,
             'tker_fraction': float(np.mean(tker / np.maximum(Eavl, 1e-6))) if len(tker) else None,
             'beta': float(beta), 'beta_se': float(beta_se),
             'chi_deg_from_beta': (float(np.degrees(np.arccos(np.sqrt(np.clip((beta + 1) / 3, 0, 1)))))
                                   if np.isfinite(beta) else None),
             'chi_deg_median': float(np.degrees(np.arccos(np.median(cosx)))) if len(cosx) else None,
             'mu_to_OO_deg_median': float(np.median(oo_mu)) if oo_mu else None,
             'recoil_to_OO_deg_median': float(np.median(oo_rec)) if oo_rec else None}
        summ['wavelengths'][str(lam)] = w
        rows.append([float(lam), n, len(diss), w['t_diss_fs']['mean'] or np.nan,
                     w['tker_cm']['mean'] if w['tker_cm'] else np.nan, w['tker_fraction'] or np.nan, beta, beta_se,
                     w['hops_per_traj']])
        run.log(f'{lam} nm: {len(diss)}/{n} dissociated (mean {w["t_diss_fs"]["mean"] or float("nan"):.0f} fs), '
                f'final {st}, end structure {ch}; TKER '
                + (f'{w["tker_cm"]["mean"]:.0f} ± {w["tker_cm"]["sd"]:.0f} cm-1, TKER/E_avl {w["tker_fraction"]:.2f}'
                   if w['tker_cm'] else 'n/a')
                + f'; beta {beta:.2f} ± {beta_se:.2f} (experiment 0.93 ± 0.04); hops/traj {w["hops_per_traj"]:.1f}; '
                  f'max drift {w["energy_drift_eV_max"] * 1000:.0f} meV')
    np.savetxt(run.p('tables', 'uv_fssh.csv'), np.array(rows, float), delimiter=',', comments='',
               header='wavelength_nm,n_traj,dissociated,t_diss_mean_fs,tker_mean_cm,tker_fraction,beta,beta_se,'
                      'hops_per_traj')
    return summ


def _figures_fssh(run, results, summ, z):
    plt = W._mpl()
    lams = [float(l) for l in summ['wavelengths']]
    if not lams:
        return
    fig, ax = plt.subplots(1, len(lams), figsize=(5.2 * len(lams), 4), squeeze=False)
    tg = np.arange(0, float(_dyn(run)['t_max_fs']) + 1e-9, 1.0)
    for a, lam in zip(ax[0], lams):
        rs = [r for r in results if abs(r['wavelength_nm'] - lam) < 1e-9]
        ns = len(rs[0]['record']['pop'][0])
        occ = np.zeros((len(tg), ns + 1))
        for r in rs:
            t = np.array(r['record']['t'])
            s = np.array(r['record']['state'])
            j = np.clip(np.searchsorted(t, tg, side='right') - 1, 0, len(t) - 1)
            after = tg > t[-1]
            sj = np.where(after, ns if r['outcome'] == 'dissociated' else s[-1], s[j])
            occ[np.arange(len(tg)), sj] += 1
        occ /= len(rs)
        for k in range(ns):
            a.plot(tg, occ[:, k], label=f'S{k}')
        a.plot(tg, occ[:, ns], 'k--', label='dissociated')
        a.set_title(f'{lam:g} nm ({len(rs)} trajectories)')
        a.set_xlabel('t (fs)')
        a.set_ylabel('fraction')
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UV6_fssh_populations.png'))
    plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for lam in lams:
        tk = [r['tker_eV'] * EV_CM for r in results if abs(r['wavelength_nm'] - lam) < 1e-9
              and r['outcome'] == 'dissociated' and not r['unstable']]
        if tk:
            ax[0].hist(tk, bins=20, histtype='step', lw=1.8, density=True, label=f'{lam:g} nm')
    for lam, v in EXP['tker_mean_cm'].items():
        ax[0].axvline(v, ls=':', color='grey')
        ax[0].text(v, ax[0].get_ylim()[1] * 0.5, f' Vansco 2017, {lam} nm ', fontsize=8, color='grey', rotation=90,
                   ha='right', va='center')
    ax[0].set_xlabel('TKER (cm⁻¹)')
    ax[0].set_ylabel('density')
    ax[0].legend(fontsize=8)
    be = [summ['wavelengths'][k]['beta_se'] for k in summ['wavelengths']]
    bb = [summ['wavelengths'][k]['beta'] for k in summ['wavelengths']]
    ax[1].errorbar(lams, bb, yerr=be, fmt='o', label='FSSH')
    ax[1].axhspan(EXP['beta'] - EXP['beta_unc'], EXP['beta'] + EXP['beta_unc'], color='grey', alpha=0.3,
                  label='Vansco 2017')
    ax[1].set_ylim(-1, 2)
    ax[1].set_xlabel('wavelength (nm)')
    ax[1].set_ylabel('β (O(¹D))')
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UV7_fssh_tker.png'))
    plt.close(fig)
