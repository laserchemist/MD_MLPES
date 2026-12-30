"""UV band of CH2OO, steps 7-8: the nuclear-ensemble absorption spectrum and surface hopping from the bright state.

Code family: Lys (UV band and surface hopping); see docs/code_names.md.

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
EXP = {'D0_eV': 49.0 * 0.0433641, 'peak_nm': 335.0, 'beta': 0.93, 'beta_unc': 0.04, 'chi_deg': 37.0, 'tker_fraction': 0.43,
       'tker_fraction_unc': 0.03, 'tker_mean_cm': {389: 3800.0, 417: 3400.0}, 'D0_kcal': 49.0}


def _dyn(run):
    return run.cfg['uv_dyn']


def _photo_surface(run, ref=None):
    from ..dynamics.photo import PhotoSurface
    ref = ref or W.load_refs(run)
    uc = _uv(run)
    model = _member(_model(run), int(uc['member']))
    return PhotoSurface(model, ref.coord_names, ref.meta.get('fixed', {}), n_states=int(uc['n_states']),
                        damp_dihedral=bool(_dyn(run).get('damp_dihedral', False)),
                        twist_k=_opt_float(_dyn(run).get('twist_k')), wag_k=_opt_float(_dyn(run).get('wag_k')),
                        state_twist=_state_twist(_dyn(run))), ref


def _state_twist(dc):
    near = list(dc.get('state_twist_near') or [])
    if not near:
        return None
    return {'near': near, 'far': list(dc.get('state_twist_far') or [0.0] * len(near)),
            'switch_A': float(dc.get('state_twist_switch_A', 2.0)), 'width_A': float(dc.get('state_twist_width_A', 0.15))}


def _opt_float(v):
    """Config value -> float, or None for unset (None, '' or a negative number: the old default restraint)."""
    if v is None or v == '':
        return None
    v = float(v)
    return None if v < 0 else v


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
def _tdm_model(run):
    from ..tdm import load_tdm
    kind = _dyn(run)['tdm_kind']
    tpath = run.p('models', f'tdm_{kind}.pt')
    if not tpath.exists():
        raise SystemExit(f'{tpath} not found: run tdm_fit first')
    return kind, load_tdm(tpath)


def vertical_properties(ps, kind, tdm, P):
    """Model coordinates X, vertical energies dE (N, ns - 1), transition moments mu_0k (N, ns - 1, 2) a.u. and
    oscillator strengths f (N, ns - 1) at positions P (N, 5, 3)."""
    from ..dynamics.photo import oscillator_strength
    from ..tdm import eigenvectors
    X, E, _ = ps.batch(P)
    MU = tdm.adiabatic(X, eigenvectors(ps.model, X)) if kind == 'diabatic' else tdm.adiabatic(X)
    ns = ps.n_states
    dE = E[:, 1:ns] - E[:, [0]]
    mu0 = MU[:, 0, 1:ns, :]
    return X, dE, mu0, oscillator_strength(dE, mu0)


def _spectrum(dE, f, Eg, delta):
    from ..dynamics.photo import ensemble_spectrum
    sig_k = np.array([ensemble_spectrum(dE[:, j], f[:, j], Eg, delta) for j in range(dE.shape[1])])
    return sig_k.sum(0), sig_k


def _ting_compare(exp, Eg, sig, shift):
    if 'ting2014' not in exp:
        return None
    lam, sy = exp['ting2014']
    Ee = EV_NM / lam
    o = np.argsort(Ee)
    sel = (Eg >= Ee.min()) & (Eg <= Ee.max())
    h = Ee[sy >= sy.max() / 2]
    return {'peak_nm': float(lam[np.argmax(sy)]), 'sigma_peak_cm2': float(sy.max()),
            'fwhm_eV': float(h.max() - h.min()),
            'f_over_digitized_range': float(np.trapezoid(sy[o], Ee[o]) / 1.0975e-16),
            'range_nm': [float(lam.min()), float(lam.max())],
            'model_f_same_range': float(np.trapezoid(sig[sel], Eg[sel]) / 1.0975e-16),
            'model_sigma_340nm_cm2': float(np.interp(EV_NM / 340.0, Eg, sig)),
            'model_shifted_sigma_340nm_cm2': float(np.interp(EV_NM / 340.0 - shift, Eg, sig))}


def stage_uv_spectrum(run):
    from ..dynamics.photo import band_stats, wigner_ensemble
    from ..tdm import DEBYE
    run.threads()
    uc, dc = _uv(run), _dyn(run)
    ps, ref = _photo_surface(run)
    kind, tdm = _tdm_model(run)
    kb = bright_state(run)
    ns = ps.n_states
    t0 = time.time()
    R0 = ps.minimize()
    x0 = ps.coords(R0)
    run.log(f'S0 minimum of {uc["model"]} member {uc["member"]}: '
            + ', '.join(f'{n} {v:.3f}' for n, v in zip(ps.names, x0)))
    rng = np.random.default_rng(int(dc['seed']))
    Eg = np.arange(float(dc['E_min_eV']), float(dc['E_max_eV']), 0.002)
    delta = float(dc['broadening_eV'])
    exp = experimental_bands()
    temps = [float(T) for T in dc['temperatures_K']] or [0.0]
    res = {'model': uc['model'], 'member': int(uc['member']), 'tdm_kind': kind, 'bright_state': kb,
           'n_samples': int(dc['n_samples']), 'broadening_eV': delta, 'minimum': dict(zip(ps.names, map(float, x0))),
           'sample_modes': dc['sample_modes'], 'temperatures_K': temps, 'by_temperature': {},
           'experiment': {'peak_nm': EXP['peak_nm'], 'source': 'Beames et al. 2012 (jet-cooled)'}}
    curves = {}
    for it, T in enumerate(temps):
        ens = wigner_ensemble(ps, R0, int(dc['n_samples']), rng, min_cm=float(dc['min_cm']), temperature=T,
                              modes=dc['sample_modes'], zpe_scale=float(dc.get('zpe_scale', 1.0)),
                              max_cm=dc.get('max_sample_cm') or None, delta=float(dc.get('hessian_delta', 0.005)),
                              out_of_plane=bool(dc.get('sample_out_of_plane', False)))
        if it == 0:
            fr = ens['model_fraction']
            run.log('normal modes (cm-1, share of curvature from the learned surface): ' + ', '.join(
                f'{v:.0f} ({w:.2f})' for v, w in zip(ens['freq_cm'], fr) if v > float(dc['min_cm'])))
            run.log(f'sampled ({dc["sample_modes"]}): ' + ', '.join(f'{v:.0f}' for v in ens['sampled_cm'])
                    + f' cm-1; harmonic ZPE of the sampled modes {ens["zpe_eV"]:.3f} eV'
                    + (f' (zpe_scale {ens["zpe_scale"]:g})' if ens['zpe_scale'] != 1.0 else ''))
        X, dE, mu0, f = vertical_properties(ps, kind, tdm, ens['positions'])
        sig, sig_k = _spectrum(dE, f, Eg, delta)
        st = band_stats(Eg, sig)
        shift = EV_NM / EXP['peak_nm'] - st['peak_eV']
        lo, hi = ref.coords.min(0), ref.coords.max(0)
        inside = np.all((X >= lo) & (X <= hi), 1)
        row = {'band': st, 'shift_to_experiment_eV': float(shift), 'zpe_sampled_eV': ens['zpe_eV'],
               'zpe_scale': ens['zpe_scale'],
               'coord_sd': dict(zip(ps.names, map(float, X.std(0)))),
               'inside_data_fraction': float(inside.mean()),
               'per_state_f_mean': {f'S{k}': float(f[:, k - 1].mean()) for k in range(1, ns)},
               'bright_vertical_eV': {'mean': float(dE[:, kb - 1].mean()), 'sd': float(dE[:, kb - 1].std())},
               'bright_mu_debye_mean': float(np.linalg.norm(mu0[:, kb - 1], axis=-1).mean() * DEBYE),
               'ting2014': _ting_compare(exp, Eg, sig, shift)}
        res['by_temperature'][f'{T:g}'] = row
        curves[T] = (sig, sig_k)
        run.log(f'T = {T:g} K: peak {st["peak_eV"]:.3f} eV ({st["peak_nm"]:.0f} nm), FWHM {st["fwhm_eV"]:.2f} eV, '
                f'sigma_max {st["sigma_peak_cm2"]:.2e} cm^2, f {st["f_integrated"]:.3f}; shift {shift:+.3f} eV to '
                f'the 335 nm peak; {inside.mean() * 100:.1f} % inside the data')
        if it == 0:
            # the first temperature's ensemble seeds the dynamics (uv_fssh), with moments in each sample's frame
            mu_lab = np.zeros((len(X), ns - 1, 3))
            for i in range(len(X)):
                Rot = ps.lab_frame(X[i], ens['positions'][i])
                mu_lab[i] = np.c_[mu0[i], np.zeros(ns - 1)] @ Rot.T
            np.savez_compressed(run.p('data', 'uv_ensemble.npz'), positions=ens['positions'],
                                velocities=ens['velocities'], coords=X, dE=dE, f=f, mu0_au=mu0, mu_lab_au=mu_lab,
                                R0=R0, names=np.array(ps.names), freq_cm=ens['freq_cm'], inside=inside,
                                bright_state=kb, shift_eV=shift, temperature_K=T)
            first = (X, dE[:, kb - 1], f[:, kb - 1], sig, sig_k, shift)
    t = res['by_temperature'][f'{temps[0]:g}']
    res.update({'band': t['band'], 'shift_to_experiment_eV': t['shift_to_experiment_eV'], 'ting2014': t['ting2014']})
    if t['ting2014']:
        g = t['ting2014']
        run.log(f'Ting 2014 (digitized, room temperature): peak {g["peak_nm"]:.0f} nm, FWHM {g["fwhm_eV"]:.2f} eV, '
                f'sigma {g["sigma_peak_cm2"]:.2e} cm^2, f {g["f_over_digitized_range"]:.3f}')
    run.p('results', 'uv_spectrum.json').write_text(json.dumps(res, indent=1))
    cols = [Eg, EV_NM / Eg] + [curves[T][0] for T in temps] + list(curves[temps[0]][1])
    hdr = 'E_eV,nm,' + ','.join(f'sigma_{T:g}K_cm2' for T in temps) + ',' + ','.join(
        f'sigma_S{k}_{temps[0]:g}K_cm2' for k in range(1, ns))
    np.savetxt(run.p('tables', 'uv_spectrum.csv'), np.c_[tuple(cols)], delimiter=',', header=hdr, comments='')
    X, dEb, fb, sig, sig_k, shift = first
    _figure_spectrum(run, Eg, {T: curves[T][0] for T in temps}, sig_k, shift, exp, X, dEb, fb, ps.names, kb)
    run.log(f'wrote data/uv_ensemble.npz ({temps[0]:g} K), results/uv_spectrum.json, tables/uv_spectrum.csv, '
            f'figures/UV5_spectrum.png ({time.time() - t0:.0f} s)')


def _pimd_tag(P, T):
    return f'P{int(P)}_T{float(T):g}'


def stage_uv_pimd(run):
    """Spectrum from path-integral (PIMD) bead positions: the anharmonic quantum distribution of S0 positions, as
    a check on the harmonic Wigner ensemble of uv_spectrum.

    [uv_dyn.pimd] beads may be a number or a list (e.g. [32, 64]) for a bead-number convergence check: each value
    is run once (and kept: rerunning skips finished values unless --force), written to
    results/uv_spectrum_pimd_P<beads>_T<T>.json, and results/uv_spectrum_pimd.json gathers them with the
    coordinate spreads and band shape against the number of beads (and against Wigner)."""
    from ..dynamics.photo import band_stats, pimd_positions
    run.threads()
    dc = _dyn(run)
    pc = dc['pimd']
    beads_list = [int(b) for b in (pc['beads'] if isinstance(pc['beads'], (list, tuple)) else [pc['beads']])]
    T = float(pc['temperature_K'])
    ps, ref = _photo_surface(run)
    kind, tdm = _tdm_model(run)
    kb = bright_state(run)
    R0 = ps.minimize()
    Eg = np.arange(float(dc['E_min_eV']), float(dc['E_max_eV']), 0.002)
    exp = experimental_bands()
    wig = None
    wpath = run.p('results', 'uv_spectrum.json')
    if wpath.exists():
        w = json.loads(wpath.read_text())
        wig = w.get('by_temperature', {}).get(f'{float(w["temperatures_K"][0]):g}') if 'by_temperature' in w else None
    curves, summary, last = {}, {}, None
    for nb in beads_list:
        tag = _pimd_tag(nb, T)
        jpath, cpath = run.p('results', f'uv_spectrum_pimd_{tag}.json'), run.p('tables', f'uv_spectrum_pimd_{tag}.csv')
        if jpath.exists() and cpath.exists() and not getattr(run, 'force', False):
            res = json.loads(jpath.read_text())
            sig = np.interp(Eg, *np.genfromtxt(cpath, delimiter=',', skip_header=1)[:, [0, 2]].T)
            run.log(f'PIMD P = {nb}: already done ({jpath.name}); delete it or use --force to rerun')
        else:
            rng = np.random.default_rng(int(dc['seed']) + 7 + nb)
            P = pimd_positions(ps, R0, rng, beads=nb, temperature=T, n_chains=int(pc['n_chains']),
                               equil_steps=int(pc['equil_steps']), steps=int(pc['steps']), every=int(pc['every']),
                               dt=float(pc['dt_fs']), max_samples=int(pc['max_samples']), log=run.log)
            X, dE, mu0, f = vertical_properties(ps, kind, tdm, P)
            sig, sig_k = _spectrum(dE, f, Eg, float(dc['broadening_eV']))
            st = band_stats(Eg, sig)
            shift = EV_NM / EXP['peak_nm'] - st['peak_eV']
            # block standard errors of the coordinate sd (chains are independent: one block per chain is not
            # available after subsampling, so 8 contiguous blocks of the sample)
            blocks = np.array_split(np.arange(len(X)), 8)
            sd_se = np.array([X[b].std(0) for b in blocks]).std(0, ddof=1) / np.sqrt(len(blocks))
            res = {'pimd': dict(pc, beads=nb), 'n_geometries': int(len(P)), 'band': st,
                   'shift_to_experiment_eV': float(shift),
                   'beta_hbar_omega_max_over_P': float(3100.0 / (0.6950348 * T) / nb),
                   'coord_mean': dict(zip(ps.names, map(float, X.mean(0)))),
                   'coord_sd': dict(zip(ps.names, map(float, X.std(0)))),
                   'coord_sd_se': dict(zip(ps.names, map(float, sd_se))),
                   'bright_vertical_eV': {'mean': float(dE[:, kb - 1].mean()), 'sd': float(dE[:, kb - 1].std())},
                   'ting2014': _ting_compare(exp, Eg, sig, shift)}
            if wig:
                res['wigner'] = {'band': wig['band'], 'coord_sd': wig['coord_sd'],
                                 'bright_vertical_eV': wig['bright_vertical_eV']}
            run.log(f'PIMD P = {nb}, {T:g} K: peak {st["peak_eV"]:.3f} eV ({st["peak_nm"]:.0f} nm), FWHM '
                    f'{st["fwhm_eV"]:.2f} eV, sigma_max {st["sigma_peak_cm2"]:.2e} cm^2, f {st["f_integrated"]:.3f}; '
                    'coordinate sd ' + ', '.join(f'{n} {v:.4f}' for n, v in res['coord_sd'].items())
                    + (f'; Wigner: peak {wig["band"]["peak_nm"]:.0f} nm, FWHM {wig["band"]["fwhm_eV"]:.2f} eV'
                       if wig else ''))
            jpath.write_text(json.dumps(res, indent=1))
            np.savetxt(cpath, np.c_[Eg, EV_NM / Eg, sig], delimiter=',', header='E_eV,nm,sigma_cm2', comments='')
            last = (X, dE, f)
        curves[f'PIMD P={nb}, {T:g} K'] = sig
        summary[str(nb)] = {k: res[k] for k in ('band', 'coord_mean', 'coord_sd', 'bright_vertical_eV')}
        summary[str(nb)]['coord_sd_se'] = res.get('coord_sd_se')
    out = {'temperature_K': T, 'beads': beads_list, 'by_beads': summary,
           'note': 'converged when coordinate sd and band FWHM stop changing with beads; '
                   'beta*hbar*omega/P << 1 for the highest mode (C-H, ~3100 cm-1) is the usual criterion'}
    if wig:
        out['wigner'] = {'band': wig['band'], 'coord_sd': wig['coord_sd'], 'bright_vertical_eV': wig['bright_vertical_eV']}
    run.p('results', 'uv_spectrum_pimd.json').write_text(json.dumps(out, indent=1))
    hdr = 'beads,' + ','.join(f'sd_{n}' for n in ps.names) + ',peak_nm,fwhm_eV,sigma_peak_cm2,f'
    rows = [[int(b)] + [summary[b]['coord_sd'][n] for n in ps.names]
            + [summary[b]['band'][k] for k in ('peak_nm', 'fwhm_eV', 'sigma_peak_cm2', 'f_integrated')]
            for b in summary]
    np.savetxt(run.p('tables', 'uv_pimd_convergence.csv'), np.array(rows, float), delimiter=',', header=hdr,
               comments='')
    for b in summary:
        st = summary[b]
        run.log(f'  P = {b:>4}: FWHM {st["band"]["fwhm_eV"]:.3f} eV, peak {st["band"]["peak_nm"]:.0f} nm; sd '
                + ', '.join(f'{n} {st["coord_sd"][n]:.4f}' for n in ps.names))
    if wig:
        run.log(f'  Wigner: FWHM {wig["band"]["fwhm_eV"]:.3f} eV, peak {wig["band"]["peak_nm"]:.0f} nm; sd '
                + ', '.join(f'{n} {wig["coord_sd"][n]:.4f}' for n in ps.names if n in wig['coord_sd']))
    tab = run.p('tables', 'uv_spectrum.csv')
    if tab.exists():
        d = np.genfromtxt(tab, delimiter=',', names=True)
        for nm in d.dtype.names:
            if nm.startswith('sigma_') and nm.endswith('K_cm2') and '_S' not in nm:
                curves['Wigner ' + nm[6:-4].replace('K', ' K')] = np.interp(Eg, d['E_eV'], d[nm])
    if last is not None:
        X, dE, f = last
        shift = EV_NM / EXP['peak_nm'] - band_stats(Eg, curves[f'PIMD P={beads_list[-1]}, {T:g} K'])['peak_eV']
        _figure_spectrum(run, Eg, curves, None, shift, exp, X, dE[:, kb - 1], f[:, kb - 1], ps.names, kb,
                         out='UV5b_spectrum_pimd.png', title='B–X band: PIMD positions vs Wigner')
    run.log('wrote results/uv_spectrum_pimd.json (+ _P<beads>_T<T>.json per bead number), '
            'tables/uv_pimd_convergence.csv, figures/UV5b_spectrum_pimd.png')


def _figure_spectrum(run, Eg, curves, sig_k, shift, exp, X, dEb, fb, names, kb, out='UV5_spectrum.png',
                     title='B–X band of CH₂OO'):
    plt = W._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    lam = EV_NM / Eg
    a = ax[0]
    cols = ['#3D2C58', '#B5487A', '#2F6DB5', '#E06C2B']
    for i, (lab, sig) in enumerate(curves.items()):
        name = f'model, {lab:g} K' if isinstance(lab, float) else f'model, {lab}'
        a.plot(lam, sig * 1e17, color=cols[i % 4], lw=2.2 if i == 0 else 1.6, label=name)
        if i == 0:
            a.plot(EV_NM / (Eg + shift), sig * 1e17, color=cols[0], lw=1.0, ls='--',
                   label=f'{name}, shifted {shift:+.2f} eV')
    if sig_k is not None and len(sig_k) > 1:
        for j, s in enumerate(sig_k):
            if j + 1 != kb and s.max() > 0.02 * max(c.max() for c in curves.values()):
                a.plot(lam, s * 1e17, lw=1, alpha=0.6, label=f'S0→S{j + 1}')
    if 'ting2014' in exp:
        l, y = exp['ting2014']
        a.plot(l, y * 1e17, color='k', lw=1.5, label='Ting 2014 (absolute, room T)')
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
    a.set_title(title)
    b = ax[1]
    i = names.index('r_OO') if 'r_OO' in names else 0
    sc = b.scatter(X[:, i], dEb, c=fb, s=4, cmap='viridis')
    fig.colorbar(sc, ax=b, label=f'f(S0→S{kb})')
    b.set_xlabel(f'{names[i]} (Å)')
    b.set_ylabel(f'vertical energy S{kb} (eV)')
    b.set_title('samples: reflection of the ground-state spread')
    fig.tight_layout()
    fig.savefig(run.p('figures', out))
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


def _fix_energy(run, z, tasks, kb):
    """Give every trajectory the same total energy, <E_S0 + kinetic> of the Wigner ensemble + the photon energy on
    the model scale, by scaling its start velocities. A nuclear-ensemble start otherwise carries the S0 potential
    energy of its geometry, and the starts selected in the red tail (stretched O-O) are high in it: at 417 nm that
    adds ~0.2 eV to the available energy. Starts whose excited-state energy is already above the target keep
    zero velocity (counted in the log)."""
    from ..dynamics.photo import AMU_A2_FS2_EV
    ps, _ = _photo_surface(run)
    P, V = z['positions'], z['velocities']
    e0 = ps.energies_forces_batch(P, state=0)[0]
    ke = 0.5 * np.einsum('a,nai->n', ps.m, V ** 2) * AMU_A2_FS2_EV
    base = float(np.mean(e0 + ke))
    cache = {}
    for t in tasks:
        i = t['sample']
        if i not in cache:
            cache[i] = float(ps.solve(np.array(t['R']), couplings=False)['E'][kb])
        t['_k_avail'] = base + t['E_photon_model_eV'] - cache[i]
    # starts whose excited-state energy alone is above the target cannot have it: replaced by a feasible start of
    # the same wavelength (drawn with the same weights, i.e. uniformly among the feasible tasks)
    rng = np.random.default_rng(int(_dyn(run)['seed']) + 17)
    n_hi, scales = 0, []
    by_wl = {}
    for t in tasks:
        by_wl.setdefault(t['wavelength_nm'], []).append(t)
    for wl, ts in by_wl.items():
        ok = [t for t in ts if t['_k_avail'] > 0]
        for t in ts:
            if t['_k_avail'] <= 0 and ok:
                n_hi += 1
                o = ok[int(rng.integers(len(ok)))]
                t.update({'sample': o['sample'], 'R': o['R'], 'V': o['V'], '_k_avail': o['_k_avail'],
                          'replaced': True})
    for t in tasks:
        k_now = 0.5 * float(np.sum(ps.m[:, None] * np.array(t['V']) ** 2)) * AMU_A2_FS2_EV
        sc = float(np.sqrt(max(t.pop('_k_avail'), 0.0) / max(k_now, 1e-12)))
        t['V'] = (np.array(t['V']) * sc).tolist()
        t['velocity_scale'] = sc
        scales.append(sc)
    run.log(f'fix_energy: total energy <E_S0 + kinetic> {base:.3f} eV + photon; velocity scale median '
            f'{np.median(scales):.2f} (5-95%: {np.percentile(scales, 5):.2f}-{np.percentile(scales, 95):.2f}); '
            f'{n_hi} of {len(tasks)} starts above the target replaced by feasible ones')


def eavl_shift(run, z, d0_eV=None):
    """Photon-energy shift (eV, subtracted from h nu) that gives the trajectories the experiment's available energy:
    E_avl = h nu - D0 (Vansco et al. 2017: D0 <= 49.0 kcal/mol to H2CO + O(1D)) once the product's zero-point energy
    is taken off the classical E_avl. With E0 = <S0 energy + kinetic energy> of the Wigner ensemble, E_asym the
    O(1D) asymptote and ZPE_p the product's,
        E_avl(model) = E0 + (h nu - shift) - E_asym - ZPE_p = h nu - D0  ->  shift = D0 + E0 - E_asym - ZPE_p.
    align = "peak" instead puts the model's band maximum on 335 nm, which carries any error of the band position
    into E_avl (and so into TKER)."""
    from ..dynamics.photo import AMU_A2_FS2_EV, product_zpe
    ps, _ = _photo_surface(run)
    d0 = float(d0_eV if d0_eV is not None else EXP['D0_eV'])
    P, V = z['positions'], z['velocities']
    e0 = ps.energies_forces_batch(P, state=0)[0]
    ke = 0.5 * np.einsum('a,nai->n', ps.m, V ** 2) * AMU_A2_FS2_EV
    easym = float(_asymptotes(ps, z)[0])
    zpe_p, _ = product_zpe(ps, z['R0'])
    shift = d0 + float(np.mean(e0 + ke)) - easym - zpe_p
    run.log(f'align = eavl: D0 {d0:.3f} eV, ensemble S0 + kinetic {np.mean(e0 + ke):.3f} eV, O(1D) asymptote '
            f'{easym:.3f} eV, product ZPE {zpe_p:.3f} eV -> shift {shift:+.3f} eV (peak alignment: '
            f'{float(z["shift_eV"]):+.3f})')
    return shift


def stage_uv_fssh(run, jobs=None):
    dc, uc = _dyn(run), _uv(run)
    zpath = run.p('data', 'uv_ensemble.npz')
    if not zpath.exists():
        raise SystemExit(f'{zpath} not found: run uv_spectrum first')
    z = np.load(zpath, allow_pickle=False)
    kb = int(z['bright_state'])
    shift = float(z['shift_eV']) if dc['align'] == 'peak' else 0.0
    if dc['align'] == 'eavl':
        shift = eavl_shift(run, z)
    if dc.get('align_shift_eV') not in (None, ''):
        # a fixed shift (e.g. that of a reference run), so that runs whose band peaks differ by sampling noise
        # start at the same photon energies on the model scale
        shift = float(dc['align_shift_eV'])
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
    if dc.get('fix_energy'):
        _fix_energy(run, z, tasks, kb)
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
    from ..dynamics.photo import co_stretch_action, fragment_energies, product_zpe
    try:
        zpe_p, nu_p = product_zpe(ps, z['R0'])
    except Exception as e:                                   # noqa: BLE001  (needs ase; analysis goes on without)
        run.log(f'product ZPE not computed ({e})')
        zpe_p, nu_p = 0.0, np.array([])
    run.log(f'CH2O product: model modes ' + ', '.join(f'{v:.0f}' for v in nu_p) + f' cm-1, ZPE {zpe_p * EV_CM:.0f} cm-1 '
            '(subtracted from the classical E_avl for the corrected TKER fraction)')
    gb = float(dc['gb_fwhm'])
    summ = {'bright_state': kb, 'align': dc['align'], 'asymptote_eV': Easym.tolist(),
            'product_zpe_cm': zpe_p * EV_CM, 'product_model_modes_cm': nu_p.tolist(),
            'caveats': ['planar dynamics (A\' states only)', 'classical nuclei carry the sampled zero-point energy: '
                        'tker_fraction_zpe_corrected removes the CH2O product ZPE from E_avl; TKER itself can still '
                        'hold leaked zero-point energy', 'FSSH on one ensemble member\'s matrix'],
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
        Eavl_q = Eavl - zpe_p
        # H2CO C-O stretch quanta: Gaussian binning (Bonnet and Rayez 1997) of the classical action
        nco, eco, parts = [], [], []
        for r, _ in diss:
            if 'R_end' in r:
                Re, ve = np.array(r['R_end']), np.array(r['v_end'])
                parts.append(fragment_energies(Re, ve, ps.m))
                o = co_stretch_action(ps, Re, ve, r['state'])
                if o is not None:
                    nco.append(o[0])
                    eco.append(o[1])
        nco = np.array(nco)
        # where E_avl goes: TKER, CH2O rotation, CH2O vibration (kinetic part at r_diss; the C-O stretch energy);
        # the residual is CH2O vibrational potential energy and what is still in the O...CH2O interaction at r_diss
        if parts:
            pr = {k_: np.array([p_[k_] for p_ in parts]) * EV_CM for k_ in ('tker', 'rot', 'vib_kinetic')}
            eav = np.array([r['E_tot'] - Easym[r['state']] for r, _ in diss if 'R_end' in r]) * EV_CM
            part = {'n_traj': len(parts), 'tker_cm': float(pr['tker'].mean()), 'h2co_rot_cm': float(pr['rot'].mean()),
                    'h2co_vib_kinetic_cm': float(pr['vib_kinetic'].mean()),
                    'h2co_co_stretch_cm': float(np.mean(eco) * EV_CM) if eco else None,
                    'residual_cm': float((eav - pr['tker'] - pr['rot'] - pr['vib_kinetic']).mean()),
                    'rot_fraction': float(np.mean(pr['rot'] / np.maximum(eav, 1.0))),
                    'note': 'classical E_avl (no ZPE correction); residual = CH2O vibrational potential energy '
                            '+ O...CH2O interaction left at r_diss'}
        else:
            part = None
        if len(nco):
            vmax = int(max(6, np.ceil(nco.max())))
            sd = gb / (2 * np.sqrt(2 * np.log(2)))
            Wgb = np.exp(-0.5 * ((nco[:, None] - np.arange(vmax + 1)[None]) / sd) ** 2)
            p_gb = Wgb.sum(0) / max(Wgb.sum(), 1e-30)
            p_sb = np.bincount(np.clip(np.rint(nco), 0, vmax).astype(int), minlength=vmax + 1) / len(nco)
            co = {'n_traj': int(len(nco)), 'gaussian_binning': p_gb.tolist(), 'standard_binning': p_sb.tolist(),
                  'gb_effective_traj': float(Wgb.sum()), 'below_zpe_fraction': float(np.mean(nco < -0.5)),
                  'most_probable_v_gb': int(np.argmax(p_gb)), 'mean_action': float(nco.mean())}
        else:
            co = None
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
        # as Vansco, Li and Lester (2017) report it: beta of the trajectories inside the central FWHM of the TKER
        # distribution (a Gaussian-equivalent window, mean +- 1.1774 sd), and beta in the slow / fast wings
        bw = {}
        if len(P2) > 5:
            lo_, hi_ = tker.mean() - 1.1774 * tker.std(), tker.mean() + 1.1774 * tker.std()
            for key, sel in (('central_fwhm', (tker >= lo_) & (tker <= hi_)), ('slow_wing', tker < lo_),
                             ('fast_wing', tker > hi_)):
                if sel.sum() > 1:
                    bw[key] = {'beta': float(2 * P2[sel].mean()), 'n': int(sel.sum()),
                               'se': float(2 * P2[sel].std(ddof=1) / np.sqrt(sel.sum()))}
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
             'Eavl_zpe_corrected_cm_mean': float(Eavl_q.mean() * EV_CM) if len(Eavl) else None,
             # ratio of means: once the product ZPE is removed, E_avl can come close to 0 (or below) for single
             # trajectories, and a mean of per-trajectory ratios then blows up (seen at 417 nm with the 5-D model)
             'tker_fraction_zpe_corrected': (float(tker.mean() / Eavl_q.mean()) if len(tker) and Eavl_q.mean() > 0
                                             else None),
             'n_eavl_zpe_corrected_nonpositive': int(np.sum(Eavl_q <= 0)) if len(tker) else 0,
             'h2co_internal_cm_mean': float((Eavl_q - tker).mean() * EV_CM) if len(tker) else None,
             'h2co_co_stretch': co,
             'energy_partition': part,
             'beta': float(beta), 'beta_se': float(beta_se), 'beta_by_tker': bw,
             'tker_fwhm_cm': float(2.3548 * tker.std() * EV_CM) if len(tker) else None,
             'tker_max_cm': float(np.percentile(tker, 99) * EV_CM) if len(tker) else None,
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
                + (f' (ZPE-corrected {w["tker_fraction_zpe_corrected"]:.2f}, experiment 0.43)' if w["tker_cm"] and w["tker_fraction_zpe_corrected"] is not None else '')
                + (f'; H2CO v(CO) most probable {co["most_probable_v_gb"]} (GB)' if co else '')
                + (f'; partition TKER/rot/vib-kin/residual {part["tker_cm"]:.0f}/{part["h2co_rot_cm"]:.0f}/'
                   f'{part["h2co_vib_kinetic_cm"]:.0f}/{part["residual_cm"]:.0f} cm-1' if part else '')
                + f'; beta {beta:.2f} ± {beta_se:.2f}'
                + (f' (central TKER FWHM {bw["central_fwhm"]["beta"]:.2f}, slow {bw.get("slow_wing", {}).get("beta", np.nan):.2f}, '
                   f'fast {bw.get("fast_wing", {}).get("beta", np.nan):.2f})' if 'central_fwhm' in bw else '')
                + f' (experiment 0.93 ± 0.04, central FWHM); hops/traj {w["hops_per_traj"]:.1f}; '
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
