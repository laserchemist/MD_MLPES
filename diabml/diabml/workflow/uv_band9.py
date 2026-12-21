"""Is the band's position a sampling error? The UV band from ab initio vertical energies at Wigner geometries of the
full nine-dimensional CCSD(T) well, against the same calculation with only the three planar skeletal modes sampled.

    python -m diabml.workflow.ch2oo uv_band9 RUN [--jobs 12] [--orca /path/to/orca_folder]
        # needs [uv_band9] well_model (models/well9d.npz of a well9d run) and RUN/data/refs.npz (CASSCF spec)
        # -> results/uv_band9.json, tables/uv_band9.csv, figures/UVB9_band9.png

Why: the diabatic model and its Wigner ensemble (uv_spectrum, sample_modes = "model") describe three planar
coordinates (r_OO, a_COO, r_CO) with the CH2 group held by restraints, so six of the nine vibrations (C-H stretches,
scissor, rock, wag, torsion) carry no zero-point motion in the band. After the basis-set and MRCI+Q corrections
(uv_fc_check) about 0.12 eV of the 0.26 eV blue shift is left. This stage measures what the missing modes do, with no
network involved.

Ensembles: harmonic Wigner positions (v = 0 at T = 0; [uv_band9] temperature_K) from the Cartesian Hessian of the
9-D CCSD(T) polynomial at its minimum (exact, by automatic differentiation; Eckart-projected normal modes). Each
normal mode is classified by its potential-energy distribution in the nine internal coordinates: "skeletal" when
r_OO + a_COO + r_CO carry more than half of it. The full set samples all nine modes. The control set reuses the
first n_control draws of the full set with every non-skeletal mode put back at zero, so full - control is a paired
difference: only the extra modes' zero-point motion differs.

Electronic structure: SA[nroots]-CASSCF in the data's active space + SC- and QD-NEVPT2 in ORCA, [uv_band9] basis, no
symmetry (out-of-plane geometries are C1; nroots covers the A'-like and A''-like states). The band is the sum over
excited roots of Gaussians (broadening_eV) weighted by the QD-NEVPT2 oscillator strengths (ORCA's absorption table);
the bright state of a geometry is its root with the largest f.

Reading: full - control (band peak and mean bright gap) is the effect of the six modes the model leaves out. The
control's band against the model's (results/uv_spectrum.json) is the model's own error at that level (its S0 well
and its fit). With results/uv_fc_check.json in the run, the json also gives the full band shifted by the basis-set
(cc-pVTZ minus cc-pVDZ) and MRCI+Q minus QD-NEVPT2 corrections measured there.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import time
from pathlib import Path

import numpy as np

from . import audit as AU
from . import ch2oo as W
from .method_cut import _run
from .uv_fc_check import EV_NM, cas_input, parse_cas

SYMBOLS = ('C', 'O', 'O', 'H', 'H')
SKELETAL = ('r_OO', 'a_COO', 'r_CO')


def well_modes(model):
    """Minimum (internal), positions P0 (5, 3), Cartesian normal modes (diabml.vpt2.Modes) of a 9-D PolyWell, and
    per mode its label and skeletal share of the potential-energy distribution."""
    from .. import vpt2 as V
    from ..geometry import NINE, ch2oo_positions9
    from ..vibdvr import ISOTOPIC_MASS, g_matrix
    from .well9d import cartesian_hessian_fn, exact_K, mode_info, normal_modes, refine_minimum
    xm, _, _ = refine_minimum(model, model.center.numpy())
    P0 = ch2oo_positions9(xm[None])[0]
    modes = V.cartesian_modes(cartesian_hessian_fn(model)(P0), P0, ISOTOPIC_MASS)
    K, G0 = exact_K(model, xm), g_matrix(xm[None], list(NINE), {})[0]
    _, L, nu_int = normal_modes(K, G0)
    info = mode_info(K, L)
    o = np.argsort(nu_int)                     # both ascending: the Cartesian and internal modes pair up in order
    share = [sum(info[k]['ped'].get(n, 0.0) for n in SKELETAL) for k in o]
    labels = [info[k]['label'] for k in o]
    return xm, P0, modes, labels, np.array(share), float(np.abs(np.sort(modes.omega) - nu_int[o]).max())


def wigner_positions(modes, n, rng, temperature=0.0):
    """(n, 5, 3) positions and the dimensionless normal coordinates q (n, nmodes): harmonic Wigner, <q^2> = 1/2
    coth(hbar omega / 2kT)."""
    w = np.asarray(modes.omega, float)
    cth = 1.0 / np.tanh(0.5 * w * 1.4387769 / temperature) if temperature and temperature > 0 else np.ones(len(w))
    q = rng.standard_normal((n, len(w))) * np.sqrt(0.5 * cth)
    return q, positions(modes, q)


def positions(modes, q):
    from ..vpt2 import C_CM
    Q = q / np.sqrt(np.abs(modes.omega) / C_CM)
    return np.array([modes.P0 + modes.cart(Qi) for Qi in Q])


def internal(P):
    from ..geometry import ch2oo_internal9
    return ch2oo_internal9(P)


def spectrum(rows, Eg, delta):
    """sigma(E) (cm^2) from [(root, E_eV, f)] per geometry: Gaussians of sd delta weighted by f, averaged."""
    from ..dynamics.photo import ensemble_spectrum
    E = np.array([[e for _, e, _ in r] for r in rows])
    f = np.array([[x for _, _, x in r] for r in rows])
    return sum(ensemble_spectrum(E[:, j], f[:, j], Eg, delta) for j in range(E.shape[1]))


def _well_path(run, p):
    p = Path(p)
    if not p.is_absolute():
        p = (run.path / p).resolve()
    return p


def stage_uv_band9(run, jobs=None, orca=None):
    from ..dynamics.photo import band_stats
    from ..wellfit import PolyWell
    bc, cc = run.cfg['uv_band9'], run.cfg['compute']
    jobs = int(jobs or bc.get('jobs') or cc['jobs'])
    mp = _well_path(run, bc['well_model'])
    if not mp.exists():
        raise SystemExit(f'[uv_band9] well_model {mp} not found: point it at models/well9d.npz of a well9d run')
    model = PolyWell.load(mp)
    spec = W.load_refs(run).meta.get('spec')
    if not spec:
        raise SystemExit('refs.npz has no CASSCF spec in its meta: cannot write the ORCA inputs')
    nel, norb = [int(v) for v in (bc.get('active_space') or (spec['nelecas'], spec['ncas']))]
    basis, nroots = str(bc['basis']), int(bc['nroots'])
    spec1 = dict(spec, symmetry=None, wfnsym=None)
    xm, P0, modes, labels, share, dev = well_modes(model)
    skel = share > 0.5
    run.log(f'9-D well {mp} (order {model.meta.get("order")}): minimum ' + ', '.join(
        f'{n} {v:.3f}' for n, v in zip(('r_OO', 'a_COO', 'r_CO'), xm[:3])) + f'; Cartesian vs internal modes agree '
        f'within {dev:.2f} cm-1')
    run.log('modes (cm-1, skeletal share): ' + ', '.join(f'{w:.0f} {l} ({s:.2f}{"*" if k else ""})'
                                                         for w, l, s, k in zip(modes.omega, labels, share, skel))
            + f'; * = sampled in the control set ({int(skel.sum())} of {len(skel)})')
    if not skel.any():
        raise SystemExit('no skeletal mode found: cannot build the control set')
    zpe = 0.5 * modes.omega.sum() / 8065.54393
    zpe_c = 0.5 * modes.omega[skel].sum() / 8065.54393
    n, nc = int(bc['n_points']), min(int(bc['n_control']), int(bc['n_points']))
    T = float(bc.get('temperature_K', 0.0))
    rng = np.random.default_rng(int(bc['seed']))
    q, Pf = wigner_positions(modes, n, rng, T)
    qc = q[:nc] * skel[None]
    Pc = positions(modes, qc)
    run.log(f'{n} full-dimensional samples (harmonic ZPE {zpe:.3f} eV), {nc} control samples (skeletal modes only, '
            f'{zpe_c:.3f} eV), {T:g} K; SA{nroots}-CASSCF({nel},{norb})/{basis} + QD-NEVPT2, no symmetry')

    exe = AU._orca_exe(run, orca or cc.get('orca') or run.cfg['audit'].get('orca') or None)
    wd = run.p('data', 'uv_band9')
    wd.mkdir(exist_ok=True)
    maxcore, kw = int(bc['maxcore']), str(bc.get('keywords') or '')
    tasks = []
    for tag, P in (('f', Pf), ('c', Pc)):
        for i, Pi in enumerate(P):
            nm = f'{tag}{i:04d}'
            if not (wd / f'{nm}.inp').exists():
                atoms = list(zip(SYMBOLS, Pi))
                (wd / f'{nm}.inp').write_text(cas_input(atoms, spec1, nel, norb, basis, nroots, maxcore, kw))
            tasks.append(nm)
    np.savez_compressed(run.p('data', 'uv_band9_geometries.npz'), full=Pf, control=Pc, q=q, skeletal=skel,
                        omega=modes.omega, P0=P0)
    check = lambda p: parse_cas(p, nroots)
    t0 = time.time()
    # one of each first: stop early if ORCA rejects the input
    first = ['f0000', 'c0000']
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(lambda nm: _run(exe, wd, nm, float(bc['timeout_s']), check), first))
    for nm in first:
        r = check(wd / f'{nm}.out')
        if r is None or not r.get('tables', {}).get('qd'):
            raise SystemExit(f'{nm}: ORCA failed or printed no QD-NEVPT2 absorption table; see {wd / nm}.out')
        b = max(r['tables']['qd'], key=lambda x: x[2])
        run.log(f'  {nm}: bright root {b[0]} at {b[1]:.3f} eV, f {b[2]:.3f}; roots ' + ', '.join(
            f'{e:.2f}' for _, e, _ in r['tables']['qd']))
    rest = [t for t in tasks if t not in first]
    done = 0
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_run, exe, wd, nm, float(bc['timeout_s']), check) for nm in rest]
        for fu in cf.as_completed(futs):
            fu.result()
            done += 1
            if done % 50 == 0 or done == len(rest):
                run.log(f'  {done + 2}/{len(tasks)} runs ({(time.time() - t0) / 60:.1f} min)')

    # collect
    Eg = np.arange(2.0, 6.5, 0.002)
    delta = float(bc['broadening_eV'])
    out = {'well_model': str(mp), 'basis': basis, 'active_space': [nel, norb], 'nroots': nroots,
           'temperature_K': T, 'modes_cm': modes.omega.tolist(), 'mode_labels': labels,
           'skeletal_share': share.tolist(), 'zpe_eV': {'full': zpe, 'control': zpe_c}, 'minimum': xm.tolist(),
           'broadening_eV': delta, 'sets': {}}
    table, curves, bright = [], {}, {}
    for tag, name, P in (('f', 'full', Pf), ('c', 'control', Pc)):
        rows, ok, gaps = [], [], []
        for i in range(len(P)):
            r = check(wd / f'{tag}{i:04d}.out')
            t = r.get('tables', {}).get('qd') if r else None
            if not t or len(t) != nroots - 1:
                continue
            rows.append(t)
            ok.append(i)
            b = max(t, key=lambda x: x[2])
            gaps.append(b[1])
            X = internal(P[i][None])[0]
            table.append({'set': name, 'sample': i, **{k: float(v) for k, v in zip(
                ('r_OO', 'a_COO', 'r_CO', 'r_CH1', 'r_CH2', 'a_HCO1', 'a_HCO2', 'd_H1', 'd_H2'), X)},
                'bright_root': int(b[0]), 'bright_eV': float(b[1]), 'bright_f': float(b[2]),
                'f_total': float(sum(x[2] for x in t))})
        if not rows:
            run.log(f'{name}: no usable runs')
            continue
        sig = spectrum(rows, Eg, delta)
        st = band_stats(Eg, sig)
        g = np.array(gaps)
        out['sets'][name] = {'n': len(rows), 'failed': len(P) - len(rows), 'band': st,
                             'bright_gap_eV': {'mean': float(g.mean()), 'sd': float(g.std()),
                                               'sem': float(g.std() / np.sqrt(len(g)))},
                             'f_mean': float(np.mean([max(x[2] for x in t) for t in rows]))}
        curves[name] = sig
        bright[name] = dict(zip(ok, gaps))
        run.log(f'{name}: {len(rows)}/{len(P)} runs; band peak {st["peak_eV"]:.3f} eV ({st["peak_nm"]:.1f} nm), '
                f'FWHM {st["fwhm_eV"]:.2f} eV, f {st["f_integrated"]:.3f}; bright gap {g.mean():.3f} +- '
                f'{g.std() / np.sqrt(len(g)):.3f} eV (sd {g.std():.3f})')
    if 'full' in out['sets'] and 'control' in out['sets']:
        pair = [i for i in bright['control'] if i in bright['full']]
        d = np.array([bright['full'][i] - bright['control'][i] for i in pair])
        pf, pc = out['sets']['full']['band']['peak_eV'], out['sets']['control']['band']['peak_eV']
        out['full_minus_control'] = {'peak_eV': pf - pc, 'paired_bright_gap_eV': {
            'n': len(d), 'mean': float(d.mean()), 'sd': float(d.std()), 'sem': float(d.std() / np.sqrt(len(d)))}}
        run.log(f'full - control: band peak {pf - pc:+.3f} eV; paired bright gap {d.mean():+.3f} +- '
                f'{d.std() / np.sqrt(len(d)):.3f} eV ({len(d)} pairs, sd {d.std():.3f})')
    sp = run.p('results', 'uv_spectrum.json')
    if sp.exists() and 'control' in out['sets']:
        mp_ = json.loads(sp.read_text()).get('band', {}).get('peak_eV')
        if mp_:
            out['model_band_peak_eV'] = mp_
            out['control_minus_model_peak_eV'] = out['sets']['control']['band']['peak_eV'] - mp_
            run.log(f'control - model (uv_spectrum) band peak {out["control_minus_model_peak_eV"]:+.3f} eV')
    fp = run.p('results', 'uv_fc_check.json')
    if fp.exists() and 'full' in out['sets']:
        fc = json.loads(fp.read_text())
        corr = {}
        ck = fc.get('control')
        tz = next((k for k in fc.get('level_keys', []) if k.startswith(f'cas{nel}{norb}_') and k.endswith('ccpvtz')), None)
        lev = fc.get('summary', {}).get('levels', {})
        if basis.lower() == 'cc-pvdz' and tz in lev:
            corr['basis_tz_minus_dz'] = lev[tz]['qd']['minus_control']['mean']
        m = fc.get('summary', {}).get('mrci', {}).get('minus_same_level_qd')
        if m:
            corr['mrci_q_minus_qd'] = m['mean']
        if corr:
            pk = out['sets']['full']['band']['peak_eV'] + sum(corr.values())
            out['full_corrected'] = {'corrections_eV': corr, 'peak_eV': pk, 'peak_nm': EV_NM / pk}
            run.log('full band with the uv_fc_check corrections (' + ', '.join(f'{k} {v:+.3f}' for k, v in corr.items())
                    + f'): peak {pk:.3f} eV ({EV_NM / pk:.0f} nm); experiment 335 nm')
    out['minutes'] = (time.time() - t0) / 60
    run.p('results', 'uv_band9.json').write_text(json.dumps(out, indent=1, default=float))
    if table:
        keys = list(table[0])
        with open(run.p('tables', 'uv_band9.csv'), 'w') as fh:
            fh.write(','.join(keys) + '\n')
            for r in table:
                fh.write(','.join(f'{r[k]:.6f}' if isinstance(r[k], float) else str(r[k]) for k in keys) + '\n')
    if curves:
        _figure(run, Eg, curves, out)
    run.log('wrote results/uv_band9.json, tables/uv_band9.csv, figures/UVB9_band9.png')


def _figure(run, Eg, curves, out):
    plt = W._mpl()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    col = {'full': '#2F6DB5', 'control': '0.45'}
    lab = {'full': 'all 9 modes sampled', 'control': '3 skeletal modes (as the model)'}
    for k, s in curves.items():
        ax.plot(EV_NM / Eg, s, color=col[k], lw=2.2 if k == 'full' else 1.6, ls='-' if k == 'full' else '--',
                label=f'{lab[k]}: {out["sets"][k]["band"]["peak_nm"]:.0f} nm')
    ax.axvline(335, color='#A34E12', lw=1, ls=':', label='experiment peak 335 nm')
    ax.set(xlim=(250, 460), xlabel='wavelength (nm)', ylabel='σ (cm²)',
           title=f'Ab initio band, QD-NEVPT2/{out["basis"]}, 9-D CCSD(T) Wigner ensemble')
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVB9_band9.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
