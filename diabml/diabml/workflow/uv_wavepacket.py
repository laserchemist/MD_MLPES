"""Work package 3: quantum wavepacket and classical FSSH on the same three-coordinate Hamiltonian.

Code family: Bølge (3-D quantum wavepacket); see docs/code_names.md.

    python -m diabml.workflow.ch2oo uv_wavepacket RUN [--jobs 2]   # 3-D wavepacket: spectrum, P(TKER), H2CO states
    python -m diabml.workflow.ch2oo uv_fssh3      RUN [--jobs 8]   # FSSH of the 3-atom model on the same matrix
        # both read [uv] model / member / n_states and models/tdm_<kind>.pt like uv_spectrum; settings in [uv_wp]
        # -> results/uv_wavepacket.json, tables/uv_wp_spectrum.csv, tables/uv_wp_tker.csv,
        #    figures/UVW1_wp_spectrum.png, UVW2_wp_tker.png
        # -> results/uv_fssh3.json, data/fssh3.jsonl, figures/UVW3_quantum_vs_classical.png

Why. FSSH on the learned surface gives about twice the experimental kinetic energy release (TKER) at 389 and 417 nm,
and a band 0.2 eV blue of Ting et al. The wavepacket answers two questions without any new electronic structure:
(1) is the TKER excess a classical-nuclei artefact (zero-point energy in the wrong place, no quantised CH2O
vibration)? Run both methods on one Hamiltonian; if the quantum TKER is close to experiment while classical stays
high, the dynamics method is the problem; if both are high, the surface is. (2) How much of the band position and
shape does the nuclear-ensemble (reflection principle) treatment miss: the wavepacket spectrum includes the
red-edge structure and the true vibronic envelope.

The Hamiltonian (diabml.dynamics.wavepacket3d): the learned 5x5 diabatic matrix in (r_OO, a_COO, r_CO), CH2 a
pseudo-atom X at its centre of mass (J = 0, planar). Initial state: the ground vibronic state (Lanczos on the full
5-state H in the well) times the diabatic transition-dipole matrix (models/tdm_diabatic.pt, [uv_wp] tdm =
"diabatic"; or its value at the S0 minimum, "condon"), projected onto the excited adiabats [uv_wp] excited. The two
in-plane polarizations are separate packets (run in parallel processes, --jobs). Products: energy-resolved flux at
[uv_wp] R_flux, projected on the internal eigenstates (C-O stretch x in-plane CH2O rotation) of each diabatic
state; TKER = E - eps_n.

Photon energies: [uv_wp] align = "peak" shifts the photon energies of [uv_wp] wavelengths_nm by the wavepacket
band's offset from the 335 nm peak (as uv_fssh does with the ensemble band), so the wavepacket, FSSH and
experiment are compared at the same place in the band. "none": the model's own energy scale.

uv_fssh3: Wigner sample of the 3-atom S0 vibrations, starts within [uv_wp] fssh_window_eV of each (aligned) photon
energy drawn with probability ~ f, FSSH with photo.run_fssh on TriatomicSurface, products as above. The comparison
figure puts quantum, classical-3-atom and (if results/uv_fssh.json exists in the run) five-atom FSSH TKER next to
experiment.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import time

import numpy as np

from . import ch2oo as W
from .uv_dyn import EV_CM, EV_NM, EXP, _dyn, _photo_surface, _tdm_model, experimental_bands

TING_WINDOW_NM = (279.22, 483.96)


def _wp(run):
    return run.cfg['uv_wp']


def _model(run):
    ps, ref = _photo_surface(run)
    return ps.model, ps.n_states, ref


def _matrix_fn(model):
    import torch

    def f(X):
        with torch.no_grad():
            M = model.matrix(np.asarray(X, float))
        return M.detach().numpy() if hasattr(M, 'detach') else np.asarray(M)
    return f


def _grid(wc):
    from ..dynamics.wavepacket3d import JacobiGrid
    return JacobiGrid.build(R=tuple(wc['R']), r=tuple(wc['r']), n_gamma=int(wc['n_gamma']),
                            ch2_inertia=bool(wc['ch2_inertia']))


def photon_grid(wc):
    """Photon energies (eV, model scale) where the spectrum and the flux amplitudes are evaluated."""
    return np.round(np.arange(float(wc['E_ph_min']), float(wc['E_ph_max']) + 1e-9, float(wc['dE_ph'])), 6)


# ------------------------------------------------------------------------------------------------ setup
def setup(run, log):
    """Potential, ground state and initial packets -> data/wp_setup.npz (reused if the grid settings match)."""
    from ..dynamics.triatomic import TriatomicSurface
    from ..dynamics.wavepacket3d import WavepacketModel, initial_packets, model_to_jacobi, potential_on_grid
    wc = _wp(run)
    path = run.p('data', 'wp_setup.npz')
    key = json.dumps({k: wc[k] for k in ('R', 'r', 'n_gamma', 'ch2_inertia', 'e_cap', 'r_oo_min', 'd_co2_min',
                                         'R_gs_max', 'tdm', 'excited')}, sort_keys=True) + str(_uv_model_path(run))
    if path.exists():
        z = np.load(path, allow_pickle=False)
        if str(z['key']) == key:
            log(f'reusing {path.name} (same grid, cap, model and initial-state settings)')
            return path
        log(f'{path.name} has other settings: rebuilding')
    model, ns, ref = _model(run)
    g = _grid(wc)
    t0 = time.time()
    nmat = _matrix_fn(model)(np.array([[1.35, 118.0, 1.27]])).shape[-1]       # diabatic matrix dimension
    V, info = potential_on_grid(g, _matrix_fn(model), nmat, e_cap=float(wc['e_cap']),
                                r_oo_min=float(wc['r_oo_min']), d_co2_min=float(wc['d_co2_min']))
    log(f'grid R {g.R[0]:.2f}-{g.R[-1]:.2f} A ({len(g.R)}), r {g.r[0]:.3f}-{g.r[-1]:.3f} A ({len(g.r)}), '
        f'{len(g.x)} angles x {nmat} states = {np.prod(g.shape) * nmat / 1e6:.1f} M amplitudes; '
        f'potential {time.time() - t0:.0f} s, {info["n_capped"]} points capped at {wc["e_cap"]} eV, '
        f'{info["n_wall"]} wall points; CH2 pseudo-atom {g.m_x:.4f} amu, delta {g.delta:.4f} A, '
        f'I_X {g.inertia:.3f} amu A^2')
    # ground state in the well
    ts = TriatomicSurface(model, n_states=ns)
    x0 = ts.coords(ts.minimize())
    R0, r0, c0 = model_to_jacobi(*x0, g.m_x, g.delta)
    gs = g.crop_R(float(wc['R_gs_max']))
    nR = len(gs.R)
    sub = WavepacketModel(gs, V[:nR])
    Rg, rg, xg = gs.R[:, None, None], gs.r[None, :, None], gs.x[None, None, :]
    gauss = np.exp(-0.5 * (((Rg - R0) / 0.06) ** 2 + ((rg - r0) / 0.04) ** 2 + ((xg - c0) / 0.08) ** 2))
    _, U = np.linalg.eigh(V[:nR])
    u0 = U[..., :, 0]
    iR, ir, ix = int(np.argmin(abs(gs.R - R0))), int(np.argmin(abs(gs.r - r0))), int(np.argmin(abs(gs.x - c0)))
    sgn = np.sign(np.einsum('...s,s->...', u0, u0[iR, ir, ix]))
    v0 = gauss[..., None] * u0 * sgn[..., None]
    t0 = time.time()
    E0, phi = sub.ground_state(v0=v0 / np.linalg.norm(v0))
    pop = (phi ** 2).sum((0, 1, 2))
    Ewell = float(np.linalg.eigvalsh(V[iR, ir, ix])[0])
    log(f'S0 minimum r_OO {x0[0]:.4f} A, a_COO {x0[1]:.2f} deg, r_CO {x0[2]:.4f} A (Jacobi R {R0:.3f} A, r {r0:.3f} A, '
        f'gamma {np.degrees(np.arccos(c0)):.1f} deg); ground state E0 {E0:.4f} eV ({(E0 - Ewell) * EV_CM:.0f} cm-1 '
        f'above the grid minimum near it; diabatic populations ' + ' '.join(f'{p:.3f}' for p in pop)
        + f'; {time.time() - t0:.0f} s); edge amplitude {np.abs(phi[-1]).max():.1e}')
    phi_full = np.zeros(g.shape + (nmat,))
    phi_full[:nR] = phi
    # transition dipoles
    kind, tdm = _tdm_model(run)
    if kind != 'diabatic' and wc['tdm'] == 'diabatic':
        raise SystemExit('[uv_wp] tdm = "diabatic" needs models/tdm_diabatic.pt ([uv_dyn] tdm_kind = "diabatic")')
    if tdm.n_basis != nmat:
        raise SystemExit(f'TDM basis {tdm.n_basis} states, energy matrix {nmat}')
    roo, a, rco, _ = gs.model_coords()
    Xg = np.stack([roo.ravel(), a.ravel(), rco.ravel()], 1)
    import torch
    if wc['tdm'] == 'condon':
        with torch.no_grad():
            mu = tdm.basis_matrix(np.asarray(x0, float)[None]).numpy()[0]          # (n, n, 2)
        mu_full = mu
    else:
        with torch.no_grad():
            mu = np.concatenate([tdm.basis_matrix(Xg[i:i + 20000]).numpy() for i in range(0, len(Xg), 20000)])
        mu_full = np.zeros(g.shape + mu.shape[1:])
        mu_full[:nR] = mu.reshape(gs.shape + mu.shape[1:])
    exc = [int(k) for k in wc['excited']]
    # eigenvectors of the uncapped matrix where the ground state lives (capping makes eigenvalues degenerate)
    Vraw, _ = potential_on_grid(gs, _matrix_fn(model), nmat, e_cap=1e9, r_oo_min=float(wc['r_oo_min']),
                                d_co2_min=float(wc['d_co2_min']))
    _, Uraw = np.linalg.eigh(Vraw)
    Ufull = np.broadcast_to(np.eye(nmat), g.shape + (nmat, nmat)).copy()
    Ufull[:nR] = Uraw
    del Vraw, Uraw
    psi0, norms = initial_packets(V, phi_full, mu_full, exc, U=Ufull)
    del Ufull
    log(f'initial packets ({wc["tdm"]} transition dipoles onto adiabats {exc}): |mu|^2 x {norms[0]:.4f}, '
        f'y {norms[1]:.4f} a.u. (total {norms.sum():.4f}; |mu| {np.sqrt(norms.sum()) * 2.541746:.2f} D)')
    np.savez(path, key=key, V=V, phi0=phi_full, psi0=psi0, norms=norms, E0=E0, x0=x0, jacobi0=[R0, r0, c0],
             pop0=pop)
    return path


def _uv_model_path(run):
    return run.cfg['uv'].get('model', '')


# ------------------------------------------------------------------------------------------------ propagation worker
def _prop_worker(args):
    run_path, comp, threads = args
    os.environ['OMP_NUM_THREADS'] = str(threads)
    from ..dynamics.wavepacket3d import WavepacketModel
    run = W.Run(run_path)
    wc = _wp(run)
    g = _grid(wc)
    z = np.load(run.p('data', 'wp_setup.npz'), allow_pickle=False)
    wp = WavepacketModel(g, z['V'], workers=threads)
    E = float(z['E0']) + photon_grid(wc)
    psi0 = z['psi0'][comp]
    logf = open(run.p('logs', f'uv_wavepacket_{"xy"[comp]}.log'), 'a')

    def log(m):
        logf.write(f'[{time.strftime("%H:%M:%S")}] {m}\n'); logf.flush()
    log(f'polarization {"xy"[comp]}: |psi0|^2 {np.vdot(psi0, psi0).real:.4f}')
    out = wp.propagate(psi0, t_max=float(wc['t_max_fs']), dt=float(wc['dt_fs']), R_cap=float(wc['R_cap']),
                       w0=float(wc['cap_eV']), flux_R=float(wc['R_flux']), energies=E, log=log,
                       window_eV=float(wc['flux_window_eV']))
    np.savez(run.p('data', f'wp_{"xy"[comp]}.npz'), t=out['t'], C=out['C'], norm=out['norm'], A=out['A'],
             dA=out['dA'], R_f=out['R_f'], energies=out['energies'], n_cheb=out['n_cheb'], seconds=out['seconds'])
    log(f'done: {out["n_cheb"]} Chebyshev terms per step, {out["seconds"] / 60:.1f} min, final norm {out["norm"][-1]:.4f}')
    return comp, out['seconds'], float(out['norm'][-1])


# ------------------------------------------------------------------------------------------------ stage
def stage_uv_wavepacket(run, jobs=None):
    from ..dynamics.photo import band_stats
    from ..dynamics.wavepacket3d import (HBAR_EV_FS, product_distributions, spectrum_from_autocorrelation,
                                         tker_distribution)
    from .uv_band_close import band_moments, ting_curve
    wc = _wp(run)
    run.threads()
    t0 = time.time()
    path = setup(run, run.log)
    z = np.load(path, allow_pickle=False)
    E0 = float(z['E0'])
    todo = [c for c in (0, 1) if not run.p('data', f'wp_{"xy"[c]}.npz').exists()
            and float(z['norms'][c]) > 1e-8]
    jobs = int(jobs or wc['jobs'])
    threads = max(1, int(run.cfg['run'].get('threads', 4)) // max(1, min(jobs, len(todo) or 1)))
    if todo:
        run.log(f'propagating polarization(s) {", ".join("xy"[c] for c in todo)} to {wc["t_max_fs"]} fs '
                f'(dt {wc["dt_fs"]} fs), {min(jobs, len(todo))} process(es) x {threads} threads; progress in '
                f'logs/uv_wavepacket_x.log and _y.log')
        if min(jobs, len(todo)) > 1:
            ctx = mp.get_context('spawn')
            with ctx.Pool(min(jobs, len(todo))) as pool:
                for c, s, nrm in pool.imap_unordered(_prop_worker, [(str(run.path), c, threads) for c in todo]):
                    run.log(f'  polarization {"xy"[c]} done in {s / 60:.1f} min (norm left {nrm:.4f})')
        else:
            for c in todo:
                _, s, nrm = _prop_worker((str(run.path), c, threads))
                run.log(f'  polarization {"xy"[c]} done in {s / 60:.1f} min (norm left {nrm:.4f})')
    props = [dict(np.load(run.p('data', f'wp_{"xy"[c]}.npz'), allow_pickle=False)) for c in (0, 1)
             if run.p('data', f'wp_{"xy"[c]}.npz').exists()]
    if not props:
        raise SystemExit('no propagation results')
    g = _grid(wc)
    V = z['V']
    Eph = photon_grid(wc)
    t = props[0]['t']
    Csum = sum(p['C'] for p in props)
    res = {'model': _uv_model_path(run), 'grid': g.meta, 'E0_eV': E0, 'x0': dict(zip(['r_OO', 'a_COO', 'r_CO'],
                                                                                 map(float, z['x0']))),
           'ground_state_diabatic_populations': z['pop0'].tolist(), 'tdm': wc['tdm'], 'excited': wc['excited'],
           'mu2_au': z['norms'].tolist(), 't_max_fs': float(t[-1]), 'norm_left': [float(p['norm'][-1]) for p in props],
           'n_cheb': int(props[0]['n_cheb']), 'spectra': {}}
    ting = ting_curve()
    curves = {}
    for b in wc['broadening_eV']:
        S, sig = spectrum_from_autocorrelation(t, Csum, E0, Eph, window_eV=float(b))
        st = band_stats(Eph, sig)
        mo = band_moments(Eph, sig, *(EV_NM / np.array(TING_WINDOW_NM[::-1])))
        res['spectra'][f'{b:g}'] = {'band': st, 'moments_ting_window': mo,
                                    'shift_to_335nm_eV': float(EV_NM / EXP['peak_nm'] - st['peak_eV'])}
        curves[b] = (S, sig)
        run.log(f'spectrum (Gaussian {b:g} eV): peak {st["peak_eV"]:.3f} eV ({st["peak_nm"]:.0f} nm), FWHM '
                f'{st["fwhm_eV"]:.2f} eV, sigma_max {st["sigma_peak_cm2"]:.2e} cm^2, f {st["f_integrated"]:.3f}; '
                f'first moment in the Ting window {mo["mean_eV"]:.3f} eV')
    if ting is not None:
        Et, st_ = ting
        res['ting2014_moments'] = band_moments(Et, st_, *(EV_NM / np.array(TING_WINDOW_NM[::-1])))
    # alignment for products (the broadest curve's peak, as the ensemble band)
    bref = max(wc['broadening_eV'])
    shift = res['spectra'][f'{bref:g}']['shift_to_335nm_eV'] if wc['align'] == 'peak' else 0.0
    res['align'] = wc['align']
    res['shift_eV'] = shift
    # products: sum the state-resolved fluxes of the two polarizations
    S_ref = curves[min(wc['broadening_eV'])][0] if float(wc['flux_window_eV']) else None
    prods = None
    for p in props:
        pr = product_distributions(g, V, p, None, E0)
        if prods is None:
            prods = pr
        else:
            for a_, b_ in zip(prods, pr):
                a_['F'] = a_['F'] + b_['F']
    S0w, _ = spectrum_from_autocorrelation(t, Csum, E0, Eph, window_eV=float(wc['flux_window_eV']))
    Ftot = sum(p_['F'].sum(1) for p_ in prods)
    with np.errstate(divide='ignore', invalid='ignore'):
        pdiss = np.where(S0w > 1e-3 * S0w.max(), Ftot / (2 * np.pi * HBAR_EV_FS * S0w), np.nan)
    res['dissociation_probability'] = {'E_photon_eV': Eph[::10].tolist(), 'P': pdiss[::10].tolist(),
                                       'note': 'total flux at R_flux / (2 pi hbar S(E)); 1 = all absorbed '
                                               'population dissociates within t_max'}
    Vf = V[int(np.argmin(np.abs(g.R - float(props[0]['R_f']))))]
    off = np.abs(Vf - np.einsum('...ii->...i', Vf)[..., None] * np.eye(Vf.shape[-1])).max()
    res['R_flux'] = float(props[0]['R_f'])
    res['max_coupling_at_R_flux_eV'] = float(off)
    run.log(f'products at R = {res["R_flux"]:.2f} A (largest diabatic coupling there {off * 1000:.1f} meV); '
            f'internal states per diabatic state: {len(prods[0]["eps"])}; lowest eps ' +
            ', '.join(f'{p_["eps"].min():.3f}' for p_ in prods) + ' eV')
    grid_cm = np.arange(0.0, 20000.0, 25.0)
    rows = []
    res['wavelengths'] = {}
    for lam in wc['wavelengths_nm']:
        e_model = EV_NM / float(lam) - shift
        i = int(np.argmin(np.abs(Eph - e_model)))
        Et = E0 + Eph[i]
        d = tker_distribution(prods, Et, [p_['F'][i] for p_ in prods], grid_cm, float(wc['tker_width_cm']))
        if d is None:
            run.log(f'{lam} nm: no open channels')
            continue
        frac = d['mean_tker_eV'] / d['E_avl_eV']
        res['wavelengths'][f'{float(lam):g}'] = {
            'E_photon_eV': EV_NM / float(lam), 'E_photon_model_eV': float(Eph[i]), 'E_total_eV': float(Et),
            'P_dissociation': float(pdiss[i]) if np.isfinite(pdiss[i]) else None,
            'tker_mean_cm': d['mean_tker_eV'] * EV_CM, 'h2co_rot_mean_cm': d['mean_rot_eV'] * EV_CM,
            'h2co_vib_mean_cm': d['mean_vib_eV'] * EV_CM, 'E_avl_cm': d['E_avl_eV'] * EV_CM,
            'tker_fraction': frac, 'diabatic_state_shares': d['state_shares'],
            'experiment_tker_mean_cm': EXP['tker_mean_cm'].get(int(round(float(lam)))),
            'experiment_tker_fraction': EXP['tker_fraction']}
        rows.append([float(lam)] + list(d['P']))
        run.log(f'{lam} nm (model {Eph[i]:.3f} eV): <TKER> {d["mean_tker_eV"] * EV_CM:.0f} cm-1, '
                f'<E_rot(H2CO)> {d["mean_rot_eV"] * EV_CM:.0f}, <E_vib> {d["mean_vib_eV"] * EV_CM:.0f}, '
                f'E_avl {d["E_avl_eV"] * EV_CM:.0f} cm-1 (quantum: product ZPE excluded); TKER fraction {frac:.2f} '
                f'(exp {EXP["tker_fraction"]}); P_diss {pdiss[i]:.2f}')
    run.p('results', 'uv_wavepacket.json').write_text(json.dumps(res, indent=1, default=float))
    np.savetxt(run.p('tables', 'uv_wp_spectrum.csv'),
               np.c_[tuple([Eph, EV_NM / Eph] + [curves[b][1] for b in wc['broadening_eV']])], delimiter=',',
               header='E_photon_eV,nm,' + ','.join(f'sigma_{b:g}eV_cm2' for b in wc['broadening_eV']), comments='')
    if rows:
        np.savetxt(run.p('tables', 'uv_wp_tker.csv'), np.c_[grid_cm, np.array(rows)[:, 1:].T], delimiter=',',
                   header='tker_cm,' + ','.join(f'P_{r[0]:g}nm' for r in rows), comments='')
    np.savez(run.p('data', 'wp_autocorrelation.npz'), t=t, C=Csum)
    _figures(run, Eph, curves, ting, shift, grid_cm, rows, res)
    run.log(f'wrote results/uv_wavepacket.json, tables/uv_wp_spectrum.csv, uv_wp_tker.csv, figures/UVW1-2 '
            f'({(time.time() - t0) / 60:.1f} min)')


def _figures(run, Eph, curves, ting, shift, grid_cm, rows, res):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for b, (S, sig) in curves.items():
        ax[0].plot(Eph, sig * 1e17, lw=1.2, label=f'wavepacket, {b:g} eV')
        if b == max(curves):
            ax[0].plot(Eph + shift, sig * 1e17, lw=0.8, ls='--', label=f'shifted {shift:+.2f} eV')
    sp = run.p('tables', 'uv_spectrum.csv')
    if sp.exists():
        d = np.genfromtxt(sp, delimiter=',', names=True)
        ax[0].plot(d['E_eV'], d['sigma_0K_cm2'] * 1e17, color='0.5', lw=1, label='nuclear ensemble 0 K')
    if ting is not None:
        ax[0].plot(ting[0], ting[1] * 1e17, 'k', lw=1.5, label='Ting et al. 2014')
    ax[0].set(xlabel='photon energy (eV)', ylabel='sigma (1e-17 cm^2)', xlim=(2.6, 5.2))
    ax[0].legend(fontsize=7)
    ax[0].set_title('Absorption: 3-D wavepacket on the learned matrix')
    x = Eph
    P = res.get('dissociation_probability', {})
    if P:
        a2 = ax[0].twinx()
        a2.plot(P['E_photon_eV'], P['P'], 'r:', lw=1)
        a2.set_ylim(0, 1.2)
        a2.set_ylabel('P(dissociation by t_max)', color='r')
    for r in rows:
        ax[1].plot(grid_cm, r[1:], label=f'{r[0]:g} nm')
    for lam, v in EXP['tker_mean_cm'].items():
        ax[1].axvline(v, color='k', ls=':', lw=0.8)
    ax[1].set(xlabel='TKER (cm-1)', ylabel='P (normalised)', xlim=(0, 15000))
    ax[1].legend(fontsize=7)
    ax[1].set_title('Quantum TKER (dotted: experimental means)')
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVW1_wp_spectrum.png'), dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ uv_fssh3
_W3 = {}


def _w3_init(run_path):
    os.environ['OMP_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    from ..dynamics.triatomic import TriatomicSurface
    run = W.Run(run_path)
    model, ns, _ = _model(run)
    _W3.update(ts=TriatomicSurface(model, n_states=ns), wc=_wp(run))


def _w3(task):
    from ..dynamics.photo import run_fssh
    from ..dynamics.triatomic import fragment_energies3
    ts, wc = _W3['ts'], _W3['wc']
    rng = np.random.default_rng(task['seed'])
    o = run_fssh(ts, np.array(task['R']), np.array(task['V']), task['state'], dt=float(wc['fssh_dt_fs']),
                 t_max=float(wc['fssh_t_max_fs']), r_diss=float(wc['fssh_r_diss']), decoherence=0.1, rng=rng,
                 every=20)
    o.pop('record')
    if o['outcome'] == 'dissociated':
        o['parts'] = fragment_energies3(ts, np.array(o['R_end']), np.array(o['v_end']), o['state'])
    return {**{k: task[k] for k in ('id', 'wavelength_nm', 'sample', 'state', 'E_photon_model_eV')}, **o}


def stage_uv_fssh3(run, jobs=None):
    import torch
    from ..dynamics.photo import oscillator_strength
    from ..dynamics.triatomic import TriatomicSurface, triatomic_wigner
    from ..tdm import eigenvectors
    wc = _wp(run)
    run.threads()
    model, ns, _ = _model(run)
    ts = TriatomicSurface(model, n_states=ns)
    R0 = ts.minimize()
    x0 = ts.coords(R0)
    rng = np.random.default_rng(int(wc['seed']))
    ens = triatomic_wigner(ts, R0, int(wc['fssh_samples']), rng)
    P = ens['positions']
    X = np.array([ts.coords(R) for R in P])
    with torch.no_grad():
        M = model.matrix(X)
    M = M.detach().numpy() if hasattr(M, 'detach') else np.asarray(M)
    E, U = np.linalg.eigh(M)
    kind, tdm = _tdm_model(run)
    MU = tdm.adiabatic(X, eigenvectors(model, X)) if kind == 'diabatic' else tdm.adiabatic(X)
    dE = E[:, 1:ns] - E[:, [0]]
    f = oscillator_strength(dE, MU[:, 0, 1:ns, :])
    kb = int(np.argmax(f.mean(0)) + 1)                    # bright state: largest mean oscillator strength
    run.log(f'3-atom S0 minimum ' + ', '.join(f'{n} {v:.4f}' for n, v in zip(ts.names, x0)) + '; modes '
            + ', '.join(f'{v:.0f}' for v in ens['freq_cm']) + f' cm-1, ZPE {ens["zpe_eV"]:.3f} eV; bright state S{kb}, '
            f'mean vertical {dE[:, kb - 1].mean():.3f} +- {dE[:, kb - 1].std():.3f} eV, f {f[:, kb - 1].mean():.3f}')
    wpj = run.p('results', 'uv_wavepacket.json')
    if wc['align'] == 'peak' and wpj.exists():
        shift = float(json.loads(wpj.read_text())['shift_eV'])
        how = 'the wavepacket band (results/uv_wavepacket.json)'
    elif wc['align'] == 'peak':
        from ..dynamics.photo import band_stats, ensemble_spectrum
        Eg = np.arange(2.4, 6.0, 0.002)
        sig = ensemble_spectrum(dE[:, kb - 1:kb], f[:, kb - 1:kb], Eg, 0.05)
        sig = sig[0] if isinstance(sig, tuple) else sig
        shift = EV_NM / EXP['peak_nm'] - band_stats(Eg, sig)['peak_eV']
        how = 'this ensemble\'s band (no wavepacket results yet)'
    else:
        shift, how = 0.0, 'none'
    run.log(f'photon energies shifted by {shift:+.3f} eV ({how})')
    tasks = []
    for lam in wc['wavelengths_nm']:
        e_model = EV_NM / float(lam) - shift
        w = float(wc['fssh_window_eV'])
        for _ in range(8):
            cand = np.where(np.abs(dE[:, kb - 1] - e_model) < w)[0]
            if len(cand) >= 20:
                break
            w *= 2
        p = f[cand, kb - 1] / f[cand, kb - 1].sum()
        idx = rng.choice(cand, size=int(wc['fssh_n_traj']), replace=True, p=p)
        run.log(f'{lam} nm: model photon {e_model:.3f} eV, {len(set(idx.tolist()))} distinct starts within {w:.3f} eV')
        for j, i in enumerate(idx):
            tasks.append({'id': f'{lam}_{j}', 'wavelength_nm': float(lam), 'sample': int(i), 'state': kb,
                          'seed': int(wc['seed']) * 7919 + j + int(lam) * 1013, 'E_photon_model_eV': e_model,
                          'R': P[i].tolist(), 'V': ens['velocities'][i].tolist()})
    out = run.p('data', 'fssh3.jsonl')
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done[r['id']] = r
    todo = [t for t in tasks if t['id'] not in done]
    jobs = int(jobs or wc['fssh_jobs'])
    run.log(f'{len(tasks)} trajectories ({len(done)} done), {jobs} processes, dt {wc["fssh_dt_fs"]} fs')
    t0 = time.time()
    if todo:
        ctx = mp.get_context('spawn')
        with ctx.Pool(jobs, initializer=_w3_init, initargs=(str(run.path),)) as pool, open(out, 'a') as fh:
            for n, r in enumerate(pool.imap_unordered(_w3, todo), 1):
                fh.write(json.dumps(r, default=float) + '\n'); fh.flush()
                done[r['id']] = r
                if n % max(1, len(todo) // 10) == 0 or n == len(todo):
                    run.log(f'  {n}/{len(todo)} ({time.time() - t0:.0f} s)')
    results = [done[t['id']] for t in tasks if t['id'] in done]
    # asymptotic state energies (CH2O at its minimum, O far): E_avl = E_tot - E_asym(state)
    rg = np.linspace(1.05, 1.75, 141)
    Xa = np.c_[np.full(len(rg), 12.0), np.full(len(rg), float(x0[1])), rg]
    with torch.no_grad():
        Ea = np.linalg.eigvalsh(np.asarray(model.matrix(Xa)))
    Easym = Ea.min(0)
    summ = {'shift_eV': shift, 'bright_state': kb, 'zpe_eV': ens['zpe_eV'], 'freq_cm': ens['freq_cm'].tolist(),
            'x0': dict(zip(ts.names, map(float, x0))), 'wavelengths': {}}
    wp = json.loads(wpj.read_text()) if wpj.exists() else None
    fssh5 = run.p('results', 'uv_fssh.json')
    f5 = json.loads(fssh5.read_text()) if fssh5.exists() else None
    for lam in wc['wavelengths_nm']:
        rs = [r for r in results if abs(r['wavelength_nm'] - float(lam)) < 1e-9]
        diss = [r for r in rs if r['outcome'] == 'dissociated' and not r['unstable']]
        if not diss:
            continue
        tk = np.array([r['tker_eV'] for r in diss])
        eav = np.array([r['E_tot'] - Easym[r['state']] for r in diss])
        rot = np.array([r['parts']['rot'] for r in diss])
        co = np.array([r['parts']['co'] for r in diss])
        row = {'n': len(rs), 'dissociated': len(diss), 'tker_mean_cm': float(tk.mean() * EV_CM),
               'tker_sd_cm': float(tk.std() * EV_CM), 'h2co_rot_mean_cm': float(rot.mean() * EV_CM),
               'h2co_co_mean_cm': float(co.mean() * EV_CM), 'E_avl_classical_cm': float(eav.mean() * EV_CM),
               'tker_fraction_classical': float((tk / eav).mean()),
               'final_states': {f'S{k}': int(sum(r['state'] == k for r in diss)) for k in range(ns)},
               'mean_t_fs': float(np.mean([r['t_end'] for r in diss])),
               'hops_mean': float(np.mean([len(r['hops']) for r in diss])),
               'tker_hist_cm': np.histogram(tk * EV_CM, bins=np.arange(0, 20001, 500))[0].tolist()}
        if wp and f'{float(lam):g}' in wp.get('wavelengths', {}):
            q = wp['wavelengths'][f'{float(lam):g}']
            row['quantum_tker_mean_cm'] = q['tker_mean_cm']
            row['quantum_h2co_rot_mean_cm'] = q['h2co_rot_mean_cm']
            row['quantum_h2co_vib_mean_cm'] = q['h2co_vib_mean_cm']
        if f5:
            w5 = [v for k, v in f5.get('wavelengths', {}).items() if abs(float(k) - float(lam)) < 1e-6]
            if w5 and isinstance(w5[0].get('tker_cm'), dict):
                row['five_atom_fssh_tker_mean_cm'] = w5[0]['tker_cm']['mean']
        row['experiment_tker_mean_cm'] = EXP['tker_mean_cm'].get(int(round(float(lam))))
        summ['wavelengths'][f'{float(lam):g}'] = row
        run.log(f'{lam} nm: {len(diss)}/{len(rs)} dissociated; classical 3-atom <TKER> {row["tker_mean_cm"]:.0f} cm-1'
                + (f', quantum {row["quantum_tker_mean_cm"]:.0f}' if 'quantum_tker_mean_cm' in row else '')
                + (f', 5-atom FSSH {row["five_atom_fssh_tker_mean_cm"]:.0f}' if row.get('five_atom_fssh_tker_mean_cm') else '')
                + (f', experiment {row["experiment_tker_mean_cm"]:.0f}' if row['experiment_tker_mean_cm'] else '')
                + f'; <E_rot> {row["h2co_rot_mean_cm"]:.0f}, <E_CO> {row["h2co_co_mean_cm"]:.0f} cm-1')
    run.p('results', 'uv_fssh3.json').write_text(json.dumps(summ, indent=1, default=float))
    _figure3(run, summ)
    run.log('wrote results/uv_fssh3.json, figures/UVW3_quantum_vs_classical.png')


def _figure3(run, summ):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lams = sorted(float(k) for k in summ['wavelengths'])
    if not lams:
        return
    rows = [summ['wavelengths'][f'{l:g}'] for l in lams]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(lams, [r['tker_mean_cm'] for r in rows], 'o-', label='classical FSSH, 3-atom model')
    q = [r.get('quantum_tker_mean_cm') for r in rows]
    if any(v is not None for v in q):
        ax.plot(lams, [np.nan if v is None else v for v in q], 's-', label='quantum wavepacket, same Hamiltonian')
    f5 = [r.get('five_atom_fssh_tker_mean_cm') for r in rows]
    if any(v is not None for v in f5):
        ax.plot(lams, [np.nan if v is None else v for v in f5], '^--', label='FSSH, 5-atom restrained model')
    ex = [(l, r['experiment_tker_mean_cm']) for l, r in zip(lams, rows) if r['experiment_tker_mean_cm']]
    if ex:
        ax.plot(*zip(*ex), 'k*', ms=12, label='experiment (Vansco 2017)')
    ax.set(xlabel='wavelength (nm)', ylabel='mean TKER (cm-1)')
    ax.legend(fontsize=8)
    ax.set_title('Kinetic energy release: quantum vs classical nuclei')
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVW3_quantum_vs_classical.png'), dpi=150)
    plt.close(fig)
