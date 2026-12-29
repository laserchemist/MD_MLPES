"""Work package 4 of the CH2OO UV close-out: free the symmetric CH2 motion (r_CH, a_HCO) in the diabatic surface.

    python -m diabml.workflow.ch2oo ch2_lift   RUN    # 3-D data (r_OO, a_COO, r_CO) -> 5-D files in RUN/data/lifted/
    python -m diabml.workflow.ch2oo refs       RUN    # [refs] file = "data/lifted/refs.npz" (active run: base + library)
    python -m diabml.workflow.ch2oo ladder     RUN
    python -m diabml.workflow.ch2oo ch2_sample RUN    # -> data/proposed.npz: CH2-displaced points along trajectories
    python -m diabml.workflow.ch2oo compute    RUN    # ORCA, as for any proposed points
    python -m diabml.workflow.ch2oo merge      RUN
    python -m diabml.workflow.ch2oo train      RUN    # 5-D model; the frame's asymptote now depends on CH2 as well

Why. The surfaces so far describe r_OO, a_COO and r_CO; the CH2 group is held at its reactant geometry by
restraints that are the same on every state, so it cannot take energy from the reaction. The CH2 force test
(uv_ch2_force) measured what that misses along the trajectories: ab initio minus model, the CH2 reorganization
energy is 0.04 eV near Franck-Condon and grows to ~0.14 eV beyond r_OO 2.2 A, and almost all of it is in the
*symmetric* combinations, the mean C-H bond and the mean H-C-O angle (the rock and the antisymmetric stretch carry
< 0.01 eV). Those two are exactly the coordinates the workflow already knows (diabml.workflow.ch2oo.AXES r_CH,
a_HCO: both H moved together, Cs symmetry kept, so the data stay A' and the SA-CASSCF set-up is unchanged), and
which the restraints already free when a model has them (diabml.dynamics.ch2oo.reduced_restraints). So this
package only has to supply data and a model in five coordinates.

ch2_lift. Every existing reference point was computed at r_CH = 1.08 A, a_HCO = 120 deg (meta['fixed'] of the
data), so it is a valid 5-D point once those two values are written as columns. The stage does that for the
reference data, the ab initio couplings (nacs.npz), the ORCA orbital library (orca_orbitals.json, so new points
start from the nearest old orbitals) and the PySCF orbital library if present. Output in RUN/data/lifted/; [refs]
file points there. The UV runs' data ([ch2_free] uv_data: refs.npz with its row-aligned transition dipoles tdm.npz
and couplings nacs.npz, from run 28) are lifted the same way into RUN/data/lifted/uv/.

ch2_sample. New points where the 5-D dynamics will go:
  - trajectory frames: [ch2_free] n_traj dissociating FSSH trajectories per wavelength of the source UV run
    (default the best package-2 run, 34_uv_exit2_s2), run again with positions recorded, a frame every dt_frame_fs
    while r_OO <= r_max; plus n_wigner ground-state (Wigner) geometries of that run for the well and the
    Franck-Condon zone;
  - at each such skeleton, n_draw CH2 geometries: with probability uniform_fraction uniform in the box
    (r_CH_box, a_HCO_box), otherwise Gaussian (sd_r_CH, sd_a_HCO) around a centre that moves from the reactant
    CH2 (1.08 A, 120 deg) at r_OO <= 1.6 A to the product CH2 (product_ch2) at r_OO >= 3.0 A;
  - farthest-point selection (scaled distances, [ch2_free] scales) against the existing data and each other, down
    to n_points or until nothing is farther than min_distance; n_points_wigner of them are taken from the Wigner
    candidates first (the ground-state CH2 curvature matters for the Wigner sampling and the band);
  - the asymptote block: at the data's largest r_OO (the frame's asymptote is built there), every combination of
    the existing far r_CO values with asym_r_CH x asym_a_HCO (a_COO fixed; it does not matter at 8 A). Without
    these the frame would know the CH2O fragment energy only as a function of r_CO, and a free C-H bond would feel
    no restoring force once O has left.
Written as data/proposed.npz in the format of the fill stage, so compute and merge run unchanged.

Asymptote. diabml.workflow.ch2oo.asymptote_table calls fit_asymptote_quad when the data have CH2 coordinates: the
r_CO table is made from the far points at the reference CH2 geometry (exactly as before), and a quadratic in the
CH2 coordinates (with their cross terms with r_CO) is least-squares fitted to the far points' residuals, one set of
coefficients per tabulated structure. The correction and its slope vanish at the reference CH2 geometry, so the
3-D limit is unchanged. If the far points do not vary the CH2 coordinates (the lifted data alone), a harmonic
fallback with the restraints' force constants is used and a warning is logged.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import ch2oo as W
from . import config as C

CH2 = ('r_CH', 'a_HCO')
SKELETON = ('r_OO', 'a_COO', 'r_CO')
# scale of one unit in the asymptote's quadratic (so the coefficients are of similar size)
QUAD_SCALE = {'r_CH': 0.05, 'a_HCO': 5.0, 'r_CO': 0.05}
# restraint force constants of diabml.dynamics.ch2oo.reduced_restraints (k_bond eV/A^2, k_angle eV/rad^2): moving
# both bonds (angles) by d costs k d^2. Used only as the fallback asymptote when the data do not vary the CH2 far out.
FALLBACK_K = {'r_CH': 30.0, 'a_HCO': 4.0 * np.radians(1.0) ** 2}        # eV per (A^2 | deg^2) of the mean coordinate


# ------------------------------------------------------------------------------------------------ lifting
def lifted_names(names, add=CH2):
    """The coordinate names after lifting, in the workflow's order (diabml.workflow.ch2oo.AXES)."""
    return [a for a in W.AXES if a in names or a in add]


def lift_coords(X, names, fixed=None, add=CH2):
    """(N, len(names)) coordinates -> (N, n5) with the columns in `add` filled from `fixed` (the data's meta
    'fixed', names as in AXES) or, failing that, the CH2OO reference geometry. Returns (X5, names5)."""
    X = np.atleast_2d(np.asarray(X, float))
    rv = W._reference_values()
    fixed = dict(fixed or {})
    out_names = lifted_names(names, add)
    cols = []
    for a in out_names:
        if a in names:
            cols.append(X[:, list(names).index(a)])
        else:
            cols.append(np.full(len(X), float(fixed.get(a, rv[a]))))
    return np.stack(cols, 1) if len(X) else np.zeros((0, len(out_names))), out_names


def lift_refset(ref, add=CH2):
    """A RefSet in the lifted coordinates; the lifted coordinates leave meta['fixed'] (they are columns now)."""
    from ..refset import RefSet
    fixed = dict(ref.meta.get('fixed', {}))
    X5, names5 = lift_coords(ref.coords, ref.coord_names, fixed, add)
    meta = dict(ref.meta)
    meta['fixed'] = {k: v for k, v in fixed.items() if k not in names5}
    meta['grid_axes'] = names5
    meta['lifted'] = {'from': list(ref.coord_names), 'values': {a: float(X5[0, names5.index(a)]) if len(X5) else None
                                                                 for a in names5 if a not in ref.coord_names}}
    return RefSet(ref.name, X5, ref.energies.copy(), names5, dict(ref.extra), meta)


def lift_npz(src, dst, names, fixed, add=CH2):
    """Copy an npz with a 'coords' array (nacs.npz, orbitals.npz, tdm.npz) with its coordinates lifted. A
    'coord_names' entry (tdm.npz) is rewritten; a 'fixed' text entry (tdm.npz, a dict as text) loses the lifted
    coordinates."""
    z = np.load(src, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    nm = [str(v) for v in d['coord_names']] if 'coord_names' in d else list(names)
    X5, names5 = lift_coords(d['coords'], nm, fixed, add)
    d['coords'] = X5
    if 'coord_names' in d:
        d['coord_names'] = np.array(names5)
    if 'fixed' in d:
        try:
            f = json.loads(str(d['fixed']).replace("'", '"'))
            d['fixed'] = np.array(json.dumps({k: v for k, v in f.items() if k not in names5}))
        except ValueError:
            pass
    np.savez(dst, **d)
    return names5


def lift_orca_library(src, dst, fixed, add=CH2):
    """orca_orbitals.json (coord_names + points [{coords, gbw}]) with lifted coordinates (the .gbw files stay)."""
    d = json.loads(Path(src).read_text())
    X5, names5 = lift_coords([p['coords'] for p in d['points']], d['coord_names'], fixed, add)
    Path(dst).write_text(json.dumps({'coord_names': names5, 'points': [
        dict(p, coords=[float(v) for v in x]) for p, x in zip(d['points'], X5)]}))
    return len(d['points'])


def stage_ch2_lift(run, force=False):
    """[ch2_free] source (a data folder with refs.npz) -> RUN/data/lifted/ with CH2 columns added."""
    from ..refset import RefSet
    cf = run.cfg['ch2_free']
    src = C.resolve(cf['source'], run.path)
    out = run.p('data', 'lifted')
    if (out / 'refs.npz').exists() and not force:
        run.log(f'{out}/refs.npz exists (use --force to lift again); nothing to do')
        return
    if not (src / 'refs.npz').exists():
        raise SystemExit(f'[ch2_free] source = {cf["source"]}: {src}/refs.npz not found (the data folder of the run '
                         f'to extend, e.g. "../33_exit2/data")')
    out.mkdir(parents=True, exist_ok=True)
    ref = RefSet.load(src / 'refs.npz')
    if all(a in ref.coord_names for a in CH2):
        raise SystemExit(f'{src}/refs.npz already has {CH2}: nothing to lift')
    fixed = ref.meta.get('fixed', {})
    lr = lift_refset(ref)
    lr.meta = dict(lr.meta, copied_from=str(src / 'refs.npz'))
    lr.save(out / 'refs.npz')
    run.log(f'{src}/refs.npz: {len(ref)} points {ref.coord_names} -> {lr.coord_names} '
            f'(added {lr.meta["lifted"]["values"]})')
    for f in ('nacs.npz', 'orbitals.npz'):
        if (src / f).exists():
            lift_npz(src / f, out / f, ref.coord_names, fixed)
            run.log(f'  {f}: coordinates lifted')
    if (src / 'orca_orbitals.json').exists():
        n = lift_orca_library(src / 'orca_orbitals.json', out / 'orca_orbitals.json', fixed)
        run.log(f'  orca_orbitals.json: {n} library points lifted (new points start from these orbitals)')
    if (src / 'ladder.json').exists():
        shutil.copy(src / 'ladder.json', out / 'ladder.json')
    uvd = str(cf.get('uv_data') or '')
    if uvd:
        ud = C.resolve(uvd, run.path)
        if (ud / 'refs.npz').exists() and (ud / 'tdm.npz').exists():
            (out / 'uv').mkdir(exist_ok=True)
            uref = RefSet.load(ud / 'refs.npz')
            lu = lift_refset(uref)
            lu.meta = dict(lu.meta, copied_from=str(ud / 'refs.npz'))
            lu.save(out / 'uv' / 'refs.npz')
            for f in ('tdm.npz', 'nacs.npz'):
                if (ud / f).exists():
                    lift_npz(ud / f, out / 'uv' / f, uref.coord_names, uref.meta.get('fixed', {}))
            run.log(f'  UV data {ud} (refs {len(uref)} points + transition dipoles, rows aligned) lifted -> '
                    f'{out / "uv"} (copied into the UV runs of the 5-D model)')
        else:
            run.log(f'  WARNING: [ch2_free] uv_data = {uvd}: refs.npz / tdm.npz not found; the UV runs need them')
    run.log(f'lifted data in {out}; next: refs (with [refs] file = "data/lifted/refs.npz"), ladder, ch2_sample')


# ------------------------------------------------------------------------------------------------ asymptote
def fit_asymptote_quad(asy, ref, far, ch2, ridge=1e-8, log=None):
    """Fit the CH2 correction of an AsymptoteTable in place (see the module docstring). far: mask of the far
    points (largest r_OO). Returns a summary dict (also stored in asy.quad['info'])."""
    from ..frames import AsymptoteTable
    rv = W._reference_values()
    names = list(ch2) + (['r_CO'] if asy.j is not None else [])
    cols = [ref.coord_names.index(c) for c in names]
    center = [rv[c] for c in names]
    scale = [QUAD_SCALE[c] for c in names]
    n_lead = len(ch2)
    X = ref.coords[far]
    E = ref.energies[far, :asy.vals.shape[1]]
    ok = np.all(np.isfinite(E), 1)
    X, E = X[ok], E[ok]
    asy.quad = None
    base = asy(X)[:, :E.shape[1]]
    F = AsymptoteTable.quad_features(X, cols, center, scale, np)
    keep = _lead_columns(len(names), n_lead)
    F = F[:, keep]
    varies = [np.ptp(X[:, c]) > 1e-6 for c in cols[:n_lead]]
    info = {'names': names, 'n_far': int(len(X)), 'varies': dict(zip(ch2, map(bool, varies)))}
    if not all(varies):
        coef = np.zeros((F.shape[1], E.shape[1]))
        for a, c in enumerate(ch2):                 # diagonal quadratic term z_a^2 of the fallback
            idx = _feature_index(len(names), n_lead, (a, a))
            coef[idx, :] = FALLBACK_K[c] * scale[a] ** 2
        info.update(kind='fallback (restraint force constants): the far data do not vary ' +
                    ', '.join(c for c, v in zip(ch2, varies) if not v))
        if log:
            log(f'  WARNING asymptote: {info["kind"]}')
    else:
        A = F.T @ F + ridge * np.eye(F.shape[1])
        coef = np.linalg.solve(A, F.T @ (E - base))
        res = E - base - F @ coef
        H = _ch2_hessian(coef, len(names), n_lead)
        info.update(kind='least squares', rms_residual_meV=(1000 * np.sqrt(np.mean(res ** 2, 0))).tolist(),
                    rms_correction_meV=(1000 * np.sqrt(np.mean((F @ coef) ** 2, 0))).tolist(),
                    min_curvature=[float(np.linalg.eigvalsh(h).min()) for h in H])
        if log:
            log(f'  asymptote CH2 correction from {len(X)} far points: rms residual '
                + ', '.join(f'{v:.0f}' for v in info['rms_residual_meV']) + ' meV; smallest curvature '
                + ', '.join(f'{v:.3f}' for v in info['min_curvature']) + ' eV per unit^2')
            if min(info['min_curvature']) <= 0:
                log('  WARNING asymptote: a structure has a non-positive CH2 curvature far out (add far points)')
    full = np.zeros((len(_lead_columns(len(names), 0)), E.shape[1]))
    full[keep] = coef
    asy.set_quad(cols, center, scale, full, info)
    return info


def _pairs(n):
    return [(a, b) for a in range(n) for b in range(a, n)]


def _lead_columns(n, n_lead):
    """Feature indices (AsymptoteTable.quad_features order: n linear terms, then pairs a <= b) that involve at least
    one of the first n_lead coordinates (n_lead = 0: all)."""
    if n_lead == 0:
        return list(range(n + len(_pairs(n))))
    lin = [a for a in range(n) if a < n_lead]
    quad = [n + k for k, (a, b) in enumerate(_pairs(n)) if a < n_lead]
    return lin + quad


def _feature_index(n, n_lead, pair):
    """Position of the product feature `pair` among _lead_columns(n, n_lead)."""
    full = n + _pairs(n).index(tuple(sorted(pair)))
    return _lead_columns(n, n_lead).index(full)


def _ch2_hessian(coef, n, n_lead):
    """Per structure, the Hessian of the correction in the n_lead CH2 coordinates (scaled units)."""
    lead = _lead_columns(n, n_lead)
    H = np.zeros((coef.shape[1], n_lead, n_lead))
    for k, (a, b) in enumerate(_pairs(n)):
        if a < n_lead and b < n_lead:
            c = coef[lead.index(n + k)]
            if a == b:
                H[:, a, a] = 2 * c
            else:
                H[:, a, b] = H[:, b, a] = c
    return H


# ------------------------------------------------------------------------------------------------ sampling
def ch2_center(r_oo, product, r_lo=1.6, r_hi=3.0):
    """Centre of the CH2 draws at each r_OO: reactant CH2 (reference geometry) for r_OO <= r_lo, product CH2 for
    r_OO >= r_hi, linear in between. Returns (N, 2): r_CH, a_HCO."""
    rv = W._reference_values()
    t = np.clip((np.asarray(r_oo, float) - r_lo) / (r_hi - r_lo), 0.0, 1.0)
    a = np.array([rv['r_CH'], rv['a_HCO']])
    b = np.array([float(product['r_CH']), float(product['a_HCO'])])
    return a[None] + t[:, None] * (b - a)[None]


def draw_ch2(skel, cf, rng):
    """CH2 geometries for skeleton points skel (M, 3: r_OO, a_COO, r_CO): (M * n_draw, 5) in AXES order."""
    n = int(cf['n_draw'])
    S = np.repeat(np.asarray(skel, float), n, 0)
    cen = ch2_center(S[:, 0], cf['product_ch2'])
    lo = np.array([cf['r_CH_box'][0], cf['a_HCO_box'][0]], float)
    hi = np.array([cf['r_CH_box'][1], cf['a_HCO_box'][1]], float)
    sd = np.array([cf['sd_r_CH'], cf['sd_a_HCO']], float)
    g = cen + rng.standard_normal(cen.shape) * sd
    u = lo + rng.random(cen.shape) * (hi - lo)
    pick = rng.random(len(S)) < float(cf['uniform_fraction'])
    D = np.where(pick[:, None], u, g)
    D = np.clip(D, lo, hi)
    return np.column_stack([S, D])


def farthest_points(C, existing, scales, n, min_distance):
    """Greedy farthest-point selection of up to n rows of C (scaled by `scales`) that are each more than
    min_distance from `existing` and from each other. Returns the chosen indices, in order."""
    Z = C / scales
    E = existing / scales
    d = np.full(len(Z), np.inf)
    for i in range(0, len(E), 2000):
        blk = E[i:i + 2000]
        d = np.minimum(d, np.sqrt(((Z[:, None, :] - blk[None]) ** 2).sum(-1)).min(1))
    out = []
    while len(out) < n:
        j = int(np.argmax(d))
        if not np.isfinite(d[j]) or d[j] < min_distance:
            break
        out.append(j)
        d = np.minimum(d, np.sqrt(((Z - Z[j]) ** 2).sum(1)))
    return out


def asymptote_block(base, cf):
    """Grid at the data's largest r_OO: far r_CO values x asym_r_CH x asym_a_HCO, without the existing points."""
    names = base.coord_names
    X = base.coords
    far = np.isclose(X[:, 0], X[:, 0].max())
    rco = np.unique(X[far, names.index('r_CO')])
    rows = []
    for c in rco:
        for h in cf['asym_r_CH']:
            for a in cf['asym_a_HCO']:
                x = {'r_OO': X[:, 0].max(), 'a_COO': float(cf['asym_a_COO']), 'r_CO': c, 'r_CH': h, 'a_HCO': a}
                rows.append([float(x[n]) for n in names])
    B = np.array(rows, float).reshape(-1, len(names))
    keep = [i for i, b in enumerate(B) if not np.any(np.all(np.isclose(X[far], b, atol=1e-6), 1))]
    return B[keep]


def trajectory_skeletons(src_run, cf, log):
    """Skeleton coordinates (r_OO, a_COO, r_CO), the frames' own r_CH/a_HCO and their states, from FSSH trajectories
    of the source UV run (rerun with positions) and from its Wigner ensemble."""
    import torch
    from ..dynamics.ch2oo import ch2oo_coordinates
    from .uv_ch2_force import rerun_frames, select_trajectories
    from .uv_dyn import _dyn, _photo_surface
    zp, fp = src_run.p('data', 'uv_ensemble.npz'), src_run.p('data', 'fssh.jsonl')
    if not zp.exists() or not fp.exists():
        raise SystemExit(f'{zp} or {fp} not found: the source UV run ([ch2_free] source_run) needs uv_spectrum and '
                         f'uv_fssh')
    ps, _ = _photo_surface(src_run)
    z = np.load(zp, allow_pickle=False)
    kb = int(z['bright_state'])
    results = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
    wls = cf.get('wavelengths_nm') or sorted({float(r['wavelength_nm']) for r in results})
    dc = _dyn(src_run)
    times = np.arange(0.0, float(cf['t_max_fs']) + 1e-9, float(cf['dt_frame_fs']))
    fn = ch2oo_coordinates(list(SKELETON) + list(CH2))
    rows, states, tags = [], [], []
    t0 = time.time()
    for wl in wls:
        sel = select_trajectories(results, wl, int(cf['n_traj']))
        nfr = 0
        for r in sel:
            fr, _ = rerun_frames(ps, z['positions'][r['sample']], z['velocities'][r['sample']], kb, r['seed'], dc,
                                 times, float(cf['r_max']))
            for f in fr:
                rows.append(fn(torch.as_tensor(f['R'])).detach().numpy())
                states.append(f['state'])
                tags.append(f'traj {wl:g}')
            nfr += len(fr)
        log(f'  {wl:g} nm: {len(sel)} trajectories rerun, {nfr} frames (r_OO <= {cf["r_max"]} A) '
            f'[{time.time() - t0:.0f} s]')
    nw = min(int(cf['n_wigner']), len(z['positions']))
    for R in z['positions'][:nw]:
        rows.append(fn(torch.as_tensor(R)).detach().numpy())
        states.append(0)
        tags.append('wigner')
    log(f'  {nw} Wigner geometries (ground-state well and Franck-Condon zone)')
    return np.array(rows, float), np.array(states, int), np.array(tags)


def stage_ch2_sample(run, force=False):
    from ..refset import RefSet
    from . import active as A
    cf = run.cfg['ch2_free']
    out = run.p('data', 'proposed.npz')
    if out.exists() and not force:
        run.log(f'{out.name} exists (use --force to sample again); nothing to do')
        return
    bp = run.p('data', 'base_refs.npz')
    if not bp.exists():
        raise SystemExit(f'{bp} not found: run ch2_lift and then refs first')
    base = RefSet.load(bp)
    if list(base.coord_names) != list(W.AXES):
        raise SystemExit(f'the base data have coordinates {base.coord_names}, not {W.AXES}: set [refs] file = '
                         f'"data/lifted/refs.npz" (after ch2_lift) and rerun refs')
    run.threads()
    rng = np.random.default_rng(int(cf['seed']))
    src = W.Run(C.resolve(cf['source_run'], run.path))
    run.log(f'CH2 sampling from {src.path}: trajectories at '
            f'{cf.get("wavelengths_nm") or "every wavelength in fssh.jsonl"}, {cf["n_traj"]} per wavelength')
    S5, st, tag = trajectory_skeletons(src, cf, run.log)
    lo, hi = base.coords.min(0), base.coords.max(0)
    inside = np.all((S5[:, :3] >= lo[:3]) & (S5[:, :3] <= hi[:3]), 1) if cf['inside_data'] else np.ones(len(S5), bool)
    run.log(f'{len(S5)} skeletons, {int(inside.sum())} inside the data box '
            + ', '.join(f'{n} {a:g}-{b:g}' for n, a, b in zip(SKELETON, lo[:3], hi[:3]))
            + f'; frames\' own CH2 (restrained) r_CH {np.ptp(S5[:, 3]):.3f} A, a_HCO {np.ptp(S5[:, 4]):.1f} deg spread')
    Cand = draw_ch2(S5[inside, :3], cf, rng)
    ctag = np.repeat(tag[inside], int(cf['n_draw']))
    sc = np.array([float(cf['scales'][n]) for n in base.coord_names])
    B = asymptote_block(base, cf)
    known = np.vstack([base.coords, B]) if len(B) else base.coords
    # the well and Franck-Condon zone first (n_points_wigner of the Wigner candidates): the trajectory frames there
    # are few, and the ground-state CH2 curvature sets the Wigner sampling and the band
    wig = np.where(ctag == 'wigner')[0]
    first = [int(wig[i]) for i in farthest_points(Cand[wig], known, sc, int(cf['n_points_wigner']),
                                                  float(cf['min_distance']))] if len(wig) else []
    rest = farthest_points(Cand, np.vstack([known, Cand[first]]) if first else known, sc,
                           max(0, int(cf['n_points']) - len(first)), float(cf['min_distance']))
    chosen = first + [j for j in rest if j not in set(first)]
    X = np.vstack([B, Cand[chosen]]) if len(B) else Cand[chosen]
    why = ['asymptote'] * len(B) + [str(t) for t in ctag[chosen]]
    run.log(f'{len(Cand)} CH2 candidates -> {len(chosen)} by farthest-point selection (min distance '
            f'{cf["min_distance"]} in units of {dict(zip(base.coord_names, sc.tolist()))}) + {len(B)} asymptote points '
            f'at r_OO {base.coords[:, 0].max():g} A = {len(X)} new geometries')
    nr = 4
    np.savez(out, coords=X, score=np.zeros(len(X)), mean=np.full((len(X), nr), np.nan),
             std=np.full((len(X), nr), np.nan), cand=Cand, cand_score=np.zeros(len(Cand)), round=A._round_of(base))
    with open(run.p('results', 'proposed.csv'), 'w') as fh:
        fh.write(','.join(base.coord_names + ['why']) + '\n')
        for x, w in zip(X, why):
            fh.write(','.join(f'{v:.4f}' for v in x) + f',{w}\n')
    summ = {'source_run': str(src.path), 'n_skeletons': int(len(S5)), 'n_inside': int(inside.sum()),
            'n_candidates': int(len(Cand)), 'n_selected': int(len(chosen)), 'n_asymptote': int(len(B)),
            'by_source': {t: int(sum(1 for w in why if w == t)) for t in sorted(set(why))},
            'ranges': {n: [float(X[:, j].min()), float(X[:, j].max())] for j, n in enumerate(base.coord_names)},
            'settings': {k: cf[k] for k in cf}}
    run.p('results', 'ch2_sample.json').write_text(json.dumps(summ, indent=1, default=float))
    _figure_sample(run, base, X, why)
    run.log(f'wrote data/proposed.npz, results/proposed.csv, results/ch2_sample.json, figures/CH2S1_sample.png; '
            f'by source {summ["by_source"]}; next: compute')
    return summ


def _figure_sample(run, base, X, why):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception:
        return
    names = base.coord_names
    j0, j1, j2 = names.index('r_OO'), names.index('r_CH'), names.index('a_HCO')
    asy = np.array([w == 'asymptote' for w in why])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    for a, (jx, jy) in zip(ax, ((j0, j1), (j0, j2), (j1, j2))):
        a.scatter(base.coords[:, jx], base.coords[:, jy], s=4, c='0.7', label=f'existing ({len(base)})')
        a.scatter(X[~asy, jx], X[~asy, jy], s=6, c='C0', label=f'new, trajectories/Wigner ({int((~asy).sum())})')
        a.scatter(X[asy, jx], X[asy, jy], s=10, c='C3', marker='s', label=f'new, asymptote ({int(asy.sum())})')
        a.set_xlabel(f'{W.LABEL[names[jx]]} ({W.UNITS[names[jx]]})')
        a.set_ylabel(f'{W.LABEL[names[jy]]} ({W.UNITS[names[jy]]})')
    ax[0].legend(fontsize=7)
    fig.suptitle('Package 4: new CH2-displaced reference points')
    fig.tight_layout()
    fig.savefig(run.p('figures', 'CH2S1_sample.png'), dpi=150)
    plt.close(fig)
