"""Is the UV band's position a reference-data error? Bright-state excitation energies at Franck-Condon geometries
at higher levels of theory than the data, compared with the model.

    python -m diabml.workflow.ch2oo uv_fc_check RUN [--jobs 6] [--orca /path/to/orca_folder]
        # needs RUN/data/uv_ensemble.npz and results/uv_spectrum.json (uv_spectrum stage)
        # -> results/uv_fc_check.json, tables/uv_fc_check.csv, figures/UVC1_fc_check.png

Why: the model's absorption band has the right width and strength but sits ~0.26 eV blue of experiment, and the
model's S1-S0 gap at FC agrees with its own SA-CASSCF(8,6)/cc-pVDZ + SC-NEVPT2 data. So the shift is in the
reference level, not the fit. This stage measures how much a larger active space and basis (and, as an independent
check, EOM-CCSD) move the bright-state gap, at the geometries the spectrum is built from.

Points: [uv_fc_check] n_points geometries from the stage's Wigner ensemble (data/uv_ensemble.npz): the sample
nearest the S0 minimum first, then farthest-point sampling in the model coordinates (each scaled by its spread), so
the points span the Franck-Condon region the band comes from. Each geometry is built from the model coordinates
(plus the data's fixed coordinates) exactly as the reference data were, so it is planar and Cs (A' roots).

Levels: every [uv_fc_check] active_spaces x bases combination, each an SA[nroots]-CASSCF + SC-NEVPT2 + QD-NEVPT2
run in ORCA. The data's own level (its active space and basis) is always added as the control: the same program
and settings as the larger levels, so the level effect is gap(level) - gap(control), free of ORCA/PySCF details.
EOM-CCSD (RHF reference, [uv_fc_check] eom_basis, no symmetry) runs at the first eom_points points when eom is on.

Bright state: the root with the largest oscillator strength in ORCA's absorption table for that flavour (CASSCF with
NEVPT2 diagonal energies -> SC; QD-NEVPT2 -> QD; EOM-CCSD). If ORCA printed no table, the model's bright state index.

Reading: if Delta = gap(level) - gap(model) is nearly constant over the points (sd, and the residual sd after a
linear fit in the coordinates, below ~0.05 eV), the fix is a constant (or linear) shift of the bright state and the
band moves by mean Delta: the json gives the corrected peak. If Delta varies more than that, the excited-state
data need recomputing at the better level and the model refitting.

Caveat: ORCA picks the starting active orbitals of a larger active space from the canonical RHF orbitals around the
HOMO-LUMO gap. The natural-orbital occupations of each run are logged (and stored): an active orbital with an
occupation above 1.98 or below 0.02 at the first point means the space did not take the intended valence orbitals.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import time

import numpy as np

from . import audit as AU
from . import ch2oo as W
from .method_cut import _run

HARTREE_EV = AU.HARTREE_EV
EV_NM = 1239.84198
_F = r'(-?\d+\.\d+)'
# ORCA 6 absorption rows: "  0-1A' ->  1-1A'   3.895207   31417.0   318.3   0.106040720 ..."
_ROW6 = re.compile(r"^\s*\d+-\S+\s*->\s*(\d+)-\S+\s+" + r'\s+'.join([_F] * 4), re.M)
# older ORCA rows: "   1   31417.0    318.3   0.106040720 ..." (state, cm-1, nm, fosc)
_ROW5 = re.compile(r'^\s*(\d+)\s+' + r'\s+'.join([_F] * 3) + r'\s', re.M)
_SECTIONS = {'casscf': 'CASSCF UV, CD spectra', 'sc': 'CASSCF (NEVPT2 diagonal energies) UV, CD spectra',
             'qd': 'QD-NEVPT2 UV, CD spectra'}


# ------------------------------------------------------------------------------------------------ parsing
def absorption_rows(text):
    """Rows of the first absorption table in text: [(root, E_eV, fosc)], or [] if none."""
    i = text.find('ABSORPTION SPECTRUM VIA TRANSITION ELECTRIC DIPOLE MOMENTS')
    if i < 0:
        return []
    j = text.find('SPECTRUM VIA', i + 20)                       # the next table (CD, velocity, ...) ends this one
    block = text[i:j if j > 0 else i + 6000]
    rows = [(int(m[0]), float(m[1]), float(m[4])) for m in _ROW6.findall(block)]
    if rows:
        return rows
    return [(int(m[0]), float(m[1]) / 8065.54393, float(m[3])) for m in _ROW5.findall(block)]


def parse_tables(text):
    """{'casscf'|'sc'|'qd': [(root, E_eV, fosc)]} from the three UV sections of a CASSCF/NEVPT2 run."""
    out = {}
    for key, head in _SECTIONS.items():
        # 'CASSCF UV, CD' also occurs inside no other header, but the SC header contains 'UV, CD spectra' too:
        # find each header at the start of its own line
        m = re.search(r'^' + re.escape(head), text, re.M)
        if m:
            rows = absorption_rows(text[m.start():])
            if rows:
                out[key] = rows
    return out


def no_occupations(text):
    """The last CASSCF natural-orbital occupation line (N(occ)=...) or []."""
    m = re.findall(r'N\(occ\)=\s*([\d.\s]+)', text)
    return [float(v) for v in m[-1].split()] if m else []


def parse_cas(path, nroots):
    """Energies (AU.parse_orca) plus absorption tables and NO occupations of one SA-CASSCF/NEVPT2 run, or None."""
    r = AU.parse_orca(path, nroots)
    if r is None or len(r.get('sc', [])) < 2:
        return None
    t = path.read_text(errors='replace')
    r['tables'] = parse_tables(t)
    r['n_occ'] = no_occupations(t)
    return r


def parse_eom(path):
    """{'roots': [E_eV], 'lead': [(from, to) of each root's largest single excitation], 'homo', 'table'} from an
    ORCA EOM-CCSD run, or None."""
    if not path.exists():
        return None
    t = path.read_text(errors='replace')
    if 'TERMINATED NORMALLY' not in t:
        return None
    blocks = re.split(r'(?=IROOT\s*=\s*\d+:)', t)[1:]
    roots, lead = [], []
    for b in blocks:
        m = re.match(r'IROOT\s*=\s*\d+:\s+-?\d+\.\d+\s+au\s+' + _F + r'\s+eV', b)
        if not m:
            continue
        roots.append(float(m.group(1)))
        body = b.split('Percentage singles')[0]
        singles = [(abs(float(a)), int(i), int(j))
                   for a, i, j in re.findall(r'^\s*(-?\d+\.\d+)\s+(\d+)\s*->\s*(\d+)\s*$', body, re.M)]
        lead.append(max(singles)[1:] if singles else (-1, -1))
    if not roots:
        return None
    nel = re.findall(r'Number of Electrons\s+NEL\s+\.*\s*(\d+)', t)
    homo = int(nel[-1]) // 2 - 1 if nel else -1
    return {'roots': roots, 'lead': lead, 'homo': homo, 'table': absorption_rows(t)}


def bright_gap(r, flavour, kb):
    """(gap eV, fosc or nan, root, how) of the bright state in one run, for flavour 'sc' or 'qd'."""
    rows = r.get('tables', {}).get(flavour)
    if rows:
        root, E, f = max(rows, key=lambda x: x[2])
        return E, f, root, 'table'
    e = r[flavour] if flavour == 'qd' else r['sc']
    if len(e) <= kb:
        return float('nan'), float('nan'), kb, 'missing'
    return (e[kb] - e[0]) * HARTREE_EV, float('nan'), kb, 'model index'


def eom_bright(r, ref_gap):
    """(gap, fosc, how) of the bright EOM root: largest fosc if ORCA printed a table; else the lowest root whose
    leading excitation leaves the HOMO (the pi2 -> pi* B state; the lower n -> pi* root leaves HOMO-1); else the
    root nearest ref_gap."""
    if r['table']:
        _, E, f = max(r['table'], key=lambda x: x[2])
        return E, f, 'table'
    if r.get('homo', -1) >= 0:
        for E, (i, _) in zip(r['roots'], r.get('lead', [])):
            if i == r['homo']:
                return E, float('nan'), 'lowest root from the HOMO'
    E = min(r['roots'], key=lambda e: abs(e - ref_gap))
    return E, float('nan'), 'nearest to the control gap'


# ------------------------------------------------------------------------------------------------ inputs
def cas_input(atoms, spec, nel, norb, basis, nroots, maxcore, keywords='', moread=None):
    s = dict(spec, nelecas=int(nel), ncas=int(norb), basis=basis, nroots=int(nroots))
    t = AU.orca_input(atoms, s, moread=moread, qd=True, maxcore=maxcore)
    t = t.replace('written by diabml audit', 'written by diabml uv_fc_check')
    if keywords:
        t = re.sub(r'^(! .*)$', lambda m: m.group(1) + ' ' + keywords.strip(), t, count=1, flags=re.M)
    return t


def eom_input(atoms, basis, nroots, maxcore, keywords=''):
    lines = ['# written by diabml uv_fc_check: EOM-CCSD vertical excitations (RHF reference, no symmetry)',
             f'! EOM-CCSD {basis} TightSCF' + (' ' + keywords.strip() if keywords else ''),
             f'%maxcore {int(maxcore)}', '%mdci', f'  nroots {int(nroots)}', '  DoTDM true', 'end', '', '* xyz 0 1']
    lines += [f'{a:2s} {p[0]:15.9f} {p[1]:15.9f} {p[2]:15.9f}' for a, p in atoms]
    return '\n'.join(lines + ['*', ''])


def _btag(basis):
    return basis.lower().replace("-", "").replace("*", "s")


def level_name(nel, norb, basis, guess=''):
    return f'cas{int(nel)}{int(norb)}_{_btag(basis)}' + (f'_{guess}' if guess else '')


def mp2_input(atoms, basis, maxcore, keywords=''):
    """RI-MP2 natural orbitals (written to <name>.mp2nat): the start for a larger active space. Ordered by
    occupation, so ORCA's default active window around the HOMO-LUMO gap takes the most strongly correlated ones."""
    lines = ['# written by diabml uv_fc_check: RI-MP2 natural orbitals as the CASSCF start',
             f'! RI-MP2 {basis} {basis}/C TightSCF UseSym' + (' ' + keywords.strip() if keywords else ''),
             f'%maxcore {int(maxcore)}', '%mp2', '  NatOrbs true', 'end', '', '* xyz 0 1']
    lines += [f'{a:2s} {p[0]:15.9f} {p[1]:15.9f} {p[2]:15.9f}' for a, p in atoms]
    return '\n'.join(lines + ['*', ''])


def parse_mp2nat(path):
    """The .mp2nat file of a finished RI-MP2 run (path to its .out), or None."""
    if not path.exists() or 'TERMINATED NORMALLY' not in path.read_text(errors='replace'):
        return None
    nat = path.with_suffix('.mp2nat')
    return str(nat.resolve()) if nat.exists() else None


# ------------------------------------------------------------------------------------------------ points
def pick_points(X, start, n, inside=None):
    """Indices: start first, then farthest-point sampling in X scaled by each column's spread."""
    s = X.std(0)
    s[s == 0] = 1.0
    Z = X / s
    pool = np.arange(len(X)) if inside is None or not inside.any() else np.where(inside)[0]
    chosen = [int(start)]
    d = np.linalg.norm(Z[pool] - Z[start], axis=1)
    while len(chosen) < min(n, len(pool)):
        k = int(pool[np.argmax(d)])
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(Z[pool] - Z[k], axis=1))
    return chosen


def _linfit_resid_sd(X, y):
    ok = np.isfinite(y)
    if ok.sum() < X.shape[1] + 3:
        return float('nan')
    A = np.c_[np.ones(ok.sum()), X[ok]]
    c = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    return float(np.std(y[ok] - A @ c, ddof=A.shape[1]) if ok.sum() > A.shape[1] else float('nan'))


def _stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {'n': 0, 'mean': float('nan'), 'sd': float('nan'), 'min': float('nan'), 'max': float('nan')}
    return {'n': int(len(v)), 'mean': float(v.mean()), 'sd': float(v.std()), 'min': float(v.min()),
            'max': float(v.max())}


# ------------------------------------------------------------------------------------------------ stage
def stage_uv_fc_check(run, jobs=None, orca=None):
    from ..geometry import ch2oo_xyz
    fc, cc = run.cfg['uv_fc_check'], run.cfg['compute']
    jobs = int(jobs or fc.get('jobs') or cc['jobs'])
    zp, sp = run.p('data', 'uv_ensemble.npz'), run.p('results', 'uv_spectrum.json')
    if not zp.exists() or not sp.exists():
        raise SystemExit('data/uv_ensemble.npz or results/uv_spectrum.json not found: run the uv_spectrum stage first')
    z = np.load(zp, allow_pickle=False)
    spec_json = json.loads(sp.read_text())
    X, dE = np.asarray(z['coords'], float), np.asarray(z['dE'], float)
    names = [str(n) for n in z['names']]
    kb = int(z['bright_state'])
    model_gap = dE[:, kb - 1]
    ref = W.load_refs(run)
    spec = ref.meta.get('spec')
    if not spec:
        raise SystemExit('refs.npz has no CASSCF spec in its meta: cannot write the control level')
    fixed = ref.meta.get('fixed', {})
    unknown = [n for n in names if n not in W.KW]
    if unknown:
        raise SystemExit(f'cannot build geometries for coordinates {unknown}')

    def atoms_of(x):
        kw = {W.KW.get(k, k.lower()): float(v) for k, v in fixed.items()}
        kw.update({W.KW[n]: float(v) for n, v in zip(names, x)})
        return ch2oo_xyz(**kw)

    # points: nearest to the S0 minimum, then farthest-point sampling
    xmin = np.array([spec_json.get('minimum', {}).get(n, np.nan) for n in names])
    s = X.std(0)
    s[s == 0] = 1.0
    start = int(np.argmin(np.sum(((X - xmin) / s) ** 2, 1))) if np.all(np.isfinite(xmin)) else 0
    inside = np.asarray(z['inside'], bool) if (fc.get('inside_only', True) and 'inside' in z.files) else None
    pts = pick_points(X, start, int(fc['n_points']), inside)

    # levels: the control (the data's own level) first, then the requested ones
    ctrl = (int(spec['nelecas']), int(spec['ncas']), str(spec['basis']))
    # a space larger than the control starts from MP2 natural orbitals ([uv_fc_check] guess = "mp2no"); ORCA's
    # default start (canonical RHF orbitals around the HOMO-LUMO gap) took near-inactive orbitals for (12,10)
    guess = str(fc.get('guess') or '')
    levels = [ctrl + ('',)]
    for ne, no in fc['active_spaces']:
        for b in fc['bases']:
            g = guess if (guess and int(no) > ctrl[1]) else ''
            if (int(ne), int(no), b.lower(), g) not in [(a, c, d.lower(), e) for a, c, d, e in levels]:
                levels.append((int(ne), int(no), str(b), g))
    nroots = int(fc['nroots'])
    exe = AU._orca_exe(run, orca or cc.get('orca') or run.cfg['audit'].get('orca') or None)
    wd = run.p('data', 'uv_fc_check')
    wd.mkdir(exist_ok=True)
    maxcore, kwds = int(fc['maxcore']), str(fc.get('keywords') or '')
    eom_pts = pts[:int(fc['eom_points'])] if fc.get('eom') else []
    run.log(f'{len(pts)} points from data/uv_ensemble.npz (model bright state S{kb}); levels '
            + ', '.join(f'({a},{c})/{d}' + (f' from {e}' if e else '') for a, c, d, e in levels) + f' [control: ({ctrl[0]},{ctrl[1]})/{ctrl[2]}]'
            + (f'; EOM-CCSD/{fc["eom_basis"]} at {len(eom_pts)} points' if eom_pts else '')
            + f'; ORCA {exe}, {jobs} parallel')

    timeout = float(fc['timeout_s'])
    # MP2 natural orbitals first (one RI-MP2 per point and basis), when a level starts from them
    nat = {}
    mp2 = sorted({(i, b) for i in range(len(pts)) for _, _, b, g in levels if g == 'mp2no'})
    if mp2:
        for i, b in mp2:
            nm = f'p{i:03d}_mp2_{_btag(b)}'
            if not (wd / f'{nm}.inp').exists():
                (wd / f'{nm}.inp').write_text(mp2_input(atoms_of(X[pts[i]]), b, maxcore, kwds))
        run.log(f'  RI-MP2 natural orbitals: {len(mp2)} runs')
        with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
            list(ex.map(lambda ib: _run(exe, wd, f'p{ib[0]:03d}_mp2_{_btag(ib[1])}', timeout, parse_mp2nat), mp2))
        for i, b in mp2:
            nat[i, b.lower()] = parse_mp2nat(wd / f'p{i:03d}_mp2_{_btag(b)}.out')
        bad = [f'p{i:03d}_mp2_{_btag(b)}' for i, b in mp2 if nat[i, b.lower()] is None]
        if bad:
            raise SystemExit(f'RI-MP2 natural orbitals missing for {len(bad)} runs (first: {wd / bad[0]}.out): ORCA '
                             'failed or wrote no .mp2nat file')

    tasks = []                                                   # (point, level key, input name)
    for i, k in enumerate(pts):
        atoms = atoms_of(X[k])
        for ne, no, b, g in levels:
            lk = level_name(ne, no, b, g)
            nm = f'p{i:03d}_{lk}'
            if not (wd / f'{nm}.inp').exists():
                mo = nat.get((i, b.lower())) if g == 'mp2no' else None
                (wd / f'{nm}.inp').write_text(cas_input(atoms, spec, ne, no, b, nroots, maxcore, kwds, moread=mo))
            tasks.append((i, lk, nm))
        if k in eom_pts:
            nm = f'p{i:03d}_eom'
            if not (wd / f'{nm}.inp').exists():
                (wd / f'{nm}.inp').write_text(eom_input(atoms, fc['eom_basis'], int(fc['eom_nroots']), maxcore,
                                                        str(fc.get('eom_keywords') or '')))
            tasks.append((i, 'eom', nm))
    cas_check = lambda p: parse_cas(p, nroots)
    check = lambda t: parse_eom if t[1] == 'eom' else cas_check
    t0 = time.time()
    # the first point at every level first: stop early if ORCA rejects an input or the output is not understood
    first = [t for t in tasks if t[0] == 0]
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        list(ex.map(lambda t: _run(exe, wd, t[2], timeout, check(t)), first))
    for i, lk, nm in first:
        r = check((i, lk, nm))(wd / f'{nm}.out')
        if r is None:
            if lk == 'eom':
                run.log(f'  warning: EOM-CCSD at the first point failed or was not understood ({wd / nm}.out); '
                        'EOM skipped')
                tasks = [t for t in tasks if t[1] != 'eom']
                continue
            raise SystemExit(f'{lk} at the first point failed or its output was not understood: see {wd / nm}.out')
        if lk == 'eom':
            run.log(f'  first point EOM-CCSD roots (eV): ' + ', '.join(f'{e:.3f}' for e in r['roots'])
                    + (f'; table: {len(r["table"])} rows' if r['table'] else '; no absorption table found'))
            continue
        gq = bright_gap(r, 'qd', kb)
        occ = r['n_occ']
        odd = [o for o in occ if o > 1.98 or o < 0.02]
        run.log(f'  first point {lk}: QD bright gap {gq[0]:.3f} eV (root {gq[2]}, f {gq[1]:.3f}, {gq[3]}); '
                f'model {model_gap[pts[0]]:.3f} eV; NO occupations ' + ' '.join(f'{o:.3f}' for o in occ)
                + (f'  <- {len(odd)} nearly inactive: check the active orbitals' if odd else ''))
    rest = [t for t in tasks if t[0] != 0]
    done = 0
    with cf.ThreadPoolExecutor(max_workers=jobs) as ex:
        futs = [ex.submit(_run, exe, wd, t[2], timeout, check(t)) for t in rest]
        for f in cf.as_completed(futs):
            f.result()
            done += 1
            if done % 10 == 0 or done == len(rest):
                run.log(f'  {done + len(first)}/{len(tasks)} runs ({(time.time() - t0) / 60:.1f} min)')

    # collect
    lkeys = [level_name(*lv) for lv in levels]
    ck = lkeys[0]
    rows = []
    for i, k in enumerate(pts):
        row = {'point': i, 'sample': int(k), **{n: float(v) for n, v in zip(names, X[k])},
               'model_gap_eV': float(model_gap[k])}
        for lk in lkeys:
            r = cas_check(wd / f'p{i:03d}_{lk}.out')
            for fl in ('sc', 'qd'):
                g = bright_gap(r, fl, kb) if r else (float('nan'),) * 2 + (-1, 'failed')
                row[f'{lk}_{fl}_gap_eV'], row[f'{lk}_{fl}_f'] = float(g[0]), float(g[1])
                row[f'{lk}_{fl}_root'] = int(g[2])
            row[f'{lk}_n_occ'] = ' '.join(f'{o:.3f}' for o in (r['n_occ'] if r else []))
        if k in eom_pts:
            r = parse_eom(wd / f'p{i:03d}_eom.out')
            g = eom_bright(r, row[f'{ck}_qd_gap_eV']) if r else (float('nan'), float('nan'), 'failed')
            row['eom_gap_eV'], row['eom_f'], row['eom_how'] = float(g[0]), float(g[1]), g[2]
            row['eom_roots_eV'] = ' '.join(f'{e:.3f}' for e in (r['roots'] if r else []))
        else:
            row['eom_gap_eV'] = row['eom_f'] = float('nan')
            row['eom_how'] = row['eom_roots_eV'] = ''
        rows.append(row)

    Xp = X[pts]
    summary = {'control': ck, 'levels': {}}
    for lk in lkeys:
        s = {}
        for fl in ('sc', 'qd'):
            g = np.array([r[f'{lk}_{fl}_gap_eV'] for r in rows])
            d_model = g - np.array([r['model_gap_eV'] for r in rows])
            d_ctrl = g - np.array([r[f'{ck}_{fl}_gap_eV'] for r in rows])
            s[fl] = {'gap': _stats(g), 'minus_model': _stats(d_model), 'minus_control': _stats(d_ctrl),
                     'minus_model_linear_resid_sd': _linfit_resid_sd(Xp, d_model)}
        summary['levels'][lk] = s
    e = np.array([r['eom_gap_eV'] for r in rows])
    if np.isfinite(e).any():
        mg = np.array([r['model_gap_eV'] for r in rows])
        summary['eom'] = {'basis': fc['eom_basis'], 'gap': _stats(e), 'minus_model': _stats(e - mg),
                          'minus_control_qd': _stats(e - np.array([r[f'{ck}_qd_gap_eV'] for r in rows]))}
    band = spec_json.get('band', {})
    peak = band.get('peak_eV')
    corrected = {}
    if peak:
        for lk, s in summary['levels'].items():
            for fl in ('sc', 'qd'):
                m = s[fl]['minus_model']['mean']
                if np.isfinite(m):
                    corrected[f'{lk}_{fl}'] = {'shift_eV': m, 'peak_eV': peak + m, 'peak_nm': EV_NM / (peak + m)}
        if 'eom' in summary and np.isfinite(summary['eom']['minus_model']['mean']):
            m = summary['eom']['minus_model']['mean']
            corrected['eom'] = {'shift_eV': m, 'peak_eV': peak + m, 'peak_nm': EV_NM / (peak + m)}
    out = {'points': len(pts), 'bright_state_model': kb, 'coords': names, 'levels': [list(lv) for lv in levels],
           'level_keys': lkeys,
           'control': ck, 'nroots': nroots, 'eom_basis': fc['eom_basis'] if eom_pts else None,
           'model_band': {'peak_eV': peak, 'peak_nm': band.get('peak_nm')},
           'experiment_peak_nm': spec_json.get('experiment', {}).get('peak_nm', 335.0),
           'summary': summary, 'corrected_band': corrected, 'rows': rows, 'minutes': (time.time() - t0) / 60}
    run.p('results', 'uv_fc_check.json').write_text(json.dumps(out, indent=1, default=float))
    keys = list(rows[0])
    with open(run.p('tables', 'uv_fc_check.csv'), 'w') as fh:
        fh.write(','.join(keys) + '\n')
        for r in rows:
            fh.write(','.join(f'{r[c]:.6f}' if isinstance(r[c], float) else str(r[c]) for c in keys) + '\n')
    for lk, s in summary['levels'].items():
        for fl in ('sc', 'qd'):
            a, b = s[fl]['minus_model'], s[fl]['minus_control']
            run.log(f'{lk} {fl.upper()}-NEVPT2: bright gap {s[fl]["gap"]["mean"]:.3f} eV; minus model '
                    f'{a["mean"]:+.3f} +- {a["sd"]:.3f} (linear-fit residual sd '
                    f'{s[fl]["minus_model_linear_resid_sd"]:.3f}); minus control {b["mean"]:+.3f} +- {b["sd"]:.3f} eV')
    if 'eom' in summary:
        a = summary['eom']['minus_model']
        run.log(f'EOM-CCSD/{fc["eom_basis"]}: bright gap {summary["eom"]["gap"]["mean"]:.3f} eV; minus model '
                f'{a["mean"]:+.3f} +- {a["sd"]:.3f} eV ({a["n"]} points)')
    if peak:
        run.log(f'model band peak {peak:.3f} eV ({EV_NM / peak:.0f} nm); experiment {out["experiment_peak_nm"]:.0f} nm; '
                'shifted by mean(level - model): ' + ', '.join(f'{k} {v["peak_nm"]:.0f} nm'
                                                               for k, v in corrected.items()))
    _figure(run, rows, lkeys, names)
    run.log('wrote results/uv_fc_check.json, tables/uv_fc_check.csv, figures/UVC1_fc_check.png')


def _figure(run, rows, lkeys, names):
    plt = W._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    mg = np.array([r['model_gap_eV'] for r in rows])
    jo = names[0] if 'r_OO' not in names else 'r_OO'
    xo = np.array([r[jo] for r in rows])
    cols = ['0.35', '#2F6DB5', '#B03A2E', '#2E9A6B', '#C8873A', '#6B4FA0']
    for c, lk in zip(cols, lkeys):
        g = np.array([r[f'{lk}_qd_gap_eV'] for r in rows])
        ax[0].plot(mg, g, 'o', color=c, ms=5, label=f'{lk} QD')
        ax[1].plot(xo, g - mg, 'o', color=c, ms=5, label=f'{lk} QD')
    e = np.array([r['eom_gap_eV'] for r in rows])
    if np.isfinite(e).any():
        ax[0].plot(mg, e, '^', color='k', ms=7, mfc='none', label='EOM-CCSD')
        ax[1].plot(xo, e - mg, '^', color='k', ms=7, mfc='none', label='EOM-CCSD')
    lo, hi = np.nanmin(mg) - 0.2, np.nanmax(mg) + 0.2
    ax[0].plot([lo, hi], [lo, hi], color='0.6', lw=1)
    ax[0].set(xlabel='model bright-state gap (eV)', ylabel='ab initio bright-state gap (eV)',
              title='Bright-state vertical gap at FC geometries')
    ax[1].axhline(0, color='0.6', lw=1)
    ax[1].set(xlabel=f'{jo} (Å)' if jo.startswith('r') else jo, ylabel='level − model (eV)',
              title='Correction vs geometry (flat = a constant shift)')
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(run.p('figures', 'UVC1_fc_check.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
