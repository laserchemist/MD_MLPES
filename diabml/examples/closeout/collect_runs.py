#!/usr/bin/env python3
"""Gather the results of a family of runs (a sweep) into one folder with a labelled summary. Standard library.

    python3 examples/closeout/collect_runs.py runs "40_sttw_k*_s*" [--out runs/collected/40_sttw]

Every run's results/uv_fssh.json is called the same, so a set of them sent on its own loses which run, seed and
setting each came from. For each run folder matching the pattern this writes, under --out
(default <runs>/collected/<pattern without wildcards>):

    <run>/uv_fssh.json, <run>/uv_spectrum.json, <run>/config.toml, <run>/figures/*   copies, run name kept
    summary.csv        one row per run and wavelength: run, seed, model, state twist k, align, n_traj, TKER, ...
    summary_by_k.csv   the mean and spread over seeds for each (state twist k, wavelength)
    summary.md         the same two tables, with the experiment, ready to read or paste
    <name>.zip         everything above in one file to send

The labels come from each run's own config.toml (the [uv] model path gives the seed, [uv_dyn] state_twist_near
the S1 twist), not from the folder name, so the script works on any finished run, also ones made before it
existed. Nothing in the run folders is changed. Section 12 of docs/uv_closeout.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import statistics
import sys
import zipfile
from pathlib import Path

# columns of summary.csv: (header, function of the per-wavelength block of uv_fssh.json)
FIELDS = [
    ('n_traj', lambda w: w.get('n_traj')),
    ('dissociated', lambda w: w.get('dissociated')),
    ('bound_at_t_max', lambda w: w.get('bound_at_t_max')),
    ('tker_mean_cm', lambda w: (w.get('tker_cm') or {}).get('mean')),
    ('tker_sd_cm', lambda w: (w.get('tker_cm') or {}).get('sd')),
    ('tker_fwhm_cm', lambda w: w.get('tker_fwhm_cm')),
    ('eavl_zpe_corrected_cm', lambda w: w.get('Eavl_zpe_corrected_cm_mean')),
    ('tker_fraction_zpe_corrected', lambda w: w.get('tker_fraction_zpe_corrected')),
    ('beta_all', lambda w: w.get('beta')),
    ('beta_central', lambda w: ((w.get('beta_by_tker') or {}).get('central_fwhm') or {}).get('beta')),
    ('beta_slow', lambda w: ((w.get('beta_by_tker') or {}).get('slow_wing') or {}).get('beta')),
    ('beta_fast', lambda w: ((w.get('beta_by_tker') or {}).get('fast_wing') or {}).get('beta')),
    ('h2co_rot_cm', lambda w: (w.get('energy_partition') or {}).get('h2co_rot_cm')),
    ('t_diss_fs', lambda w: (w.get('t_diss_fs') or {}).get('mean')),
    ('hops_per_traj', lambda w: w.get('hops_per_traj')),
    ('energy_drift_eV_max', lambda w: w.get('energy_drift_eV_max')),
]
MEAN_OVER_SEEDS = ['tker_mean_cm', 'tker_fwhm_cm', 'tker_fraction_zpe_corrected', 'beta_central', 'h2co_rot_cm',
                   'bound_at_t_max']


def section(text: str, name: str) -> str:
    """The body of [name] in a TOML text ('' if absent)."""
    m = re.search(rf'(?ms)^\[{re.escape(name)}\]\s*\n(.*?)(?=^\[|\Z)', text)
    return m.group(1) if m else ''


def value(body: str, key: str):
    """A simple TOML value (string, number, bool or flat list of numbers) of key in a section body, else None."""
    m = re.search(rf'(?m)^\s*{re.escape(key)}\s*=\s*(.+?)\s*(?:#.*)?$', body)
    if not m:
        return None
    raw = m.group(1).strip()
    if raw[:1] in '"\'':
        return raw[1:-1]
    if raw in ('true', 'false'):
        return raw == 'true'
    if raw.startswith('['):
        return [float(v) for v in raw.strip('[]').split(',') if v.strip()]
    try:
        return float(raw)
    except ValueError:
        return raw


def labels(run: Path) -> dict:
    """What a run was: seed and model (from [uv] model), S1 state twist (from [uv_dyn]), alignment settings."""
    cfg = (run / 'config.toml').read_text() if (run / 'config.toml').exists() else ''
    uv, dyn = section(cfg, 'uv'), section(cfg, 'uv_dyn')
    model = value(uv, 'model') or ''
    m = re.search(r'seed(\d+)', str(model)) or re.search(r'_s(\d+)$', run.name)
    near = value(dyn, 'state_twist_near')
    bright = 1
    states = run / 'results' / 'uv_states.json'
    if states.exists():
        try:
            bright = int(json.loads(states.read_text()).get('bright_state', 1))
        except (ValueError, TypeError, AttributeError):
            pass
    k = near[bright] if isinstance(near, list) and len(near) > bright else None
    return {'run': run.name, 'seed': int(m.group(1)) if m else None, 'model': model,
            'state_twist_k': 'none' if k is None else k, 'align': value(dyn, 'align'),
            'fix_energy': value(dyn, 'fix_energy'), 'sample_out_of_plane': value(dyn, 'sample_out_of_plane'),
            'twist_k_restraint': value(dyn, 'twist_k')}


def rows_for(run: Path) -> list[dict]:
    """One summary row per wavelength of the run's uv_fssh.json (none if it has not finished)."""
    f = run / 'results' / 'uv_fssh.json'
    if not f.exists():
        return []
    d = json.loads(f.read_text())
    lab = labels(run)
    out = []
    for wl, w in sorted(d.get('wavelengths', {}).items(), key=lambda kv: float(kv[0])):
        row = dict(lab, wavelength_nm=float(wl))
        for name, get in FIELDS:
            row[name] = get(w)
        out.append(row)
    return out


def by_k(rows: list[dict]) -> list[dict]:
    """Mean and spread (max - min) over seeds for each (state twist k, wavelength)."""
    groups: dict = {}
    for r in rows:
        groups.setdefault((str(r['state_twist_k']), r['wavelength_nm']), []).append(r)

    def order(key):
        k, wl = key
        return (0 if k == 'none' else 1, -float(k) if k != 'none' else 0.0, wl)

    out = []
    for (k, wl) in sorted(groups, key=order):
        g = groups[(k, wl)]
        row = {'state_twist_k': k, 'wavelength_nm': wl, 'n_seeds': len(g),
               'seeds': ' '.join(str(r['seed']) for r in sorted(g, key=lambda r: (r['seed'] is None, r['seed'])))}
        for name in MEAN_OVER_SEEDS:
            v = [r[name] for r in g if isinstance(r.get(name), (int, float))]
            row[name] = statistics.fmean(v) if v else None
            row[name + '_spread'] = (max(v) - min(v)) if len(v) > 1 else None
        out.append(row)
    return out


def _fmt(v, nd=0):
    if v is None:
        return '-'
    if isinstance(v, float):
        return f'{v:,.{nd}f}'
    return str(v)


def markdown(rows: list[dict], grouped: list[dict], experiment: dict | None) -> str:
    lines = ['# Collected runs', '', '## Mean over seeds', '',
             '| S1 twist k (eV/rad^2) | wavelength (nm) | seeds | TKER (cm-1) | spread | FWHM | fraction (ZPE-corr.) '
             '| beta central | H2CO rotation | bound at t_max (mean) |',
             '|---|---|---|---|---|---|---|---|---|---|']
    for g in grouped:
        lines.append(f"| {g['state_twist_k']} | {g['wavelength_nm']:.2f} | {g['seeds']} | {_fmt(g['tker_mean_cm'])} "
                     f"| {_fmt(g['tker_mean_cm_spread'])} | {_fmt(g['tker_fwhm_cm'])} "
                     f"| {_fmt(g['tker_fraction_zpe_corrected'], 2)} | {_fmt(g['beta_central'], 2)} "
                     f"| {_fmt(g['h2co_rot_cm'])} | {_fmt(g['bound_at_t_max'], 1)} |")
    if experiment:
        def pm(v):
            return f'{v[0]} +- {v[1]}' if isinstance(v, list) and len(v) == 2 else str(v)
        tk = experiment.get('tker_mean_cm')
        tk = ', '.join(f'{v:,.0f} at {w} nm' for w, v in tk.items()) if isinstance(tk, dict) else str(tk)
        lines += ['', f"Experiment ({experiment.get('source', 'Vansco et al. 2017')}): TKER mean {tk}; "
                      f"fraction {pm(experiment.get('tker_fraction'))}; beta {pm(experiment.get('beta'))}."]
    lines += ['', '## Every run', '',
              '| run | seed | S1 twist k | wavelength | n_traj | dissociated | TKER | FWHM | fraction | beta central |',
              '|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['run']} | {r['seed']} | {r['state_twist_k']} | {r['wavelength_nm']:.2f} | {r['n_traj']} "
                     f"| {r['dissociated']} | {_fmt(r['tker_mean_cm'])} | {_fmt(r['tker_fwhm_cm'])} "
                     f"| {_fmt(r['tker_fraction_zpe_corrected'], 2)} | {_fmt(r['beta_central'], 2)} |")
    return '\n'.join(lines) + '\n'


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def collect(runs: Path, pattern: str, out: Path) -> dict:
    """Copy and summarise every run matching pattern; return {'rows', 'grouped', 'missing', 'zip'}."""
    found = sorted(p for p in runs.glob(pattern) if p.is_dir() and p.resolve() != out.resolve())
    out.mkdir(parents=True, exist_ok=True)
    rows, missing, experiment = [], [], None
    for run in found:
        r = rows_for(run)
        if not r:
            missing.append(run.name)
            continue
        rows += r
        dest = out / run.name
        (dest / 'figures').mkdir(parents=True, exist_ok=True)
        for sub in ('results/uv_fssh.json', 'results/uv_spectrum.json', 'config.toml'):
            if (run / sub).exists():
                shutil.copy2(run / sub, dest / Path(sub).name)
        for fig in (run / 'figures').glob('UV*'):
            shutil.copy2(fig, dest / 'figures' / fig.name)
        if experiment is None:
            exp = json.loads((run / 'results' / 'uv_fssh.json').read_text()).get('experiment')
            experiment = exp if isinstance(exp, dict) else None
    grouped = by_k(rows)
    write_csv(out / 'summary.csv', rows)
    write_csv(out / 'summary_by_k.csv', grouped)
    (out / 'summary.md').write_text(markdown(rows, grouped, experiment))
    zpath = out / f'{out.name}.zip'
    with zipfile.ZipFile(zpath, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in sorted(out.rglob('*')):
            if f.is_file() and f != zpath:
                z.write(f, f.relative_to(out.parent))
    return {'rows': rows, 'grouped': grouped, 'missing': missing, 'zip': zpath}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', help='the runs folder')
    ap.add_argument('pattern', help='run folders to gather, a glob in quotes, e.g. "40_sttw_k*_s*"')
    ap.add_argument('--out', help='output folder (default <runs>/collected/<pattern without wildcards>)')
    a = ap.parse_args(argv)
    runs = Path(a.runs).expanduser().resolve()
    name = re.sub(r'[^A-Za-z0-9_.-]+', '_', a.pattern.replace('*', '')).strip('_') or 'runs'
    out = Path(a.out).expanduser().resolve() if a.out else runs / 'collected' / name
    res = collect(runs, a.pattern, out)
    if not res['rows']:
        sys.exit(f'no finished runs (results/uv_fssh.json) match {runs}/{a.pattern}')
    print((out / 'summary.md').read_text())
    if res['missing']:
        print('not finished (no results/uv_fssh.json): ' + ', '.join(res['missing']))
    print(f'wrote {out}/summary.csv, summary_by_k.csv, summary.md; send {res["zip"]}')


if __name__ == '__main__':
    main()
