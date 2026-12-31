"""Run steps 4-5 and step 6 of the UV plan side by side on one machine.

    python -m diabml.workflow.uv_parallel ENERGY_RUN AL_RUN [--cores 8] [--tdm-share 0.5] [--engine orca|pyscf]

ENERGY_RUN   an existing run folder with data/refs.npz and models/production.pt (the surface being tested)
AL_RUN       the folder for the UV active-learning round (made from the "uv_active" template if it has no
             config.toml yet; its refs.file points at ENERGY_RUN/data/refs.npz)

What happens
  0. uv_states ENERGY_RUN                  which model state is the bright B state at the Franck-Condon point
                                           (seconds). Its index sets the AL round's state weights (1.0 on it).
  then two lanes at the same time, each with its share of the cores:
  lane A (steps 4-5)  tdm ENERGY_RUN --jobs nA     SA-CASSCF transition dipoles at every reference point (PySCF)
                      uv_states ENERGY_RUN         again: the bright state from the moments near FC
                      tdm_fit ENERGY_RUN           the eigenvector test (diabatic TDM vs direct fit)
  lane B (step 6)     all AL_RUN                   refs, ladder, propose, compute, merge, train, figures, tables,
                                                   report: new points where the committee disagrees on the
                                                   excited states over the Franck-Condon zone

Each lane writes its own console log (ENERGY_RUN/logs/uv_lane_A.out, AL_RUN/logs/uv_lane_B.out) next to the usual
per-stage logs, and the launcher prints one line whenever a stage starts or ends. Both lanes are resumable: stop
with Ctrl-C and start the same command again; tdm continues from data/tdm_checkpoint.npz and the AL round's
compute stage from data/new_checkpoint.npz.

Core split. PySCF runs one thread per process in lane A (nA = cores x tdm-share processes); lane B gets the rest as
PySCF/ORCA threads and parallel jobs ([run] threads and [compute] jobs of AL_RUN/config.toml). On a laptop, start it
under `caffeinate -i` (macOS) so the machine does not sleep. --dry-run prints the commands only.

After both lanes finish: `python -m diabml.workflow.ch2oo production AL_RUN` makes the refined surface. Then run
lane A on AL_RUN (`--skip B`): its tdm checkpoint is tied to the point list, so it recomputes the moments of all
points, base and new.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

CH2OO = [sys.executable, '-m', 'diabml.workflow.ch2oo']


def _say(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def _run(cmd, log_path, env, dry):
    """Run one command, appending stdout and stderr to log_path. Returns the exit code."""
    _say(f'start: {" ".join(map(str, cmd))}')
    if dry:
        return 0
    t0 = time.time()
    with open(log_path, 'a') as fh:
        fh.write(f'\n==== {time.strftime("%Y-%m-%d %H:%M:%S")}  {" ".join(map(str, cmd))}\n')
        fh.flush()
        rc = subprocess.call([str(c) for c in cmd], stdout=fh, stderr=subprocess.STDOUT, env=env)
    _say(f'{"done" if rc == 0 else f"FAILED (exit {rc})"}: {cmd[3]} {cmd[4]} in {(time.time() - t0) / 60:.1f} min'
         + ('' if rc == 0 else f'; see {log_path}'))
    return rc


def _lane(cmds, log_path, env, dry, results, key):
    for c in cmds:
        rc = _run(c, log_path, env, dry)
        if rc != 0:
            results[key] = rc
            return
    results[key] = 0


def _env(threads):
    env = dict(os.environ)
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        env[k] = str(threads)
    return env


def prepare_al_run(energy_run: Path, al_run: Path, bright: int, threads: int, jobs: int, engine: str, n_states=4):
    """Make AL_RUN/config.toml from the uv_active template (if missing) and set its state weights, threads, jobs
    and compute engine. Returns the config path."""
    from . import config as C
    cfg = al_run / 'config.toml'
    al_run.mkdir(parents=True, exist_ok=True)
    if not cfg.exists():
        refs = os.path.relpath(energy_run / 'data' / 'refs.npz', al_run)
        text = re.sub(r'^file = ".*?"', f'file = "{refs}"', C.TEMPLATES['uv_active'], count=1, flags=re.M)
        cfg.write_text(text)
        _say(f'wrote {cfg} (template uv_active, refs.file = "{refs}")')
    text = cfg.read_text()
    w = [0.5] * n_states
    w[0] = 0.25
    w[bright] = 1.0
    text = re.sub(r'^state_weights = \[.*?\]', f'state_weights = {w}', text, count=1, flags=re.M)
    text = re.sub(r'^threads = \d+', f'threads = {threads}', text, count=1, flags=re.M)
    text = re.sub(r'^(jobs = )\d+', rf'\g<1>{jobs}', text, count=1, flags=re.M)
    text = re.sub(r'^engine = "\w+"', f'engine = "{engine}"', text, count=1, flags=re.M)
    cfg.write_text(text)
    _say(f'{cfg.name}: state_weights {w} (bright S{bright}), threads {threads}, compute jobs {jobs}, engine {engine}')
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m diabml.workflow.uv_parallel', description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('energy_run', help='run folder with data/refs.npz and models/production.pt')
    ap.add_argument('al_run', help='folder for the UV active-learning round (created if needed)')
    ap.add_argument('--cores', type=int, default=os.cpu_count() or 4, help='cores to use in total')
    ap.add_argument('--tdm-share', type=float, default=0.5, help='fraction of the cores for lane A (tdm)')
    ap.add_argument('--engine', choices=['orca', 'pyscf'], default='orca',
                    help='lane B compute engine (orca: ORCA from ORCA_PATH, as the template; pyscf: no ORCA needed, '
                         'only for CASSCF or SC-NEVPT2 base data)')
    ap.add_argument('--skip', choices=['A', 'B'], help='run only the other lane')
    ap.add_argument('--dry-run', action='store_true', help='print the commands, run nothing (uv_states included)')
    a = ap.parse_args(argv)
    er, al = Path(a.energy_run).expanduser().resolve(), Path(a.al_run).expanduser().resolve()
    if not (er / 'data' / 'refs.npz').exists():
        sys.exit(f'{er}/data/refs.npz not found')
    nA = max(1, int(round(a.cores * a.tdm_share))) if a.skip != 'A' else 0
    nB = max(1, a.cores - nA) if a.skip != 'B' else 0
    (er / 'logs').mkdir(exist_ok=True)
    _say(f'{a.cores} cores: lane A (tdm, tdm_fit) {nA}, lane B (UV active learning) {nB}')

    # step 2 first: the bright state sets lane B's weights
    rc = _run(CH2OO + ['uv_states', er], er / 'logs' / 'uv_lane_A.out', _env(max(nA, 1)), a.dry_run)
    if rc != 0:
        sys.exit('uv_states failed: fix that first (is models/production.pt there?)')
    bright = 1
    if not a.dry_run:
        import json
        bright = int(json.loads((er / 'results' / 'uv_states.json').read_text())['bright_state'])
    if a.skip != 'B':
        if a.dry_run:
            _say(f'would prepare {al}/config.toml (uv_active; state weights from the bright state; threads and jobs '
                 f'{nB}; engine {a.engine})')
        else:
            prepare_al_run(er, al, bright, nB, nB, a.engine)
            (al / 'logs').mkdir(parents=True, exist_ok=True)

    lanes, results = [], {}
    if a.skip != 'A':
        cmds = [CH2OO + ['tdm', er, '--jobs', nA], CH2OO + ['uv_states', er], CH2OO + ['tdm_fit', er]]
        lanes.append(threading.Thread(target=_lane, args=(cmds, er / 'logs' / 'uv_lane_A.out', _env(nA),
                                                          a.dry_run, results, 'A')))
    if a.skip != 'B':
        cmds = [CH2OO + ['all', al]]
        lanes.append(threading.Thread(target=_lane, args=(cmds, al / 'logs' / 'uv_lane_B.out', _env(nB),
                                                          a.dry_run, results, 'B')))
    for t in lanes:
        t.start()
    try:
        for t in lanes:
            t.join()
    except KeyboardInterrupt:
        _say('interrupted: the running stages stop with this terminal; rerun the same command to resume')
        raise
    for k in sorted(results):
        _say(f'lane {k}: {"finished" if results[k] == 0 else f"stopped with exit {results[k]}"}')
    if results.get('A') == 0 and not a.dry_run:
        _say(f'eigenvector test: {er}/results/tdm_fit.json, figures UV2-UV4; bright state: results/uv_states.json')
    if results.get('B') == 0 and not a.dry_run:
        _say(f'next: python -m diabml.workflow.ch2oo production {al}   (the refined surface), then rerun this on it')
    sys.exit(max(results.values()) if results else 0)


if __name__ == '__main__':
    main()
