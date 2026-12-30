#!/usr/bin/env bash
# CH2OO UV close-out, packages 1-3: the runs in the order of docs/uv_closeout.md.
#
#   cd ~/Documents/Research/MD_MLPES/diabml
#   bash examples/closeout/run_closeout.sh today       # ~1.5 h: exit grid + retrain + checks, wavepacket smoke test
#   bash examples/closeout/run_closeout.sh overnight   # 8+ h: QZ band points, full wavepacket, 3-atom FSSH,
#                                                      #       UV runs of the retrained models, CH2/C-O force rerun
#   bash examples/closeout/run_closeout.sh exit2uv     # ~1.5 h: package 2 UV runs + force rerun only (lane C)
#   bash examples/closeout/run_closeout.sh p4build     # ~1.5 h: package 4, 5-D data (ORCA) + 5-D models (free CH2)
#   bash examples/closeout/run_closeout.sh p4uv        # ~2-3 h: package 4 UV runs of the three 5-D models + force test
#   bash examples/closeout/run_closeout.sh p4          # p4build then p4uv (~4 h)
#   bash examples/closeout/run_closeout.sh p4redo      # ~1 h: rerun spectrum + surface hopping of the 37 runs after the dipole fix
#   bash examples/closeout/run_closeout.sh twist       # ~1 h: ab initio CH2 twist/wag curvature per state (ORCA)
#   bash examples/closeout/run_closeout.sh twistsweep  # ~1 h: dynamics with twist zero-point motion, twist_k 2/1/0.5/0
#   bash examples/closeout/run_closeout.sh twistall    # both at once (ORCA 12 jobs + 12 FSSH processes)
#   bash examples/closeout/run_closeout.sh eavl        # ~40 min: 37 runs' surface hopping with the experiment's E_avl
#   bash examples/closeout/run_closeout.sh eavltwist   # twist (ORCA) and eavl at once
#   bash examples/closeout/run_closeout.sh sttwist     # ~1.5 h: bright-state twist test, E_avl fixed (12 runs)
#   bash examples/closeout/run_closeout.sh collect "40_sttw_k*_s*"   # one folder, labelled summary + zip to send
#   bash examples/closeout/run_closeout.sh status      # what has finished (results files and last log lines)
#
# Settings (environment variables): RUNS (runs folder), ORCA (ORCA folder), PY (python), JOBS_ORCA, JOBS_FSSH.
# Every stage is resumable: rerunning a phase skips finished ORCA outputs and trajectories. Logs: closeout_logs/.
set -u
RUNS=${RUNS:-runs}
ORCA=${ORCA:-/Users/jonathansmith/Documents/Research/orca_6_1_1_macosx_arm64_openmpi411}
PY=${PY:-python3}
JOBS_ORCA=${JOBS_ORCA:-6}
JOBS_FSSH=${JOBS_FSSH:-4}
LOG=closeout_logs
mkdir -p "$LOG"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

stage() {   # stage NAME RUN [extra args...]: run one stage, log to closeout_logs/<run>_<stage>.log, report
  local st=$1 run=$2; shift 2
  local f="$LOG/$(basename "$run")_${st}.log"
  echo "[$(date +%H:%M)] start $st $run $*"
  if $PY -m diabml.workflow.ch2oo "$st" "$RUNS/$run" "$@" >>"$f" 2>&1; then
    echo "[$(date +%H:%M)] done  $st $run"
  else
    echo "[$(date +%H:%M)] FAILED $st $run (see $f)"; return 1
  fi
}

best_seed() {   # the seed of 33_exit2's best model by the exit-channel C-O force (uv_exit_check), default 1
  $PY - "$RUNS/33_exit2/results/uv_exit_check.json" <<'EOF'
import json, re, sys
try:
    b = json.load(open(sys.argv[1]))['ranking']
    s = [re.search(r'33_exit2/models/coupfit_w[\d.]+_seed(\d)', k) for k in b]
    print(next(m.group(1) for m in s if m))
except Exception:
    print(1)
EOF
}

p4build_fn() {   # package 4: free the symmetric CH2 (docs/uv_closeout.md, "Package 4")
  [ -f "$RUNS/36_ch2free/config.toml" ] || $PY examples/closeout/setup_package4.py "$RUNS" --orca "$ORCA" ||
    return 1
  stage ch2_lift   36_ch2free &&
  stage refs       36_ch2free &&
  stage ladder     36_ch2free &&
  stage ch2_sample 36_ch2free &&
  stage compute    36_ch2free &&
  stage merge      36_ch2free &&
  stage train      36_ch2free || return 1
  echo "p4build done: $RUNS/36_ch2free/logs/train.log, results/ch2_sample.json, figures/CH2S1_sample.png"
}

p4uv_fn() {
  for s in 0 1 2; do
    d="$RUNS/37_uv_ch2free_s$s"
    mkdir -p "$d/data" "$d/results"
    for f in refs.npz tdm.npz nacs.npz; do cp -n "$RUNS/36_ch2free/data/lifted/uv/$f" "$d/data/" 2>/dev/null; done
  done
  # three seeds in parallel (FSSH 4 processes each), then the CH2 / C-O force test on each (ORCA, 12 jobs)
  for s in 0 1 2; do
    ( export OMP_NUM_THREADS=2
      stage uv_states   37_uv_ch2free_s$s &&
      stage tdm_fit     37_uv_ch2free_s$s &&
      stage uv_spectrum 37_uv_ch2free_s$s &&
      stage uv_fssh     37_uv_ch2free_s$s --jobs "${JOBS_FSSH_P4:-4}"
    ) > "$LOG/p4uv_s$s.txt" 2>&1 &
  done
  wait
  for s in 0 1 2; do stage uv_ch2_force 37_uv_ch2free_s$s --jobs 12 --orca "$ORCA"; done
  echo "p4uv done: $RUNS/37_uv_ch2free_s*/results/uv_fssh.json, uv_spectrum.json, uv_ch2_force.json"
}

p4redo_fn() {
  # after the transition-dipole fix (2026-12-29): the old trajectories started from a broken dipole weighting.
  # Moves data/fssh.jsonl aside (rm is not needed) and reruns the spectrum and the surface hopping only;
  # tdm_diabatic.pt and the force test stay valid.
  for s in 0 1 2; do
    d="$RUNS/37_uv_ch2free_s$s"
    [ -f "$d/data/fssh.jsonl" ] && mv "$d/data/fssh.jsonl" "$d/data/fssh_tdmbug_$(date +%s).jsonl"
    ( export OMP_NUM_THREADS=2
      stage uv_spectrum 37_uv_ch2free_s$s &&
      stage uv_fssh     37_uv_ch2free_s$s --jobs "${JOBS_FSSH_P4:-4}"
    ) > "$LOG/p4redo_s$s.txt" 2>&1 &
  done
  wait
  echo "p4redo done: $RUNS/37_uv_ch2free_s*/results/uv_fssh.json, uv_spectrum.json"
}

twist_fn() {
  # ab initio CH2 twist / wag curvature per state: grid over the skeleton + frames along 6 trajectories of the
  # best 5-D seed (~900 ORCA runs without symmetry, ~30-60 min at 12 jobs)
  stage uv_twist "37_uv_ch2free_s${TWIST_SEED:-1}" --jobs 12 --orca "$ORCA"
  echo "twist done: $RUNS/37_uv_ch2free_s${TWIST_SEED:-1}/results/uv_twist.json, figures/UVTW_twist.png"
}

twistsweep_fn() {
  # dynamics with twist zero-point motion and the twist curvature 2.0 / 1.0 / 0.5 / 0.0 eV/rad^2 (3 seeds x 4,
  # 300 trajectories at 389 and 417 nm each); three lanes of 4 processes
  $PY examples/closeout/setup_twist.py "$RUNS" || return 1
  for s in 0 1 2; do
    ( export OMP_NUM_THREADS=1
      for k in 2 1 0p5 0; do
        stage uv_spectrum 38_twist_k${k}_s$s &&
        stage uv_fssh     38_twist_k${k}_s$s --jobs "${JOBS_FSSH_P4:-4}"
      done
    ) > "$LOG/twistsweep_s$s.txt" 2>&1 &
  done
  wait
  echo "twistsweep done: $RUNS/38_twist_k*_s*/results/uv_fssh.json"
}

eavl_fn() {
  # surface hopping with the experiment's available energy (align = "eavl": E_avl = h nu - D0) instead of the band
  # peak alignment, in copies 39_eavl_s0-2 of the 37 runs (the 37 results stay as they are); 700 trajectories at
  # 355 / 389 / 417 nm, three lanes of 4 processes (~30-40 min)
  for s in 0 1 2; do
    src="$RUNS/37_uv_ch2free_s$s"; d="$RUNS/39_eavl_s$s"
    if [ ! -f "$d/config.toml" ]; then
      mkdir -p "$d/data" "$d/results" "$d/models"
      cp "$src"/data/{refs,tdm,nacs,uv_ensemble}.npz "$d/data/" 2>/dev/null
      cp "$src"/results/uv_states.json "$src"/results/uv_spectrum.json "$d/results/"
      cp "$src"/models/tdm_* "$d/models/"
      $PY -c 'import sys; t = open(sys.argv[1]).read(); open(sys.argv[2], "w").write(t.replace("\n[uv_dyn]\n", "\n[uv_dyn]\nalign = \"eavl\"     # E_avl = h nu - D0 (experiment), not the band peak\n", 1))' \
          "$src/config.toml" "$d/config.toml"
    fi
    ( export OMP_NUM_THREADS=1; stage uv_fssh 39_eavl_s$s --jobs "${JOBS_FSSH_P4:-4}" ) > "$LOG/eavl_s$s.txt" 2>&1 &
  done
  wait
  echo "eavl done: $RUNS/39_eavl_s*/results/uv_fssh.json"
}

sttwist_fn() {
  # bright-state twist test (setup_sttwist.py): 40_sttw_k{none,-0.5,-1.5,-2.5}_s{0,1,2}, E_avl fixed to the
  # experiment's, 300 trajectories at 389 and 417 nm; three lanes (one per seed) of 4 processes (~1.5 h)
  $PY examples/closeout/setup_sttwist.py "$RUNS" || return 1
  for s in 0 1 2; do
    ( export OMP_NUM_THREADS=1
      for k in none -0.5 -1.5 -2.5; do
        stage uv_spectrum 40_sttw_k${k}_s$s && stage uv_fssh 40_sttw_k${k}_s$s --jobs "${JOBS_FSSH_P4:-4}"
      done
    ) > "$LOG/sttwist_s$s.txt" 2>&1 &
  done
  wait
  $PY examples/closeout/collect_runs.py "$RUNS" "40_sttw_k*_s*"
}

case "${1:-}" in
setup)
  $PY examples/closeout/setup_closeout.py "$RUNS" --orca "$ORCA"
  ;;

today)
  [ -f "$RUNS/33_exit2/config.toml" ] || $PY examples/closeout/setup_closeout.py "$RUNS" --orca "$ORCA"
  # package 3 smoke test in the background (2 processes x 2 threads, ~10-15 min)
  ( export OMP_NUM_THREADS=2; stage uv_wavepacket 35_wp_smoke --jobs 2 ) &
  smoke=$!
  # package 2: exit-channel grid -> ORCA -> merge -> retrain (3 seeds) -> force check
  stage refs    33_exit2 &&
  stage ladder  33_exit2 &&
  stage fill    33_exit2 &&
  stage compute 33_exit2 &&
  stage merge   33_exit2 &&
  stage train   33_exit2 &&
  stage uv_exit_check 33_exit2
  wait $smoke
  echo "today done: look at $RUNS/33_exit2/logs/uv_exit_check.log and $RUNS/35_wp_smoke/logs/uv_wavepacket.log"
  ;;

overnight)
  # three lanes in parallel; ~18 cores: ORCA 6 jobs + wavepacket 2 x 3 threads + FSSH 4 processes
  (   # lane A (package 1): cc-pVQZ QD-NEVPT2 + MRCI+Q at 5 Franck-Condon points, then the band budget
    stage uv_band_close 28_uv_fcw --jobs "$JOBS_ORCA" --orca "$ORCA"
  ) > "$LOG/laneA.txt" 2>&1 &
  a=$!
  (   # lane B (package 3): full wavepacket (two polarizations), then classical FSSH on the same 3-atom Hamiltonian
    stage uv_wavepacket 28_uv_fcw --jobs 2 &&
    stage uv_fssh3      28_uv_fcw --jobs 4
  ) > "$LOG/laneB.txt" 2>&1 &
  b=$!
  (   # lane C (package 2): UV runs of the three retrained models, best seed first; then its CH2/C-O force rerun
    bs=$(best_seed)
    for s in $bs 0 1 2; do
      [ -n "${done_s:-}" ] && [[ " $done_s " == *" $s "* ]] && continue
      done_s="${done_s:-} $s"
      stage tdm_fit     34_uv_exit2_s$s &&
      stage uv_spectrum 34_uv_exit2_s$s &&
      stage uv_fssh     34_uv_exit2_s$s --jobs "$JOBS_FSSH"
    done
    while kill -0 "$a" 2>/dev/null; do sleep 120; done   # let the ORCA lane finish first, so the rerun gets the cores
    stage uv_ch2_force 34_uv_exit2_s$bs --jobs 12 --orca "$ORCA"
  ) > "$LOG/laneC.txt" 2>&1 &
  c=$!
  echo "overnight lanes started: A (band, pid $a), B (wavepacket, pid $b), C (exit-grid UV, pid $c)"
  echo "progress: tail -f $LOG/lane*.txt   and   bash examples/closeout/run_closeout.sh status"
  wait
  echo "[$(date +%H:%M)] overnight done"
  ;;

exit2uv)   # lane C alone (package 2 UV runs of the retrained models + CH2/C-O force rerun on the best seed)
  bs=$(best_seed)
  for s in $bs $(echo 0 1 2 | tr ' ' '\n' | grep -v "^$bs$"); do
    [ -f "$RUNS/34_uv_exit2_s$s/results/uv_states.json" ] || cp "$RUNS/28_uv_fcw/results/uv_states.json" "$RUNS/34_uv_exit2_s$s/results/"
    [ -f "$RUNS/34_uv_exit2_s$s/models/tdm_diabatic.pt" ] || stage tdm_fit 34_uv_exit2_s$s
    stage uv_spectrum 34_uv_exit2_s$s &&
    stage uv_fssh     34_uv_exit2_s$s --jobs "${JOBS_FSSH_C:-12}"
  done
  stage uv_ch2_force 34_uv_exit2_s$bs --jobs 12 --orca "$ORCA"
  ;;

p4build) p4build_fn ;;
p4uv)    p4uv_fn ;;
p4)      p4build_fn && p4uv_fn ;;
p4redo)  p4redo_fn ;;
twist)   twist_fn ;;
twistsweep) twistsweep_fn ;;
twistall) twist_fn & twistsweep_fn; wait ;;
eavl)    eavl_fn ;;
sttwist) sttwist_fn ;;
eavltwist) twist_fn & eavl_fn; wait ;;

collect)
  # gather a sweep into one folder + labelled summary + zip: run_closeout.sh collect "40_sttw_k*_s*"
  $PY examples/closeout/collect_runs.py "$RUNS" "${2:-40_sttw_k*_s*}"
  ;;

status)
  for f in 28_uv_fcw/results/uv_band_close.json 28_uv_fcw/results/uv_wavepacket.json 28_uv_fcw/results/uv_fssh3.json \
           33_exit2/results/uv_exit_check.json 34_uv_exit2_s0/results/uv_fssh.json 34_uv_exit2_s1/results/uv_fssh.json \
           34_uv_exit2_s2/results/uv_fssh.json 36_ch2free/results/ch2_sample.json 36_ch2free/results/metrics.json \
           37_uv_ch2free_s0/results/uv_fssh.json 37_uv_ch2free_s1/results/uv_fssh.json 37_uv_ch2free_s2/results/uv_fssh.json; do
    if [ -f "$RUNS/$f" ]; then echo "done     $f ($(date -r "$RUNS/$f" +%H:%M))"; else echo "pending  $f"; fi
  done
  for f in "$LOG"/lane*.txt "$RUNS"/28_uv_fcw/logs/uv_wavepacket_?.log; do
    [ -f "$f" ] && { echo "--- $f"; tail -2 "$f"; }
  done
  ;;

*)
  sed -n '2,12p' "$0"; exit 1 ;;
esac
