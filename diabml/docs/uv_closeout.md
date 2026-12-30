# CH2OO UV close-out: run manual for work packages 1-4

This manual covers the code that implements the first three work packages of the UV wrap-up plan
(the plan document "CH2OO UV: wrap-up plan", December 2026). Each package answers one question:

| Package | Question | Stage(s) | Run folder | ORCA? | Time on the M5 Pro |
|---|---|---|---|---|---|
| 1. Close the band | Is anything left of the 0.2 eV blue shift once like is compared with like and the reference method is converged? | `uv_band_close` | `28_uv_fcw` | yes (5 cc-pVQZ points) | seconds without QZ; 1-3 h with QZ |
| 2. Exit channel | Does adding reference points at r_OO 1.9-3.0 Å fix the C-O force (3-4x too weak) and bring the TKER down? | `fill`, `compute`, `merge`, `train`, `uv_exit_check`, then `tdm_fit`, `uv_spectrum`, `uv_fssh` | `33_exit2`, `34_uv_exit2_s0/1/2` | yes (~180 points) | ~1.5 h, then ~20 min per seed |
| 3. Quantum vs classical | Is the TKER excess a classical-nuclei artefact? What does an exact quantum treatment give for the band and the products on the same surface? | `uv_wavepacket`, `uv_fssh3` | `28_uv_fcw` (smoke test `35_wp_smoke`) | no | 2-4 h (wavepacket), ~20 min (FSSH) |

All commands are run from the `diabml` folder of the repository on the Mac:

```bash
cd ~/Documents/Research/MD_MLPES/diabml
git pull                      # branch claude/project-thread-sf96a3
```

## 0. Set-up (once, ~1 minute)

```bash
python3 examples/closeout/setup_closeout.py runs \
    --orca /Users/jonathansmith/Documents/Research/orca_6_1_1_macosx_arm64_openmpi411
```

This creates `runs/33_exit2`, `runs/34_uv_exit2_s0`, `_s1`, `_s2` and `runs/35_wp_smoke`, and appends
`[uv_band_close]` and `[uv_wp]` sections to `runs/28_uv_fcw/config.toml` (a copy of the old file is kept as
`config.toml.before_closeout`). It never overwrites an existing file, so it is safe to run again.
`--dry-run` shows what it would do.

## 1. Today (about 1.5 hours)

One command runs everything for today:

```bash
bash examples/closeout/run_closeout.sh today
```

It runs, with logs in `closeout_logs/` (one file per stage) and in each run's `logs/` folder:

1. **Package 3 smoke test** (in the background, 10-15 min): `uv_wavepacket` in `35_wp_smoke` on a coarse grid
   for 30 fs. It checks that the grid, ground state, transition dipoles and propagation work on the Mac.
   Look at `runs/35_wp_smoke/logs/uv_wavepacket.log`. Expected: ground state E0 about -2.02 eV, about 1,650 cm-1
   above the grid minimum; initial packet |mu|^2 about 1.2 a.u. (|mu| about 2.8 D, the ensemble's S1-S3 total);
   a few seconds per fs step. Its spectrum and TKER numbers are **not** results (30 fs is too short).
2. **Package 2, exit-channel grid** in `33_exit2` (the rest of the hour):
   - `refs` copies the 1,501-point data of `26_exit_grid` (with its orbital library),
   - `ladder`,
   - `fill` writes `data/proposed.npz`: the grid r_OO 1.9-3.0 Å (9 values) x a_COO 65-110° (4) x r_CO
     1.15-1.45 Å (5), minus points within 0.4 grid steps of existing data. It first trains a 5-member committee
     and logs its error at the new points (how wrong the surface was there before training on them),
   - `compute` runs ORCA (SA4-CASSCF(8,6)/cc-pVDZ + SC-NEVPT2, the data's level; scratch + 2 neighbour orbital
     starts, lowest kept; 8 parallel),
   - `merge`, `train` (run-27 settings: region weight near Franck-Condon, coupling fit, seeds 0-2: writes
     `models/coupfit_w0.1_seed{0,1,2}.pt`),
   - `uv_exit_check` compares every new model and the run-28 model with the ab initio C-O force along the
     run-28 trajectories (no ORCA).

Do not run `propose` or `all` in `33_exit2`: they would replace the grid.

**What to look at before starting the overnight run** (5 minutes):

- `runs/33_exit2/logs/compute.log`: how many of the new points are usable (expect most; points where the attempts
  disagree are kept at the lowest solution).
- `runs/33_exit2/logs/uv_exit_check.log`, for example:

  ```
  27_fc_weighted/models/coupfit_w0.1_seed1.pt: exit-channel (r_OO >= 1.8) active-state dE/dr_CO RMSE 3.43 eV/A ...
      r_OO 1.8-2.2 A (15 frames): ab +2.81, model +0.68 eV/A (slope 0.39) ...
  33_exit2/models/coupfit_w0.1_seed0.pt: ...
  best (exit-channel C-O force): ...
  ```

  The run-28 model gives slope 0.39 and 0.65 in the two exit-channel bins (model/ab initio). A retrained model
  that brings the slopes towards 1 without raising the gap RMSE is the fix. `figures/UVX1_exit_check.png` shows
  the forces along r_OO.

If the slopes do not move, the new points did not reach the trajectories' region: send the log; the overnight
UV runs of package 2 are then not worth the time (run lanes A and B only, see below).

## 2. Overnight (8+ hours)

```bash
bash examples/closeout/run_closeout.sh overnight
```

Three lanes run in parallel (about 18 cores in all) and the command returns when all are done. Progress:
`tail -f closeout_logs/lane*.txt` or `bash examples/closeout/run_closeout.sh status`.

**Lane A, package 1 (`28_uv_fcw`, 1-3 h):** `uv_band_close`. ORCA QD-NEVPT2 and MRCI+Q with the data's (8,6)
active space in cc-pVQZ at the first 5 `uv_fc_check` points (10 runs, 6 parallel, MaxCore 4000 MB; QD ~15 min,
MRCI+Q ~1-2 h each). Then the band budget (section 4).

**Lane B, package 3 (`28_uv_fcw`, 2-4 h):** `uv_wavepacket` (x and y polarizations in two processes, 300 fs,
grid R 1.0-9.0 Å step 0.025 x 32 r points x 72 angles x 5 states, ~1 GB memory per process), then `uv_fssh3`
(500 trajectories per wavelength at 308, 355, 388.86, 417.29 nm on the same 3-atom Hamiltonian).
Progress: `runs/28_uv_fcw/logs/uv_wavepacket_x.log` (one line per 15 fs).

**Lane C, package 2 (`34_uv_exit2_s*`, ~20 min per seed + 30-40 min):** for the best seed of `uv_exit_check`
first, then the other two: `tdm_fit` (refits the diabatic transition dipoles through the new model's
eigenvectors, ~6 min), `uv_spectrum` (0 and 295 K), `uv_fssh` (700 trajectories each at 355, 388.86 and 417.29
nm). When lane A has finished, `uv_ch2_force` on the best seed's trajectories (12 trajectories, ORCA, ~35 min):
the same CH2 / C-O force test as on run 28.

If the machine has to be used for something else, the lanes can be run one at a time; every stage resumes where it
stopped (ORCA outputs and finished trajectories are reused):

```bash
python3 -m diabml.workflow.ch2oo uv_band_close runs/28_uv_fcw --jobs 6 --orca $ORCA
python3 -m diabml.workflow.ch2oo uv_wavepacket runs/28_uv_fcw --jobs 2
python3 -m diabml.workflow.ch2oo uv_fssh3      runs/28_uv_fcw --jobs 4
python3 -m diabml.workflow.ch2oo tdm_fit       runs/34_uv_exit2_s1
python3 -m diabml.workflow.ch2oo uv_spectrum   runs/34_uv_exit2_s1
python3 -m diabml.workflow.ch2oo uv_fssh       runs/34_uv_exit2_s1 --jobs 4
python3 -m diabml.workflow.ch2oo uv_ch2_force  runs/34_uv_exit2_s1 --jobs 12 --orca $ORCA
```

## 3. In the morning: what to send back

```bash
bash examples/closeout/run_closeout.sh status
```

Upload (or leave in place; the folders are readable from the project):

- `28_uv_fcw/results/uv_band_close.json`, `figures/UVBC1_band_close.png`
- `28_uv_fcw/results/uv_wavepacket.json`, `uv_fssh3.json`, `tables/uv_wp_spectrum.csv`, `uv_wp_tker.csv`,
  `figures/UVW1_wp_spectrum.png`, `UVW3_quantum_vs_classical.png`
- `33_exit2/results/uv_exit_check.json`, `figures/UVX1_exit_check.png`
- `34_uv_exit2_s*/results/uv_spectrum.json`, `uv_fssh.json`, and the best seed's `uv_ch2_force.json`

## 4. What each stage computes and how to read it

### `uv_band_close` (package 1)

1. **Window-matched moments.** Ting et al. (2014, room temperature) cover 279-484 nm; the model band is cut to the
   same window. First moment, sigma/E-weighted moment, sd, peak and peak-minus-mean for Ting and the model at
   0 and 295 K. Peak positions mix position and shape; the first moment does not.
2. **Non-Condon shift** (diagnostic): f-weighted minus unweighted mean bright gap.
3. **Oscillator-strength reweighting:** the MRCI+Q / QD-NEVPT2 f ratio (same basis) at the `uv_fc_check` points,
   fitted linearly in the coordinates and applied to every ensemble sample; the shift of the band's first moment.
4. **Basis-set limit:** QD-NEVPT2 and MRCI+Q in cc-pVQZ at 5 points, X^-3 extrapolation with cc-pVTZ.
5. **Budget:** predicted moment = model (295 K) + gap correction + f correction, against Ting; the decision rule of
   the plan: if the remaining miss is below 0.05 eV (`stop_eV`), the band is closed.

Already computed from the existing run-28 results (cc-pVTZ only, before the QZ points):

| | first moment (eV) |
|---|---|
| Ting 2014, 295 K | 3.677 |
| model, 295 K | 3.903 |
| gap correction, MRCI+Q/cc-pVTZ minus model (20 points) | -0.153 |
| f reweighting (MRCI+Q f 1.35x QD) | -0.027 |
| predicted | 3.723 |
| remaining miss | +0.046 |

The peak differs by more (+0.32 eV) because the model band is skewed the other way (peak above its mean by
+0.06 eV; Ting's peak is 0.03 eV below its mean): 0.09 eV of the peak difference is band shape, not position. The
MRCI+Q reweighting also raises the band's oscillator strength in the window from 0.098 to 0.127 (Ting 0.097): the
MRCI+Q f values are probably too large, so this correction should be quoted with that caveat.

### `uv_exit_check` (package 2)

Model dE/dr_CO of the active adiabat (automatic differentiation of the learned matrix) against the ab initio
central differences that `uv_ch2_force` computed on the run-28 trajectories, per r_OO bin: means, slope
(model vs ab initio), RMSE; gap RMSE on the same frames. Models are ranked by the exit-channel RMSE.

### `uv_wavepacket` (package 3)

The CH2 group is a pseudo-atom X (14.016 amu) at its centre of mass, 0.078 Å beyond C on the C-O axis, so the
learned matrix's three coordinates map exactly onto a triatomic X-O1-O2. Jacobi coordinates (R: O2 to the X-O1
centre of mass; r: X-O1; gamma), J = 0. Grid: FFT in R, sine DVR in r, Gauss-Legendre DVR in cos(gamma).
Potential: the 5x5 diabatic matrix at every grid point, eigenvalues capped at 6.5 eV. Ground state: Lanczos on the
full 5-state Hamiltonian in the well. Initial packets: diabatic transition-dipole matrix times the ground state,
projected onto the excited adiabats (x and y polarizations propagated separately). Chebyshev propagator, absorbing
mask beyond R_cap.

Outputs:

- **Spectrum** from the autocorrelation function, with 0.01 eV (vibronic structure) and 0.05 eV (as the
  ensemble) line widths, absolute cross section (same normalisation as `uv_spectrum`, checked in the tests).
  Compare with the 0 K ensemble band (`tables/uv_spectrum.csv`) and Ting: differences are what the classical
  reflection-principle treatment misses on the same surface.
- **Dissociation probability** P(E): flux through R_flux divided by the absorption (1 means all absorbed
  population leaves by t_max).
- **Products:** state-resolved flux onto the internal states of CH2O (C-O stretch x in-plane rotation) of each
  diabatic state at R_flux: P(TKER) at each wavelength (photon energies shifted by the wavepacket band's offset
  from 335 nm, as FSSH does), mean TKER, H2CO rotational and vibrational energy, TKER fraction of the quantum
  E_avl (no product zero-point energy problem by construction).

### `uv_fssh3` (package 3)

Fewest-switches surface hopping (the same `run_fssh` code as `uv_fssh`) on the 3-atom version of the same
Hamiltonian: Wigner sample of its three S0 vibrations, starts within 0.05 eV of each (shifted) photon energy
weighted by f. The figure `UVW3_quantum_vs_classical.png` puts mean TKER from the wavepacket, the 3-atom FSSH,
the 5-atom FSSH (run 28's `uv_fssh.json`) and experiment side by side.

The 3-atom model's CH2O has only two internal motions (C-O stretch and in-plane rotation), so its TKER fraction
is higher than the 5-atom model's whatever the dynamics: compare the wavepacket with `uv_fssh3`, not with
experiment directly. A coarse cloud check (R to 6.5 Å, 24 r points, 48 angles, 150 fs; not a result) gave
P_diss 0.94-0.99 and a quantum TKER fraction of 0.72-0.83 at 308-417 nm.

Reading: if quantum and classical TKER agree on the 3-atom Hamiltonian, the TKER excess is not a classical-nuclei
artefact and sits in the surface (package 2) or in the frozen CH2 (package 4). If quantum TKER is much lower and
near experiment, the dynamics method is the issue. The 3-atom vs 5-atom FSSH difference measures what the
restrained CH2 group does.

## 5. Settings

All settings have defaults in `diabml/workflow/config.py`; a run's `config.toml` overrides them.

`[uv_band_close]`: `window_nm` [279.22, 483.96]; `stop_eV` 0.05; `tz_level` "cas86_ccpvtz"; `qz` true;
`qz_mrci` true; `qz_basis` "cc-pVQZ"; `qz_points` 5; `ratio_fit` "linear" | "constant"; `broadening_eV` 0.05;
`jobs`, `maxcore` 4000, `timeout_s` 28800.

`[uv_exit_check]`: `source` (uv_ch2_force json, relative to the run); `models` (relative to the run's models/;
empty: every `coupfit_*_seed*.pt`); `baseline`; `bins` [1.2, 1.8, 2.2, 3.0].

`[uv_wp]`: grid `R` [1.0, 9.0, 0.025], `r` [1.06, 1.88, 32], `n_gamma` 72, `ch2_inertia` false (true locks a
rigid CH2 to the C-O axis like the 5-atom model, but then FSSH3 no longer solves the same Hamiltonian);
`e_cap` 6.5; `r_oo_min` 1.0, `d_co2_min` 1.15; `R_gs_max` 3.0; `tdm` "diabatic" | "condon"; `excited`
[1, 2, 3]; `t_max_fs` 300, `dt_fs` 1.0; `R_cap` 7.0, `cap_eV` 0.5; `R_flux` 6.5; `flux_window_eV` 0;
`broadening_eV` [0.01, 0.05]; `E_ph_min` 2.6, `E_ph_max` 5.4, `dE_ph` 0.005; `wavelengths_nm`;
`align` "peak" | "none"; `tker_width_cm` 150; `jobs` 2; FSSH3: `fssh_samples` 20000, `fssh_n_traj` 500,
`fssh_window_eV` 0.05, `fssh_dt_fs` 0.25, `fssh_t_max_fs` 300, `fssh_r_diss` 4.0, `fssh_jobs`.

## 6. Troubleshooting

- **A stage was interrupted:** run the same command again; ORCA outputs, trajectories (`data/fssh*.jsonl`) and
  finished polarizations (`data/wp_x.npz`, `wp_y.npz`) are reused. To redo a wavepacket from scratch, move
  `data/wp_setup.npz`, `wp_x.npz`, `wp_y.npz` aside (the set-up is rebuilt automatically when grid or model settings
  change).
- **MRCI+Q/cc-pVQZ too slow or out of memory:** set `qz_mrci = false` in `[uv_band_close]` and rerun; the budget then
  uses MRCI+Q/TZ + (QD-NEVPT2 CBS - TZ).
- **Wavepacket too slow:** `t_max_fs = 200`, or `n_gamma = 60`; check `logs/uv_wavepacket_x.log` for the time per
  15 fs. Norm left at the end (logged) should be small (< 0.05 of the start): otherwise raise `t_max_fs`.
- **`fill` proposes too few points:** lower `[fill] min_distance` (0.4 grid steps by default).
- **`compute` failures at long r_OO:** the log names the points; they are left out of the merge.

## 7. Tests

```bash
python3 -m pytest tests/test_closeout.py -v       # ~1 min: DVRs, Jacobi mapping, wavepacket normalisation and
                                                 # flux (P_diss = 1 on a toy model), 3-atom FSSH energy conservation,
                                                 # band moments, X^-3 extrapolation, exit-check slopes
```

## 8. Package 4: free the symmetric CH2 group (5-D surface)

**Why.** After packages 1-3 the recoil energy (TKER) is still about 1.5 times the measured one (5,880 against
3,800 cm-1 at 389 nm with the best exit-channel model). The quantum wavepacket gives the same excess as classical
trajectories, so it is in the surface. The CH2 force test (`uv_ch2_force`) on the package-2 trajectories puts the
missing energy sink in the CH2 group, and almost all of it in the **symmetric** motions: the mean C-H bond and the
mean H-C-O angle carry 0.04 eV of reorganization energy near Franck-Condon and about 0.14 eV beyond r_OO 2.2 A,
while the CH2 rock and antisymmetric stretch carry under 0.01 eV. Package 4 adds those two coordinates (`r_CH`,
`a_HCO`, both H atoms moved together, so the molecule stays planar and Cs). The restrained photodissociation
surface already frees exactly these motions when a model has them; only the bond and angle *differences* and the
out-of-plane dihedrals stay restrained.

**Not covered:** the out-of-plane CH2 twist. Its ab initio curvature is negative at 21 of 55 trajectory frames
(down to -5.6 eV/rad^2), but the mean is near zero and including it breaks the Cs symmetry (A' and A'' states mix,
more diabats). That is the non-planar "stage B" surface, not this package.

### Running it (Mac, about 4 hours, ORCA)

```bash
cd ~/Documents/Research/MD_MLPES/diabml
git pull origin claude/project-thread-sf96a3
bash examples/closeout/run_closeout.sh p4         # = p4build (~1.5 h) then p4uv (~2.5 h)
# or in two steps:
bash examples/closeout/run_closeout.sh p4build    # 36_ch2free: lift, sample, ORCA, merge, train (~1.5 h)
bash examples/closeout/run_closeout.sh p4uv       # 37_uv_ch2free_s0/1/2: spectrum, FSSH, CH2 force test
bash examples/closeout/run_closeout.sh status
```

`p4build` creates the run folders on first use (`examples/closeout/setup_package4.py runs --orca ORCA`), then runs
in `runs/36_ch2free`:

| stage | what it does | time |
|---|---|---|
| `ch2_lift` | writes `data/lifted/`: the 1,662 points of 33_exit2 with r_CH = 1.08 A and a_HCO = 120 deg as columns (every old point was computed there), and the same for its couplings and ORCA orbital library; run 28's UV data (refs + row-aligned transition dipoles) into `data/lifted/uv/` | seconds |
| `refs`, `ladder` | as in any active run (`[refs] file = "data/lifted/refs.npz"`) | seconds |
| `ch2_sample` | reruns 40 dissociating trajectories per wavelength of 34_uv_exit2_s2 with positions; at each frame (every 3 fs, r_OO <= 4 A) and at 400 Wigner geometries draws 3 CH2 geometries (Gaussian around a centre that moves from reactant CH2 to H2CO CH2 with r_OO, or uniform in r_CH 0.98-1.22 A x a_HCO 104-136 deg); farthest-point selection to 800 (100 of them from the well); plus 96 points at r_OO = 8 A (far r_CO values x 5 r_CH x 5 a_HCO) for the product asymptote | ~5 min |
| `compute` | ORCA on the ~900 new geometries, 12 jobs, scratch + 2 nearest-orbital starts each (~2,700 runs) | ~1 h |
| `merge`, `train` | 5-D framed model, 3 seeds, as 33_exit2 (coupling fit, region weight with r_CH/a_HCO widths 0.04 A / 5 deg) | ~25-30 min |

`p4uv` copies the lifted UV data into `37_uv_ch2free_s{0,1,2}/data/`, runs `uv_states`, `tdm_fit`,
`uv_spectrum` and `uv_fssh` (700 trajectories at 355, 388.86, 417.29 nm) for the three seeds in parallel, then
`uv_ch2_force` (12 trajectories, ORCA) on each.

### The product asymptote

The frame's learned parts die off with r_OO, so far out the energy is the asymptote table: until now a function of
r_CO only. With CH2 free that would leave a C-H bond with no restoring force once O has gone. `train` now builds
the table from the far points at the reference CH2 and fits a quadratic in (r_CH, a_HCO), with cross terms to r_CO,
to the 96 displaced far points (zero, with zero slope, at the reference CH2, so the 3-D limit is unchanged). The
train log says:

```
asymptote: CH2O fragment energy also depends on ['r_CH', 'a_HCO', 'r_CO'] (least squares, 120 far points; rms residual ... meV, smallest curvature ...)
```

The residuals should be a few meV and the smallest curvature positive. `fallback` or a `WARNING` means the far
points are missing (then the restraint force constants are used, which is the old behaviour).

### What to look at

- `36_ch2free/logs/compute.log`: how many of the new points converged (`kept`) and the spread of the attempts;
  `logs/train.log`: test RMSE per state (compare with `33_exit2/logs/train.log`) and the asymptote line above.
- `37_uv_ch2free_s*/results/uv_fssh.json`: TKER and its fraction at 389/417 nm against 5,880/5,460 cm-1 (package 2,
  seed 2) and 3,800/3,400 (experiment); `energy_partition` (more energy should now go to H2CO vibration); beta.
- `37_uv_ch2free_s*/logs/uv_spectrum.log`: the sampled modes now include the CH2 scissor (~1,500 cm-1) and the
  symmetric C-H stretch (~3,000 cm-1), so the sampled zero-point energy rises by ~0.2 eV. Classical trajectories
  can leak that into the recoil; if TKER rises instead of falling, rerun `uv_fssh` with `[uv_dyn] zpe_scale = 0.5`
  as the leakage test.
- `37_uv_ch2free_s*/results/uv_ch2_force.json`: the CH2 reorganization energy ab initio minus model should drop
  from ~0.14 eV to near zero for the symmetric coordinates; the C-O gradient error should stay ~1.4 eV/A or better.

**Stopping rule.** Report TKER, beta and the band whatever they are. If the TKER at 389 nm falls below ~4,500 cm-1,
the symmetric CH2 relaxation is the missing sink; if it barely moves, the remaining excess points to the
out-of-plane twist (stage B) or to the reference method in the exit channel.

### Rerun after the transition-dipole fix (2026-12-29)

The first 37 runs used transition dipoles whose input scaling divided the constant lifted CH2 columns by a
standard deviation of 1e-12, so any CH2 motion sent the dipoles to ~1e12 D (f ~1e22, beta of seed 1 below 0).
`diabml/tdm.py` now holds coordinates that are constant in the dipole data at their mean (Condon in those
coordinates); saved `tdm_diabatic.pt` files load unchanged. Rerun only the spectrum and surface hopping:

    git pull origin claude/project-thread-sf96a3
    bash examples/closeout/run_closeout.sh p4redo

New `[uv_dyn]` options: `max_sample_cm` (modes above it start at rest; 2000 leaves the 5-D model's C-H stretch out
of the zero-point sampling, as in the 3-D runs) and `hessian_delta` (finite-difference step of the Wigner Hessian).
`tker_fraction_zpe_corrected` is now a ratio of means (a mean of ratios blew up when E_avl minus the product ZPE
neared 0 for single trajectories).

### Tests

`python3 -m pytest tests/test_ch2free.py -q` (12 tests, ~5 s): lifting, the asymptote fit (exact on a known
quadratic, differentiable, saved and loaded), the fallback, CH2 draws, farthest-point selection, the asymptote
block, and a 5-D model on the restrained surface (only the CH2 differences restrained).
Also: the twist/wag restraint curvatures and the out-of-plane Wigner modes (section 9).

## 9. The CH2 twist (after package 4)

**Why.** With the symmetric CH2 free (package 4) the TKER at 389 nm fell from 6,420 to 5,121 cm-1 (3-seed means),
still ~1,300 above experiment (3,800). The dynamics still hold the CH2 out-of-plane motion with one restraint,
2 eV/rad^2 on the twist (both H atoms rotating about the C-O bond the same way) and on the wag (opposite ways), the
same on every state, and every trajectory starts exactly planar, so neither motion can take energy. The force test
found the bright state's ab initio twist curvature near zero (median -0.2 to +0.5 eV/rad^2) at all O-O distances.

**Two parts, run together** (`bash examples/closeout/run_closeout.sh twistall`, ~1 h):

| phase | what | output |
|---|---|---|
| `twist` | stage `uv_twist` in 37_uv_ch2free_s1: SA-CASSCF + QD-NEVPT2 twist and wag curvature of every A' state at 5 and 10 deg, without symmetry (A'' states seen too), on 108 grid points (r_OO 1.30-3.60 x a_COO 105/117.7/130 x r_CO 1.22/1.28/1.36, CH2 at reference) + ~45 frames along 6 trajectories; ~900 ORCA runs | results/uv_twist.json, tables/uv_twist.csv, figures/UVTW_twist.png |
| `twistsweep` | runs 38_twist_k{2,1,0p5,0}_s{0,1,2} (setup_twist.py): copies of the 37 runs with twist and wag zero-point motion (`sample_out_of_plane`) and twist curvature 2 / 1 / 0.5 / 0 eV/rad^2 on every state (`twist_k`; wag 2.0); 300 trajectories at 389 and 417 nm | results/uv_fssh.json per run |

`[uv_dyn]` options: `twist_k`, `wag_k` (eV/rad^2; negative = the old dihedral restraints), `sample_out_of_plane`.
The terms `a (1 - cos D1) + a (1 - cos D2) + b (1 - cos(D1 - D2))` (D1, D2 the H-C-O-O dihedral displacements,
a = twist_k / 2, b = (wag_k - twist_k) / 4) give exactly these curvatures and reduce to the old restraints at
2 / 2. twist_k = 0 leaves the CH2 free to rotate about C-O.

**Cloud check (2026-12-29, seed 2, 389 nm, 120 trajectories each, ±160 cm-1):** planar start 5,428; with twist
and wag zero-point motion 5,318; twist curvature 1.0: 5,454; 0 (free rotation): 5,508 cm-1. A twist that is soft on
every state takes no recoil energy: by symmetry it exerts no force on a planar molecule, so it only matters if it is
unstable on the active state alone (a negative curvature there amplifies the zero-point twist). That is what
`uv_twist` measures; the sweep is for confirmation across seeds. `align_shift_eV` (set by setup_twist.py to the 37
run's shift) keeps the photon energies the same across the sweep.

**Reading.** k = 2.0 with zero-point motion against the 37 run (planar start) isolates the zero-point effect;
k = 2 -> 0 shows how much TKER a soft twist can take. If even k = 0 leaves TKER far above 3,800 cm-1, the twist is
ruled out as well. `uv_twist` says which k the ab initio surface has, state by state: a curvature that is small
everywhere is represented by the sweep; one that turns negative only where an A'' state comes close needs the A''
states in the dynamics (the non-planar surface).

## 10. Available energy and the angular analysis of Vansco et al. (2017)

**What the experiment reports.** I(theta) ~ 1 + beta P2(cos theta) only (no P4 term), from pBASEX-reconstructed
O(1D) images (2+1 REMPI at 205.47 nm, probe scanned over the Doppler profile). beta is taken over the central FWHM
of each TKER distribution and is "nearly unchanged with kinetic energy release" there; per wavelength 0.8-1.0,
weighted mean 0.93(4), chi = 37(1) deg from beta = 2 <P2(cos chi)>. TKER at 389 nm: peak 3,720, mean 3,800,
FWHM 3,990, E_T,max ~7,900 cm-1; 417 nm: 3,400 / 3,400 / 2,670 / ~6,800. D0 <= 49.0 kcal/mol. uv_fssh now reports
`beta_by_tker` (central FWHM, slow and fast wings), `tker_fwhm_cm` and `tker_max_cm` (99th percentile).

**Available energy.** align = "peak" moves the photon energy by the model band's offset from 335 nm, and that
offset goes straight into E_avl: for seed 2 (peak shift -0.40 eV) the ZPE-corrected E_avl at 389 nm was 10,510
cm-1 against the experiment's h nu - D0 = 8,578. align = "eavl" (stage function `eavl_shift`) instead chooses the
shift that gives E_avl = h nu - D0. Cloud check (seed 2, 389 nm, 120 trajectories): E_avl 8,599 cm-1; TKER 5,428 ->
4,737 cm-1 (experiment 3,800), FWHM 3,949 (3,990), 99th percentile 8,361 (E_T,max 7,900); TKER/E_avl 0.55 (0.43);
beta in the central FWHM 1.15 -> 1.24 (0.93). `run_closeout.sh eavl` runs the three seeds (39_eavl_s0-2).

## 11. Bright-state twist and a fixed total energy

**uv_twist result (37_uv_ch2free_s1, 870 ORCA runs, 67 min).** Curvatures at 5 and 10 deg agree (r = 0.97).
Grid medians (eV/rad^2; restraint 2.0), r_OO 1.2-1.5 / 1.5-1.8 / 1.8-2.2 / 2.2-2.8 / > 2.8 A:
S0 twist +2.1 / +1.6 / +1.0 / +0.2 / 0.0; S1 twist -0.7 / -2.5 / -0.5 / +0.1 / 0.0 (negative at 67-88 % of points
below 2.2 A); S2 +3.7 / +3.9 / +1.4 / -0.1 / 0.0. Wag: S0 +4.7 to +7.4, S1 +4.4 / +2.2 / +1.6 / +3.0 / +1.5.
Along trajectories the active state's twist median is +0.08 (43 % negative). The lowest A'' state lies 2-2.8 eV
above S0 at the Franck-Condon geometry (below the bright S1) and merges with the O(1D) states by 2.5 A. The
curvatures scatter strongly between neighbouring grid points (a smooth fit in r_OO, a_COO, r_CO explains little),
as expected when they come from A'/A'' mixing.

**Dynamics.** `[uv_dyn] state_twist_near / state_twist_far / state_twist_switch_A / state_twist_width_A` add a
per-state twist curvature to the adiabatic energies (photo._StateTwist; matrix, couplings unchanged) that switches
from its near value to its far value around r_OO = 2.0 A. `fix_energy = true` scales each start's velocities so
every trajectory has <E_S0 + kinetic> + h nu (model scale); starts already above that are replaced by feasible
ones. With `align = "eavl"` this gives E_avl = h nu - D0 at every wavelength (without it the 417 nm starts, picked
in the red tail at stretched O-O, carried 1,000-1,700 cm-1 too much).

**Run:** `bash examples/closeout/run_closeout.sh sttwist` (setup_sttwist.py: 40_sttw_k{none,-0.5,-1.5,-2.5}_s0-2,
S1 near value k, S0 2.1, S2 3.8, S3 0.3, far 0; 300 trajectories at 389 and 417 nm; ~1.5 h).

## 12. Gathering a sweep in one place

Every run writes `results/uv_fssh.json` under the same name, so files sent on their own lose their labels.
`collect_runs.py` reads each matching run's own `config.toml` (seed from the `[uv] model` path, the bright
state's twist from `[uv_dyn] state_twist_near`) and writes one folder:

```bash
bash examples/closeout/run_closeout.sh collect "40_sttw_k*_s*"
# same as: python3 examples/closeout/collect_runs.py runs "40_sttw_k*_s*"
```

Output in `runs/collected/40_sttw_k_s/`: a copy of each run's results, config and figures under its run name,
`summary.csv` (one row per run and wavelength), `summary_by_k.csv` (mean and spread over seeds),
`summary.md` (both tables plus the experiment) and `40_sttw_k_s.zip` with all of it, the one file to send.
It works on finished runs without rerunning anything, and the `sttwist` phase now calls it at the end.
Any other family of runs works too, e.g. `collect "39_eavl_s*"`.
