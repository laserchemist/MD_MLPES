# UV band of CH2OO: transition dipoles, the eigenvector test, and UV active learning

This guide covers the code for steps 2 and 4–8 of the UV plan ("Plan: testing the CH2OO diabatic surface against the
UV excitation profile"), plus the digitized experimental spectra the later steps compare with. Experimental
targets: Vansco, Li & Lester, *J. Chem. Phys.* **147**, 013907 (2017), and the papers it cites.

| Step | What | Command | Output |
|---|---|---|---|
| 1 | Digitized absorption spectra | `python -m diabml.digitize dawes2015 ja510736d.pdf` | `data/reference/dawes2015_fig2_*.csv` |
| 2 | Which model state is the bright B state | `python -m diabml.workflow.ch2oo uv_states RUN` | `results/uv_states.json`, `figures/UV1_states.png` |
| 4 | SA-CASSCF transition dipoles at every reference point | `python -m diabml.workflow.ch2oo tdm RUN --jobs 4` | `data/tdm.npz`, `results/tdm.json` |
| 5 | The eigenvector test | `python -m diabml.workflow.ch2oo tdm_fit RUN` | `models/tdm_*.pt`, `results/tdm_fit.json`, `figures/UV2–UV4` |
| 6 | Active learning over the Franck–Condon zone | `init AL --template uv_active`, then `all AL` | a new round, as for any active-learning run |
| 4–6 | Both lanes at once | `python -m diabml.workflow.uv_parallel RUN AL --cores 8` | all of the above |
| 7 | Nuclear-ensemble absorption spectrum | `python -m diabml.workflow.ch2oo uv_spectrum RUN` | `data/uv_ensemble.npz`, `results/uv_spectrum.json`, `figures/UV5` |
| 7b | Band from path-integral (PIMD) positions | `python -m diabml.workflow.ch2oo uv_pimd RUN` | `results/uv_spectrum_pimd.json`, `figures/UV5b` |
| 8 | Surface hopping from the bright state | `python -m diabml.workflow.ch2oo uv_fssh RUN --jobs 6` | `data/fssh.jsonl`, `results/uv_fssh.json`, `figures/UV6–UV7` |

`RUN` is an energy run folder with `data/refs.npz` (made by this workflow, so it carries `meta['spec']`, the CAS
settings) and `models/production.pt`. Use `[uv] model = "..."` in its `config.toml` for another model.

## Setup

```bash
pip install -e ".[qc,test]"      # numpy, scipy, matplotlib, torch, pyscf, pytest
python -m pytest -q tests/test_tdm.py tests/test_digitize.py     # about 40 s
```

## Running steps 4–6 in parallel

```bash
caffeinate -i python -m diabml.workflow.uv_parallel runs/<production run> runs/<new AL round> --cores 8
#   --tdm-share 0.5      fraction of the cores for lane A (default half)
#   --engine orca        lane B computes new points with ORCA (template default; ORCA_PATH) or pyscf
#   --skip A | --skip B  run one lane only;   --dry-run  print the commands only
```

It first runs `uv_states` (seconds) to find the bright state, writes the AL round's `config.toml` from the
`uv_active` template with state weights `1.0` on the bright state, `0.25` on S0 and `0.5` on the others, then starts
two lanes:

- **Lane A (steps 4–5):** `tdm --jobs nA` → `uv_states` (bright state now from the ab initio moments) → `tdm_fit`.
  PySCF runs one thread per process.
- **Lane B (step 6):** `all` on the AL round: refs, ladder, propose, compute, merge, train, figures, tables, report.

Console output of each lane: `RUN/logs/uv_lane_A.out`, `AL/logs/uv_lane_B.out`; per-stage logs as usual. Both lanes
resume where they stopped: rerun the same command after an interruption.

Afterwards: `python -m diabml.workflow.ch2oo production AL` for the refined surface, then
`uv_parallel AL <next round> ...` or `uv_parallel AL X --skip B` to redo the test on it.

## What each stage does

### `uv_states` (step 2)
Diagonalises the energy model's diabatic matrix at the Franck–Condon point (`[uv] fc`, default the CH2OO reference
geometry) and along the r(O–O) cut through it. For each adiabatic state it reports the vertical energy and the
weights of the five structures (three CH2O + O(¹D) components, the CH2O(T₁) + O(³P) biradical, the CH2O⁺ + O⁻
zwitterion). The bright state is chosen, in order of preference, from the ab initio |μ₀ₖ| near FC in `data/tdm.npz`,
from one SA-CASSCF at FC at the data's level (`[uv] fc_abinitio`, about 15 s), or from the largest biradical weight.
The ab initio choice matters: on a poorly trained model the biradical heuristic picked the wrong state in testing.

### `tdm` (step 4)
For every reference point, the same SA-CASSCF as the data (PySCF, field-free, from scratch). A point counts only if
all its roots reproduce the stored SA-CASSCF energies to `[uv] tol_uEh` (100 µEh), so the moments belong to the data's
own solution; failures are retried from the orbitals of matched neighbours (`[uv] retries`). The moments come from
the one-particle transition density of the CI vectors (`diabml/refs/transition.py`):

```
mu_kl = - sum_ij (C_act gamma^kl C_act^T)_ij <i|r|j>,    gamma^kl_pq = <k|a+_p a_q|l>
```

with the core and nuclear terms added on the diagonal (unrelaxed permanent dipoles). Units a.u. (e·bohr), the
molecular frame of `ch2oo_xyz`. `data/tdm.npz`: `tdm_au (N, n, n, 3)`, `e_cas`, `osc` (oscillator strengths from the
lowest root), `status` (`ok`, `other solution`, `failed`).

### `tdm_fit` (step 5): the eigenvector test
`diabml/tdm.py`. A network learns the diabatic dipole matrix μᵈ(R) (5×5 in-plane vectors); adiabatic moments follow
by the rotation that gives the energies, with the eigenvectors U(R) frozen from the energy model:

```
mu^a_kl(R) = sum_ij U_ik(R) U_jl(R) mu^d_ij(R)
```

The control is a network of the same size fitted directly to the adiabatic moments. If the eigenvectors are right,
μᵈ is smooth and the diabatic model should match or beat the control, and learn faster with fewer points (the
learning curve, `figures/UV3`). Both use a sign-free loss, because each state's CI phase and each eigenvector's sign
are arbitrary: `|p|² + |m|² − 2|p·m|` for transition moments, plain squared error for permanent dipoles. Pairs
involving a state within `[uv] min_gap_eV` of another state are left out, because nearly degenerate states mix
freely. Points beyond `[uv] r_max` are left out too, because the O(¹D) components become degenerate there.

`results/tdm_fit.json` records, per seed and per model, the |μ| RMSE (D) and median angle error for each state
pair on the held-out set, the learning curve, and the bright state at FC: vertical energy, |μ₀B|, f and the angle of
μ₀B to the O–O bond. Experiment: 37(1)° between the transition moment and the recoil direction. Earlier theory put
the moment about 30° from the O–O bond.

**Harder splits.** A random split almost never tests the places where a diabatic matrix should matter. So after
the random split, `tdm_fit` repeats the comparison on each split listed in `[uv] splits` (default `["gap", "r_OO"]`;
use `[]` to skip them):

- `gap` holds out the `gap_fraction` (default 0.15) of points with the smallest gap between adjacent states, still
  above `min_gap_eV`. Near an avoided crossing the adiabatic moments change fastest, and a matrix rotated by U(R)
  should follow them better than a direct fit.
- `r_OO` trains at r(O–O) ≤ `split_r_OO` (default 1.8 Å) and tests beyond it, toward dissociation.

These results go in `results/tdm_fit.json` under `splits`. `summary` gives the mean |μ| RMSE per pair for each
split, diabatic against adiabatic, and the log prints the same table. On these splits the eigenvectors either show
an advantage or they don't.

### `uv_active` template (step 6)
An active-learning round as for `active`, aimed at the UV band. The candidates come from
r(O–O) 1.22–2.3 Å, ∠COO 100–135°, r(C–O) 1.20–1.36 Å and ∠HCO 112–128°; coordinates the data do not have are ignored.
S0 must be within 1 eV of CH2O + O(¹D). The committee score weights the bright state 1.0 and S0 0.25.

### `uv_spectrum` (step 7): the band from a nuclear ensemble
`diabml/dynamics/photo.py` and `diabml/workflow/uv_dyn.py`. The stage starts at the S0 minimum of one ensemble
member's matrix (`[uv] model`, `[uv] member`) on the planar molecule, with the C–H frame held by the same stiff
restraints as the explore trajectories. It takes the normal modes there and draws `[uv_dyn] n_samples` geometries and
velocities from the harmonic v = 0 Wigner distribution. At each sample it computes the vertical energies, μ₀ₖ from
`models/tdm_<tdm_kind>.pt` (the default `diabatic` goes through the eigenvectors), and
f₀ₖ = ⅔ ΔE |μ₀ₖ|². It then sums Gaussians of width `broadening_eV`:

σ(E) = 1.0975×10⁻¹⁶ cm² eV × (1/N) Σᵢ Σₖ f₀ₖ(Rᵢ) g(E − ΔE₀ₖ(Rᵢ))

so the band's area is its oscillator strength. `UV5_spectrum.png` overlays the digitized Ting 2014 band in absolute
units (σ(340 nm) = 1.23×10⁻¹⁷ cm²) and the Beames and Sheps shapes. `results/uv_spectrum.json` gives the peak, the
FWHM, σ at the peak and at 340 nm, f over Ting's range against Ting's own f (about 0.10), and the shift that puts the
model peak at 335 nm. The second panel shows the reflection principle: the vertical energy and f at every sample
against r(O–O). A classical ensemble gives the envelope only; the weak vibronic structure of the red tail needs the
wavepacket (step 9).

**Zero-point treatment.**
- **Which modes get zero-point energy.** With `sample_modes = "model"` (the default), only the normal modes whose
  curvature comes mainly (> 5 %) from the learned surface are sampled; the log lists each mode's share. The C–H
  frame modes, which only the restraints hold, start at rest. Their zero-point energy would be fictitious, and in
  the dynamics it could leak into the reaction coordinate. The model coordinates keep their full spread, because
  the selected modes carry it.
- **Temperature.** `temperatures_K` gives one spectrum per temperature, using coth-weighted Wigner widths. The
  default `[0, 295]` covers the jet-cooled Beames band and the room-temperature Ting band. The first temperature's
  ensemble seeds `uv_fssh`.
- **`uv_pimd`** samples the positions from path-integral MD on S0 (`[uv_dyn.pimd]`; 8 chains at 150 K, where
  every surface mode is in v = 0). `beads` is a number or a list; the default `[32, 64]` runs both as a
  convergence check. Each bead number is kept in `results/uv_spectrum_pimd_P<beads>_T<T>.json` and skipped on
  rerun (`--force` redoes it). `tables/uv_pimd_convergence.csv` lists the coordinate spreads and band shape
  against beads. On 24_spec, going from 32 to 64 beads changed the FWHM by 3%, and PIMD on the harmonic surface
  reproduces the Wigner spreads (`examples/uv_checks/harmonic_pimd_check.py`). This is the exact, anharmonic quantum distribution of positions, which is
  all a vertical spectrum needs. `UV5b_spectrum_pimd.png` overlays it on the Wigner bands; the difference is the
  effect of anharmonicity, mostly along the soft O–O stretch. PIMD has no real-time momenta, so the dynamics
  keeps the Wigner starts.

### `uv_fssh` (step 8): surface hopping, O(¹D) TKER and β
For each wavelength in `[uv_dyn] wavelengths_nm`, the stage draws `n_traj` starts from the ensemble. A sample
qualifies when its bright-state vertical energy is within `window_eV` of the photon energy, and samples are drawn
with probability proportional to f. With `align = "peak"` the photon energy is first moved by the spectrum's shift,
so a wavelength excites the same part of the band as in experiment. The window doubles if it holds fewer than 20
samples.

Each trajectory is FSSH on the same single matrix:
- **Electrons** use local diabatization: over a step the learned matrix is the diabatic Hamiltonian, so the
  amplitudes stay exact through narrow avoided crossings.
- **Hops** use Granucci–Persico–Toniolo probabilities.
- **On a hop**, velocities are rescaled along d_kl.
- **Decoherence** is energy-based (C = `decoherence` hartree).
- **Nuclei** move by velocity Verlet with `dt_fs` = 0.2.
- **Restraints.** With `damp_dihedral = true` (the default for these stages) each H–C–O–O dihedral restraint is
  multiplied by sin²(C–O–O) / sin² of its reference value. The plain term is undefined at linear C–O–O and made
  a few trajectories gain exactly 2 or 4 eV. At the S₀ minimum the two forms agree in value, slope and curvature.
  Runs that already have `data/fssh.jsonl` from the undamped surface should move it aside before rerunning.

A trajectory stops when r(O–O) > `r_diss` (dissociated) or at `t_max_fs` (bound). Finished trajectories are
appended to `data/fssh.jsonl`, so rerunning the command resumes where it stopped.

`results/uv_fssh.json` reports, per wavelength:
- yield and dissociation time;
- final adiabatic state, and the diabatic structure it ends in (which O(¹D) component, or another channel);
- hops per trajectory and the largest energy drift;
- TKER of O against CH₂O (cm⁻¹), and TKER / E_avl, where E_avl = total energy − the channel's asymptote;
- β = 2⟨P₂(cos χ)⟩, with χ between μ₀B at t = 0 (rotated into that sample's frame) and the O recoil velocity.

Two more outputs address the zero-point energy:
- **Corrected TKER fraction.** `tker_fraction_zpe_corrected` uses E_avl minus the harmonic zero-point energy of
  the CH₂O product's model modes (`product_zpe`). Classical trajectories count that energy as available, but
  quantum mechanically it stays in the product. `h2co_internal_cm_mean` is the corrected E_avl minus TKER.
- **H₂CO C–O stretch quanta.** `h2co_co_stretch` bins the classical action of the C–O stretch at the end of each
  trajectory, both with Gaussian binning (Bonnet and Rayez; width `gb_fwhm`) and with standard rounding. It also
  reports the fraction of trajectories that end below the zero-point level. Vansco find about two quanta most
  probable at 417 nm.
- **Energy partition.** `energy_partition` splits the classical E_avl at r_diss into TKER, CH₂O rotation
  (½ Lᵀ I⁻¹ L about the CH₂O centre of mass), the rest of the CH₂O kinetic energy, and a residual (CH₂O
  vibrational potential energy plus what is still in the O···CH₂O interaction). It also gives the mean C–O
  stretch energy. It is recomputed from the stored end points whenever `uv_fssh` is rerun.

These are compared with Vansco 2017: β = 0.93(4), χ = 37(1)°, TKER / E_avl = 0.43(3), and ⟨TKER⟩ = 3800 cm⁻¹ at
389 nm and 3400 cm⁻¹ at 417 nm.

Caveats:
- The dynamics is planar, so only A′ states are included.
- Classical nuclei carry the sampled zero-point energy, which inflates E_avl and TKER relative to experiment.
  Compare TKER / E_avl first.
- The run uses one ensemble member's matrix, so its couplings are the model's own.

Cost: about 6 ms per step for the 5×5 matrix and its Jacobian. With `t_max_fs` = 300 and `dt_fs` = 0.2 that is at
most about 10 s per trajectory per process, and CH₂OO usually dissociates within 100 fs.

### `uv_fc_check`: is the band position a reference-level error?

The band from `uv_spectrum` has the right width and strength but peaks ~0.26 eV blue of experiment, while the model's
bright gap at FC matches its own SA-CASSCF(8,6)/cc-pVDZ + SC-NEVPT2 data. This stage recomputes the bright-state gap
at higher levels in ORCA, at FC geometries taken from `data/uv_ensemble.npz`:

```bash
python -m diabml.workflow.ch2oo uv_fc_check runs/28_uv_fcw --orca /path/to/orca_folder --jobs 6
```

* Points: `[uv_fc_check] n_points` (20): the sample nearest the S0 minimum, then farthest-point sampling in the model
  coordinates. Geometries are built from the model coordinates (planar, Cs), as the data were.
* Levels: every `active_spaces` x `bases` (default (8,6), (12,10) x cc-pVDZ, aug-cc-pVTZ), each SA4-CASSCF +
  SC-NEVPT2 + QD-NEVPT2. The data's own level is always run as the control, in ORCA, so
  `gap(level) - gap(control)` is the pure level effect. EOM-CCSD/aug-cc-pVTZ at the first `eom_points` (3).
* Bright state: largest oscillator strength in ORCA's absorption table for each flavour (else the model's index).
* Outputs: `results/uv_fc_check.json` (per-level mean/sd of level - model and level - control, the residual sd
  after a linear fit in the coordinates, and the band peak shifted by the mean correction), `tables/uv_fc_check.csv`,
  `figures/UVC1_fc_check.png`. Inputs and outputs stay in `data/uv_fc_check/`; reruns reuse finished outputs.
* Reading: sd and residual sd below ~0.05 eV -> a constant (or linear) shift of the bright state is enough; larger ->
  recompute the excited-state data at the better level and refit.
* Larger spaces start from RI-MP2 natural orbitals (`guess = "mp2no"`, one RI-MP2 per point and basis, files
  `p###_mp2_<basis>.*`). ORCA's default start (canonical RHF orbitals around the HOMO-LUMO gap) gave a (12,10) with
  three nearly inactive orbitals (occupations 0.02, 1.99, 1.99) on run 28. Check the first point's log line: it
  prints the natural-orbital occupations; above 1.98 or below 0.02 means the space still missed the intended orbitals.
  Levels from MP2 orbitals carry `_mp2no` in their names, so earlier default-start outputs are not reused for them.
* Cost: aug-cc-pVTZ NEVPT2 and EOM-CCSD dominate. `keywords` adds options to the CASSCF `!` line (e.g. RI).
* MRCI+Q (`mrci = true`, off by default): SA-CASSCF in the data's active space (or `mrci_space`) and `mrci_basis`
  (cc-pVTZ), then ORCA's MRCI on the same A' roots (all singles and doubles from the CAS references, frozen 1s
  cores), at the first `mrci_points` (5). This tests the reference method rather than the basis or space. ORCA's final
  energies include the unselected-CSF estimate and the Davidson-1 correction (`mrci_q_gap_eV`); the plain MRCI and
  Pople-corrected gaps are stored too. When a QD-NEVPT2 level with the same space and basis was run, the json gives
  `minus_same_level_qd`: the MRCI+Q minus QD-NEVPT2 difference at fixed basis. Run 28, point 0, cc-pVDZ: MRCI+Q
  3.853 eV vs QD-NEVPT2 3.905 eV (-0.05 eV; Pople -0.08 eV), 66 s on one core. To keep earlier results, run it in a
  copy of the run folder (it rewrites `results/uv_fc_check.json`); finished NEVPT2/EOM outputs are reused.

### `uv_band9`: is the band position a sampling error?

The model and its Wigner ensemble cover three planar coordinates (r_OO, a_COO, r_CO); the CH2 group is held by
restraints, so six of the nine modes carry no zero-point motion in the band. This stage builds the band ab initio, with
no network, from Wigner geometries of the 9-D CCSD(T) well (`[uv_band9] well_model`, default
`../31_cc4d/models/well9d.npz`):

```bash
python -m diabml.workflow.ch2oo uv_band9 runs/28_uv_fcw --orca /path/to/orca_folder --jobs 12
```

* Full set: `n_points` (600) harmonic Wigner samples of all nine modes (Eckart-projected Cartesian normal modes of
  the polynomial's exact Hessian). Control: the first `n_control` (300) of the same draws with every non-skeletal
  mode (skeletal = r_OO + a_COO + r_CO carry over half the potential-energy distribution) set back to zero, so
  full − control is a paired difference.
* Level: SA`nroots`-CASSCF(data space)/`basis` + QD-NEVPT2, no symmetry (`nroots` 6: A′- and A″-like roots
  together), default cc-pVDZ. Band = sum over roots of Gaussians (`broadening_eV` 0.08) weighted by ORCA's QD-NEVPT2
  oscillator strengths.
* Outputs: `results/uv_band9.json` (per set: band peak, FWHM, f, mean bright gap; `full_minus_control`; control
  minus the model's `uv_spectrum` band; each band maximum with its bootstrap sd; `best_estimate` = the model's smooth
  band peak moved by mean gap differences: paired full − control and, from `uv_fc_check.json`, MRCI+Q − model),
  `tables/uv_band9.csv`, `figures/UVB9_band9.png`. Inputs/outputs in `data/uv_band9/`, reused.
* Run 28 (2026-12-21, 556 + 293 geometries, 3 h at 12 jobs): paired full − control −0.019 ± 0.012 eV (the six modes
  widen the band, sd 0.39 → 0.45 eV, but hardly move it); best estimate 3.79 eV (327 nm) against 335 nm. The band
  maxima (317 and 292 nm) are within the bootstrap noise of a two-humped band and should not be quoted.

`[uv_dyn] zpe_scale` (default 1) scales the energy in every sampled mode of the `uv_spectrum` ensemble, which seeds
`uv_fssh`: a reduced-zero-point start to test zero-point leakage into the recoil energy. Run it in a copy of the run
folder (move `data/fssh.jsonl` aside). Run 28 with `zpe_scale = 0.5`: TKER 6,950 / 6,610 / 6,150 cm⁻¹ at
355 / 389 / 417 nm against 7,100 / 6,740 / 6,700 with the full zero point (experiment 3,800 at 389, 3,400 at 417):
removing ~1,600 cm⁻¹ of start energy takes off only 130–550 cm⁻¹, so zero-point leakage is not the cause.

### `uv_ch2_force`: do the CH2 restraints hide real forces?

```
python -m diabml.workflow.ch2oo uv_ch2_force runs/28_uv_fcw --jobs 12 --orca DIR
```

Half the sampled zero-point energy barely lowers the FSSH TKER (6,740 -> 6,610 cm-1 at 389 nm against 3,800
measured), so zero-point leakage does not explain it. The model holds the CH2 group with restraints that are the same
on every state, so the H2CO fragment cannot take up energy through its bend, rock or C-H stretches. This stage
measures what the real surfaces do there before a higher-dimensional fit is attempted.

- `[uv_ch2_force] n_traj` (8) dissociating trajectories at `wavelength_nm` (388.86), spread over their dissociation
  times, are run again with the model from the same start and seed (the log says whether each rerun is identical to
  fssh.jsonl), with positions recorded; frames at `times_fs` (0-100 fs) while r_OO <= `r_max` (3.0 A).
- At each frame: SA4-CASSCF(8,6)+NEVPT2 (the data's level and A' roots, `level` qd) at the frame and +-h along r_CH1,
  r_CH2, a_HCO1, a_HCO2 and r_CO (h 0.01 A, 1 deg; displaced runs read the frame's orbitals). r_CO is a check:
  the model describes it. With `out_of_plane` the CH2 twist and wag curvatures come from no-symmetry SA6 runs
  (h 5 deg; the A' roots are matched by energy). 14 ORCA runs per frame, about an hour for ~60 frames at 12 jobs.
- The model's numbers come from the same displaced geometries on the restrained surface, state by state.

Outputs: results/uv_ch2_force.json (per frame and state: gradients, curvatures, g_k - g_S0, reorganization energy;
summary over active-state frames), tables/uv_ch2_force.csv, figures/UVCH2_force.png.

How to read it: `g_ab_minus_s0` is the state-specific push on CH2 that the model sets to zero. The in-plane
reorganization energy (sum g^2/2k, diagonal) ab initio minus model, against the ~0.36 eV excess TKER at 389 nm,
says whether the restraints can account for the recoil miss. A negative twist or wag curvature on the active state
means the planar trajectory sits on a ridge (a case for non-planar surfaces). Frames whose active state is within
0.05 eV of another are left out of the summary.

## Checks done

- SA4-CASSCF(8,6)/6-31G* at the reference geometry (r(O–O) 1.35 Å, ∠COO 117.7°) reproduces the shipped energies to
  below 1 µEh. S1 is the bright state: 4.35 eV vertical (experiment 3.70 eV at the band peak), |μ₀₁| = 2.63 D,
  f = 0.114, 27° from the O–O bond. S2 and S3 are nearly dark (0.26 and 0.03 D). The out-of-plane component is
  exactly 0, as it should be for A′ states.
- End to end on a 45-point CASSCF grid: refs, train, `uv_parallel` with both lanes (tdm on 45/45 points; one AL round
  with 4 new points), `tdm_fit` (FC: S1, 2.32 D, f = 0.09, 27°). With 36 training points and a briefly trained
  energy model the two TDM models tie. The real test needs the production data.
- Unit tests (`tests/test_tdm.py`). The loss is invariant to state signs. On a synthetic system with a sharp
  avoided crossing, the diabatic model recovers the moments and beats the direct fit. The PySCF transition-dipole
  matrix is symmetric, and its diagonal equals each state's own dipole.

## Caveats

- The moments are SA-CASSCF moments, while the energies may be NEVPT2. Where SC-NEVPT2 reorders roots,
  `ref.extra['state_order']` permutes the moments to match the energy order. QD-NEVPT2 moments from ORCA at a few
  points are the next refinement.
- Points repaired or computed with ORCA may land on another SA-CASSCF solution in PySCF. Those points are marked
  `other solution` and left out, as in the `dipoles` stage.
- The `tdm` checkpoint is tied to the list of points, so a merged AL round recomputes the moments of every point.

## Digitized spectra (step 1)

`python -m diabml.digitize dawes2015 <ja510736d.pdf> --overlay check.png --plot replot.png` reads Fig. 2 of Dawes,
Jiang & Guo, *JACS* **137**, 50 (2015). It contains Ting et al. 2014 (solid line, 438 points), Sheps 2013 (dotted
line, 155 dots), Beames et al. 2012 (squares, 29 of about 40 markers) and the 1-D MRCI-F12 calculation (red, 558
points). All are normalised to the band peak; `diabml.digitize.absolute_scale` puts them on σ(340 nm) =
1.23×10⁻¹⁷ cm² (Ting). Each CSV header records the calibration and what is uncertain. The journal figure is not stored:
keep the PDF and rerun. `data/reference/ch2oo_uv_targets.json` holds the VMI targets (β, χ, TKER, D₀, thresholds).


## Refitting with weight on the well and Franck-Condon region

`[train.region_weight]` multiplies each point's squared error by 1 + boost·exp(−d²/2), where d is the scaled
distance from `center` (per-coordinate `widths`). `state_weights` weight S0..S3. Off by default. Example for the
UV work (S0 bend and S1 C-O force near Franck-Condon):

```toml
[train.region_weight]
enabled = true
boost = 4.0
center = {r_OO = 1.35, a_COO = 117.7, r_CO = 1.272}
widths = {r_OO = 0.1, a_COO = 8.0, r_CO = 0.06}
state_weights = [1.0, 1.0, 0.5, 0.5]
```

`results/metrics.json` reports `test_rmse_near_center_kcal` for every split and coupling-fit seed (always, also
without weighting), so weighted and unweighted fits can be compared on the same points. The coupling fit now also
saves every seed as `models/coupfit_w<weight>_seed<seed>.pt` (the plain `coupfit_w<weight>.pt` is the first seed);
point `[uv] model` at the seed with the best held-out couplings.

## Close-out (work packages 1-3)

Band budget (`uv_band_close`), exit-channel force check (`uv_exit_check`), 3-D wavepacket (`uv_wavepacket`) and
3-atom FSSH (`uv_fssh3`): see [uv_closeout.md](uv_closeout.md) for the run manual.
