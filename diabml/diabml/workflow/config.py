"""Run configuration for the CH2OO workflow: one config.toml per run folder.

A run folder holds everything one study produces:

    <run>/config.toml     the only input file (edit it, then run the stages)
    <run>/data/           refs.npz (reference energies + diagnostics), scan_checkpoint.npz, ladder.json
    <run>/models/         trained models: name.pt (weights + JSON spec) and name.json; load with diabml.models.load_model
    <run>/results/        metrics.json, curves.npz (numbers behind every figure and table)
    <run>/figures/        PNG figures
    <run>/tables/         CSV and Markdown tables
    <run>/logs/           one log per stage
    <run>/report.html     figures and tables on one page

Templates (python -m diabml.workflow.ch2oo init <run> --template NAME):
    quick        smoke test on the shipped CASSCF data, small epochs (minutes)
    baseline     shipped CASSCF data, full training settings: reproduces the talk's CH2OO results
    nevpt2_2d    new SA-CASSCF + SC-NEVPT2 / cc-pVDZ scan on the planar (r_OO, angle COO) grid
    cas_3d       adds the C-O1 stretch as a third coordinate (planar 3D grid)
    restraint    trains on an existing refs.npz with a diabatic restraint on the zwitterion structure
    active       one active-learning round: extend an existing refs.npz where a committee of models disagrees
    explore      one round of active learning from dynamics: trajectories find where the surface becomes uncertain
"""
from __future__ import annotations

import copy
from pathlib import Path

try:                       # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib

PACKAGE_ROOT = Path(__file__).resolve().parents[2]      # the folder holding pyproject.toml and data/

DEFAULTS = {
    'run': {'name': '', 'description': '', 'threads': 8},
    'refs': {
        'source': 'compute',            # compute | file
        'file': '',                     # a RefSet .npz when source = "file" ({diabml} = package root)
        'basis': '6-31g*', 'ncas': 6, 'nelecas': 8, 'nroots': 4,
        'spin': 'singlet',              # singlet | triplet
        'dynamic': 'none',              # none | nevpt2
        'energy': 'casscf',             # which energies the models learn: casscf | nevpt2
        'max_cycle': 100,
        'grid': {'r_OO': [1.20, 1.275, 1.35, 1.425, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00, 2.15, 2.30, 2.50, 2.75,
                          3.00, 3.50, 4.00, 5.00, 6.50, 8.00],
                 'a_COO': [65.0, 85.0, 100.0, 117.7, 135.0, 155.0]},
    },
    'ladder': {'compute': False, 'basis': 'aug-cc-pvtz', 'use': 'experiment'},
    'nacs': {'enabled': False, 'points': 'cut', 'pairs': [[0, 1], [1, 2], [2, 3]], 'r_max': 4.0,
             'energy_tolerance_eV': 0.01},
    'frame': {'zeta_env': 1.0, 'r_ref': 1.35, 'feature_zetas': [0.6, 1.0, 1.6],
              'ion_wall_r_eq': 1.35, 'ion_wall_rho': 0.3, 'covalent_wall': [2000.0, 0.1],
              # guard: networks frozen outside the data (smooth clamp), plus a wall k (r_w - r)^2 on every structure
              # starting `offset` inside the shortest r_OO of the data: [k (eV/A^2), offset (A)]
              'guard': False, 'guard_margin_r': 0.05, 'guard_soft_r': 0.0125, 'inner_wall': [30.0, 0.1],
              # fragment (CH2O) energy vs r_CO: 'spline' (smooth; parabolas curving up at least asymptote_curv_min
              # eV/A^2 beyond the data) or 'linear' (the old form: kinks at the grid r_CO values, flat outside)
              'asymptote': 'spline', 'asymptote_curv_min': 20.0},
    'train': {
        'models': ['framed', 'cdnn'],
        'exclude_flagged': True,        # drop unconverged / inconsistent-active-space points
        'max_casci_mismatch_hartree': 1e-3,  # NEVPT2 data: drop points whose CASCI states differ from SA-CASSCF
        'sort_states': True,            # train on energies in ascending order (state-specific NEVPT2 can reorder roots)
        'hidden_framed': [128, 64], 'hidden_cdnn': [128, 64], 'coupling_init': 0.1,
        'lr_framed': 2e-3, 'lr_cdnn': 1e-3, 'alpha2': 1e-6,
        'epochs': 6000, 'restarts': 2, 'seeds': [0, 1, 2],
        'random_split': {'enabled': True, 'train_fraction': 0.75, 'val_fraction': 0.125},
        'extrapolation': {'enabled': True, 'r_train_max': 2.3},
        'learning_curve': {'enabled': True, 'n_train': [20, 40, 60, 90], 'test_fraction': 0.2},
        'restraint': {'enabled': False, 'weights': [0.0, 0.1, 1.0, 10.0], 'states': 'all', 'q_ref': 'auto',
                      'min_gap_eV': 0.1},
        'region_weight': {'enabled': False, 'boost': 4.0,       # loss weight 1 + boost * exp(-d^2/2) near center
                          'center': {'r_OO': 1.35, 'a_COO': 117.7, 'r_CO': 1.272, 'r_CH': 1.08, 'a_HCO': 118.0},
                          'widths': {'r_OO': 0.1, 'a_COO': 8.0, 'r_CO': 0.06, 'r_CH': 0.05, 'a_HCO': 5.0},
                          'state_weights': [1.0, 1.0, 1.0, 1.0]},
        'coupling_fit': {'enabled': False, 'weights': [0.0, 0.1, 1.0], 'charge_weight': 1.0, 'min_gap_eV': 0.1,
                         'cap': 5.0},
    },
    'active': {
        'enabled': False,
        'committee': 5, 'bootstrap': 0.9, 'epochs': 4000,
        'n_candidates': 20000, 'r_max': 3.0, 'bounds': {}, 'exclude': [],
        'states': [0, 1, 2, 3], 'state_weights': [1.0, 1.0, 0.5, 0.5],
        'max_S0_eV': 3.0,
        'n_new': 60, 'min_distance': 1.0,
        'length_scales': {'r_OO': 0.1, 'a_COO': 10.0, 'r_CO': 0.05, 'r_CH': 0.05, 'a_HCO': 10.0},
        'nacs': True, 'seed': 0,
    },
    'explore': {
        'enabled': False,
        'r_oo': [1.35, 1.6, 1.9], 'temperatures': [1000.0, 1500.0, 2000.0], 'seeds': 1,   # one trajectory each
        'steps': 3000, 'dt': 0.1, 'state': 0,
        'spread_eV': 0.25, 'data_distance': 1.5, 'jump_meV': 5.0, 'force_max': 25.0, 'lookahead_fs': 5.0,
        'gap_eV': 0.25, 'massey': 0.1,
        'max_new': 40, 'train_after': False,
    },
    'uv': {                         # UV band of CH2OO: transition dipoles and the eigenvector test (diabml/workflow/uv.py)
        'model': 'production.pt',   # energy model in models/ whose eigenvectors are tested
        'member': 0,                # ensemble member whose matrix gives the eigenvectors (members are not averaged)
        'fc': {},                   # Franck-Condon point; {} = CH2OO reference geometry (diabml.geometry.CH2OO_REF)
        'fc_abinitio': True,        # uv_states: pick the bright state from one SA-CASSCF at FC when data/tdm.npz is absent
        'jobs': 4,                  # tdm stage: PySCF processes (one thread each)
        'tol_uEh': 100.0,           # tdm stage: SA-CASSCF energies must match the data this closely (same solution)
        'retries': 2,               # tdm stage: retries from matched neighbours' orbitals
        'r_max': 4.0,               # tdm_fit: leave out larger O-O distances (O(1D) components degenerate)
        'min_gap_eV': 0.136,        # tdm_fit: drop a pair where either state is closer than this to another (5 mEh)
        'n_states': 4,              # adiabatic states with ab initio moments (the SA roots)
        'hidden': [64, 64], 'epochs': 4000, 'lr': 3e-3, 'diag_weight': 0.1,
        'test_fraction': 0.15,      # fixed held-out test set for the eigenvector test
        'seeds': [0, 1, 2],
        'learning_curve': [0.05, 0.1, 0.25, 0.5, 1.0],   # fractions of the non-test points; [] to skip
        'splits': ['gap', 'r_OO'],  # harder tests besides the random split; [] to skip (diabml.workflow.uv.tdm_split)
        'gap_fraction': 0.15,       # gap split: fraction of points (smallest adjacent-state gap) held out
        'split_r_OO': 1.8,          # r_OO split: train at r_OO <= this (Angstrom), test beyond
    },
    'uv_dyn': {                     # UV band, steps 7-8 (diabml/workflow/uv_dyn.py): ensemble spectrum and FSSH
        'tdm_kind': 'diabatic',     # transition moments from models/tdm_<kind>.pt (diabatic: through the eigenvectors)
        'n_samples': 5000,          # Wigner samples of S0 (harmonic; v = 0 at 0 K)
        'temperatures_K': [0.0, 295.0],   # spectra at these temperatures (Beames: jet; Ting: room T); the first seeds uv_fssh
        'sample_modes': 'model',    # model: only modes the surface describes get zero-point energy (C-H frame at rest); all
        'min_cm': 100.0,            # normal modes below this are not sampled (translations, rotations)
        'hessian_delta': 0.005,     # A: finite-difference step of the S0 Hessian for the Wigner modes (larger = smooths
                                    # network ripples; 0.005 reproduces runs before 2026-12-29)
        'max_sample_cm': 0.0,       # > 0: modes above this start at rest too (C-H stretches of a 5-D model); 0 = off
        'zpe_scale': 1.0,           # < 1: reduced zero-point start (energy in every sampled mode times this); seeds uv_fssh
        'seed': 0,
        'broadening_eV': 0.05,      # Gaussian standard deviation per sample
        'E_min_eV': 2.4, 'E_max_eV': 6.0,
        'wavelengths_nm': [308.0, 355.0, 363.69, 372.10, 380.40, 388.86, 397.08, 408.69, 417.29],   # Vansco 2017
        'align': 'peak',            # peak: shift the model's band onto the 335 nm peak before choosing starts; eavl:
                                    # shift so that E_avl = h nu - D0 (experiment's 49.0 kcal/mol); none
        'align_shift_eV': None,     # a number: use this shift (eV) instead of the band's (fixed across a sweep)
        'window_eV': 0.05,          # starts: bright-state vertical energy within this of the photon energy
        'n_traj': 50,               # trajectories per wavelength
        'dt_fs': 0.2,               # time step (the restrained C-H frame needs <= 0.25 fs)
        't_max_fs': 300.0,
        'r_diss': 4.0,              # Angstrom: dissociated beyond this r_OO
        'decoherence': 0.1,         # hartree; energy-based decoherence constant C (0 switches it off)
        'reverse_frustrated': False,
        'record_every': 5,          # steps between stored points of each trajectory
        'damp_dihedral': True,      # H-C-O-O restraints scaled by sin^2(C-O-O): no flips near linear C-O-O
        'twist_k': -1.0,            # eV/rad^2: CH2 twist (rotation about C-O) curvature; < 0 = old dihedral restraints
                                    # (2 x 1.0 eV/rad^2 on twist and wag); 0 = free twist. See reduced_restraints.
        'wag_k': -1.0,              # eV/rad^2: CH2 wag (H atoms out of plane on opposite sides); < 0 = old default
        'sample_out_of_plane': False,   # Wigner: give the twist and wag zero-point motion (non-planar starts)
        'state_twist_near': [],     # eV/rad^2 per adiabatic state (S0, S1, ...): twist curvature at short r_OO (empty
                                    # = off; added to the adiabatic energies, see photo._StateTwist)
        'state_twist_far': [],      # ... beyond the switch (empty = 0: free rotation once O has left)
        'state_twist_switch_A': 2.0,
        'state_twist_width_A': 0.15,
        'fix_energy': False,        # scale start velocities so every trajectory has <E_S0 + kin> + h nu (model scale)
        'jobs': 4,                  # processes (one thread each)
        'gb_fwhm': 0.1,             # Gaussian binning width (quanta) for the H2CO C-O stretch
        'pimd': {'beads': [32, 64], 'temperature_K': 150.0, 'n_chains': 8, 'equil_steps': 1000, 'steps': 4000,
                 'every': 20, 'dt_fs': 0.25, 'max_samples': 20000},   # uv_pimd: path-integral positions for the band; beads a number or a list (convergence check)
    },
    'uv_band_close': {              # work package 1 (diabml/workflow/uv_band_close.py): close the band position
        'window_nm': [279.22, 483.96],   # moments over Ting et al.'s digitized range (both curves cut the same way)
        'stop_eV': 0.05,            # predicted-minus-Ting first moment below this: the band is closed, stop
        'tz_level': 'cas86_ccpvtz', # uv_fc_check level whose QD-NEVPT2 gaps pair with the cc-pVQZ runs
        'qz': True,                 # QD-NEVPT2 (data active space) in qz_basis at the first qz_points uv_fc_check points
        'qz_mrci': True,            # ... and MRCI+Q in qz_basis there (the slow part: ~1-2 h per point)
        'qz_basis': 'cc-pVQZ',
        'qz_points': 5,
        'ratio_fit': 'linear',      # MRCI/QD oscillator-strength ratio vs the coordinates: linear | constant
        'broadening_eV': 0.05,
        'jobs': 0, 'maxcore': 4000, 'timeout_s': 28800,
    },
    'uv_exit_check': {              # work package 2 (diabml/workflow/uv_exit_check.py): model vs ab initio along FSSH paths
        'source': '../28_uv_fcw/results/uv_ch2_force.json',   # uv_ch2_force results (ab initio C-O gradients, gaps)
        'models': [],               # model files (relative to this run's models/); empty: every models/coupfit_*_seed*.pt
        'baseline': '../../27_fc_weighted/models/coupfit_w0.1_seed1.pt',   # the run-28 model, for before/after
        'bins': [1.2, 1.8, 2.2, 3.0],   # r_OO bins (A)
    },
    'ch2_free': {                   # work package 4 (diabml/workflow/ch2_free.py): free symmetric CH2 (r_CH, a_HCO)
        'source': '../33_exit2/data',     # ch2_lift: the 3-D data folder to lift (refs, nacs, orbital libraries)
        'uv_data': '../28_uv_fcw/data',   # ch2_lift: UV-run data (refs + row-aligned tdm.npz) to lift -> data/lifted/uv/
        'source_run': '../34_uv_exit2_s2',    # ch2_sample: UV run whose trajectories (fssh.jsonl) give the skeletons
        'wavelengths_nm': [],       # [] = every wavelength in its fssh.jsonl
        'n_traj': 40,               # dissociating trajectories rerun per wavelength (spread over dissociation times)
        'dt_frame_fs': 3.0, 't_max_fs': 150.0,   # a frame every dt_frame_fs up to t_max_fs ...
        'r_max': 4.0,               # ... while r_OO <= r_max (A)
        'n_wigner': 400,            # ground-state Wigner geometries of the source run (well, Franck-Condon zone)
        'inside_data': True,        # keep only skeletons inside the data's r_OO / a_COO / r_CO box
        'n_draw': 3,                # CH2 geometries per skeleton
        'product_ch2': {'r_CH': 1.105, 'a_HCO': 122.0},   # centre of the draws at r_OO >= 3 A (H2CO); reactant 1.08/120
        'sd_r_CH': 0.04, 'sd_a_HCO': 5.0,        # Gaussian draws around the centre ...
        'uniform_fraction': 0.3,    # ... or, with this probability, uniform in the box:
        'r_CH_box': [0.98, 1.22], 'a_HCO_box': [104.0, 136.0],
        'n_points': 800,            # farthest-point selection down to this many ...
        'n_points_wigner': 100,     # ... of which this many from the Wigner (well / Franck-Condon) candidates first
        'min_distance': 0.5,        # ... none closer than this (scaled) to the data or to each other
        'scales': {'r_OO': 0.1, 'a_COO': 10.0, 'r_CO': 0.05, 'r_CH': 0.03, 'a_HCO': 4.0},
        'asym_r_CH': [1.00, 1.04, 1.08, 1.12, 1.17],     # asymptote block at the largest r_OO: far r_CO values x these
        'asym_a_HCO': [108.0, 114.0, 120.0, 126.0, 132.0],
        'asym_a_COO': 117.7,
        'seed': 0,
    },
    'uv_wp': {                      # work package 3 (diabml/workflow/uv_wavepacket.py): 3-D wavepacket + 3-atom FSSH
        'R': [1.0, 9.0, 0.025],     # Jacobi R grid: min, max, step (A); step 0.025 holds kinetic energies to ~3 eV
        'r': [1.06, 1.88, 32],      # X-O1 distance (r_CO + 0.078 A): sine DVR on (min, max) with n points
        'n_gamma': 72,              # Gauss-Legendre angles (CH2O rotation to j ~ 60)
        'ch2_inertia': False,       # True: rigid CH2 locked to the C-O axis (as the restrained 5-atom model); False:
                                    # point-mass X, the same Hamiltonian as uv_fssh3
        'e_cap': 6.5,               # eV: eigenvalues of the matrix capped here (extrapolation, spectral range)
        'r_oo_min': 1.0, 'd_co2_min': 1.15,   # A: walls where the geometry leaves the model's domain
        'R_gs_max': 3.0,            # ground state computed on R <= this (the well)
        'tdm': 'diabatic',          # diabatic: mu(R) from models/tdm_diabatic.pt | condon: its value at the minimum
        'excited': [1, 2, 3],       # adiabats the packet starts on (the model's S1-S3)
        't_max_fs': 300.0, 'dt_fs': 1.0,
        'R_cap': 7.0, 'cap_eV': 0.5,     # absorbing mask from R_cap to the grid end
        'R_flux': 6.5,              # flux surface for the product analysis (A, inside R_cap)
        'flux_window_eV': 0.0,      # Gaussian time window on the flux amplitudes (0: none)
        'broadening_eV': [0.01, 0.05],   # spectra with these Gaussian line widths
        'E_ph_min': 2.6, 'E_ph_max': 5.4, 'dE_ph': 0.005,   # photon energies (eV, model scale)
        'wavelengths_nm': [308.0, 355.0, 388.86, 417.29],
        'align': 'peak',            # peak: photon energies shifted by the wavepacket band's offset from 335 nm | none
        'tker_width_cm': 150.0,     # Gaussian width for the quantum P(TKER) curves
        'jobs': 2,                  # processes (one per polarization); threads = [run] threads / jobs
        'seed': 0,
        'fssh_samples': 20000, 'fssh_n_traj': 500, 'fssh_window_eV': 0.05, 'fssh_dt_fs': 0.25,
        'fssh_t_max_fs': 300.0, 'fssh_r_diss': 4.0, 'fssh_jobs': 8,
    },
    'audit': {
        'orca': '',                 # ORCA folder or executable (or --orca, or the ORCA_PATH environment variable)
        'jobs': 6, 'tol_uEh': 50.0, 'retries': 2, 'qd': True, 'maxcore': 2000, 'timeout_s': 3600,
    },
    'dipoles': {
        'jobs': 6,                  # PySCF processes (one thread each)
        'field_au': 0.002,          # finite field (a.u.); 0.001 gives the same dipoles to < 0.001 D
        'tol_uEh': 100.0,           # field-free SA-CASSCF energies must match the data this closely (same solution)
        'retries': 2,               # retries from matched neighbours' orbitals
    },
    'dipole_fit': {
        'members': 5, 'hidden': [64, 64], 'epochs': 3000, 'lr': 3e-3,
        'gap_mEh': 5.0,             # leave out points where S1 - S0 is smaller (finite differences of near-degenerate states)
        'test_fraction': 0.1,       # held-out test set (reported), then the final model is trained on everything
        'final': True, 'r_max': None,
    },
    'ir': {
        'model': 'production.pt', 'dipole': 'dipole.pt',
        'surface': 'production',    # or 'well': a polynomial fitted to the reference S0 energies in the well (low-energy
                                    # spectra; outputs ir_well.html etc. next to the production ones); or 'well9d':
                                    # the 9-D CCSD(T) well, no restraints (outputs ir_9d.html etc.)
        'model9d': 'well9d.npz', 'dipole9d': 'dipole9d.npz',   # the surfaces of surface = "well9d" (in models/)
        'well_order': 3, 'well_window_eV': 0.6,
        'well_source': 'refs',      # 'gs_grid': fit the well to data/gs_grid.npz (smooth ground-state grid) instead
        'zoom_broaden_cm': 3.0,     # broadening of the zoom and band-contour figures (IR3, IR4)
        'contour_align': 'centroid',   # IR4 right panel: band centre on the quantum fundamental; or 'shift'
        'save_every': 10,           # results/ir_*.npz: dipole at every record; x, E_tot, spread every this many (float32)
        'restraint_scale': 1.0,     # stiffness of the CH2 angle/dihedral restraints of a reduced model (x this); 9 = 3x
                                    # their frequencies: a nearly rigid CH2 that no longer mixes with the heavy-atom bands
        'temperatures': [500.0, 1500.0],
        'energies_kJmol': [],       # also microcanonical runs: this vibrational energy above the S0 minimum (e.g. 13)
        'rot_temperature': 300.0,   # rotation of the microcanonical runs (K)
        'trajectories': 6,          # per temperature, run in parallel (jobs)
        'equil_fs': 1000.0,         # Langevin at the temperature (vibration and rotation)
        'run_fs': 5000.0,           # constant energy, recorded: resolution ~ 1 / run time (5 ps -> ~7 cm-1)
        'dt': 0.2, 'every': 2,      # fs; record every 2 steps (0.4 fs: spectrum up to ~40000 cm-1)
        'jobs': 6, 'broaden_cm': 8.0, 'max_cm': 4000.0,
        'min_cm': 200.0,            # normalise and pick peaks above this (below: the rotational band of the tumbling molecule)
        'max_spread_eV': 0.25,      # flag trajectories whose ensemble spread on S0 exceeded this
        'reference': '{diabml}/data/reference/su2013_ch2oo_fig2B.csv',   # experimental spectrum drawn for comparison
        'reference_label': 'expt., Su et al., Science 340, 174 (2013)',
    },
    'track': {
        'box': {},                  # coordinate ranges to track in; empty = r_OO 1.2-1.5, a_COO 105-130, r_CO 1.15-1.40
        'seed': {},                 # coordinates of the starting point; empty = lowest S0 in the box
        'neighbours': 2,            # MORead starts per point: the tree parent + the nearest other tracked points
        'jump_eV': 0.2,             # flag a point whose S1..S(n-2) excitation energies jump more than this from its parent
        'drop_flagged': False,      # True: leave flagged points out (they are only reported by default)
        'jobs': 0,                  # 0: [compute] jobs
    },
    'vib': {                        # quantum vibrational levels on the well polynomial (diabml/workflow/vib_levels.py)
        'source': 'refs',           # 'refs': the run's reference data; 'gs_grid': data/gs_grid.npz (gs_grid stage)
        'order': 3, 'window_eV': 0.6,   # the well fit (as [ir] well_order / well_window_eV)
        'only_audit': [],           # fit only reference points with these audit codes (e.g. [5]: tracked); [] = all
        'points': 28,               # grid points per coordinate
        'ecut_eV': 1.2,             # grid spans the harmonic classically allowed region up to this energy
        'n_states': 16, 'dipole': 'dipole.pt',
        'check_orders': [2, 3, 4], 'check_windows_eV': [0.3, 0.6, 0.9],
    },
    'gs_grid': {                    # dense ground-state grid around the S0 minimum (diabml/workflow/gs_grid.py)
        'center': {},               # {} = minimum of the cubic well polynomial of the run's data
        'step': {'r_OO': 0.03, 'a_COO': 3.0, 'r_CO': 0.025},
        'half_points': 5,           # 2 * half_points + 1 values per coordinate (11^3 = 1331 points)
        'nroots': 1,                # CASSCF roots averaged (1 = state-specific ground state)
        'method': 'nevpt2',         # 'nevpt2': CASSCF(+orbital tracking) + SC-NEVPT2; 'ccsd_t': RHF-CCSD(T), T1 kept
        'basis': '',                # '' = the reference data's basis; e.g. 'aug-cc-pVDZ' for a basis-set check
        'delta': {},                # {run = "../32_tz", order = 2}: add (that grid - this grid), fitted, to this grid
        'extra': {},                # coordinates held fixed in the data to add, e.g. {a_HCO = {center, step, half_points}}
        'neighbours': 2,            # MORead starts per point (tree parent + nearest finished point)
        'jobs': 0,                  # 0: [compute] jobs
    },
    'shell': {                      # CCSD(T) shell beyond the well grid for the Delta model (diabml/workflow/shell.py)
        'box': {'r_OO': [1.15, 1.80], 'a_COO': [98.0, 140.0], 'r_CO': [1.12, 1.46], 'a_HCO': [102.0, 134.0]},
        'step': {'r_OO': 0.05, 'a_COO': 6.0, 'r_CO': 0.04, 'a_HCO': 4.0},
        'window_eV': [0.4, 1.8],    # keep candidates whose energy estimate lies here above the minimum
        'energy_model': '',         # diabatic network for the estimate (e.g. "../24_spec/models/production.pt")
        'n_points': 1200, 'batches': 4,   # farthest-point sampling, then split round-robin: each batch spans the shell
        'select': 'fps',            # 'fps': all batches by farthest-point sampling; 'gp': batch 1 so, then each batch
                                    # where a GP of Delta (CCSD(T) - network) fitted to the batches before is least sure
        'basis': '',                # '' = the gs_grid basis
        'jobs': 0,
        'benchmark': 'benchmark',   # the frozen surface shell_check compares with (models/surfaces/<name>.npz)
    },
    'well9d': {                     # the well in all nine internal coordinates, CCSD(T) (diabml/workflow/well9d.py)
        'center': {},               # {} = the 4-D well minimum (frozen benchmark, else gs_grid) with the C-H of the grid
        'fd_step': {'r': 0.01, 'a': 1.0, 'd': 2.0},   # finite-difference steps: bonds (A), angles, dihedrals (deg)
        'e_max_eV': 0.6,            # candidates: harmonic energy uniform in (0, e_max] (power e_power: E = e_max u^p)
        'e_power': 1.0,
        'd_max': 45.0,              # |dihedral| limit for candidates (deg)
        'n_pool': 20000,            # candidate pool before farthest-point sampling
        'n_points': 3000, 'batches': 6,   # FPS in energy-scaled normal coordinates, split round-robin into batches
        'select': 'fps',            # 'fps', or 'gp': batch 1 by FPS, each later one where a GP of the anharmonic part
                                    # (CCSD(T) - harmonic) of the batches before is least sure
        'gp_pool': 6000,            # candidates (FPS-thinned) the GP scores per batch
        'basis': '',                # '' = the gs_grid basis
        'jobs': 0,
        'seed': 0,
        'fit_orders': [3, 4, 5],    # polynomial orders tried; the one with the lowest held-out (by batch) error is kept
        'fit_window_eV': 0.8,       # fit points within this energy of the lowest one
        'fit_weight_eV': 0.0,       # > 0: weight the fit by E0 / (E0 + E) with E0 = this (Braams-Bowman); 0: unweighted
        'fit_low_eV': 0.8,          # also report the held-out error of the points within this energy (the spectra's region)
        'extend_points': 400,       # well9d_extend: new CCSD(T) points, chosen from the rpmd9d bead samples and a
        'extend_bead_fraction': 0.5,  # harmonic sample (this share from the beads), spread from the computed ones
        'extend_e_min_eV': 0.6,     # candidates at least this high (bead geometries outside the fitted box always count)
        'extend_e_max_eV': 2.0,     # ... and at most this high
        'extend_e_power': 0.5,      # harmonic sample energies E = e_max u^power: < 1 puts more of them near the top
        'extend_pool': 20000,       # candidates kept from each source
        'extend_batches': 2,        # the new points become this many batches (held-out error by batch)
        'extend_tz_points': 50,     # of them also in tz_basis, added to data/well9d_tz.npz (the 9-D correction)
        'extend_refit': True,       # refit at the end (the old surface is kept as models/well9d_pre_extend.npz)
        'extend_fit_window_eV': 1.5,  # the refit's window
        'apply_delta': True,        # add [gs_grid.delta] (e.g. aug-cc-pVTZ - aug-cc-pVDZ) on the 4-D projection
        'benchmark': 'benchmark',   # the frozen 4-D surface to compare with (models/surfaces/<name>.npz)
        'tz_basis': 'aug-cc-pVTZ',  # well9d_tz: the larger basis, at tz_points of the computed points within
        'tz_points': 200,           # tz_e_max_eV, spread by farthest-point sampling
        'tz_e_max_eV': 0.6,
        'tz_orders': [1, 2, 3],     # orders tried for the 9-D correction (held-out error picks one)
        'tz_jobs': 0,
        'vpt2_step': 0.02,          # well9d_vpt2: finite-difference step for the force constants (dimensionless)
        'vpt2_max_gap': 200.0,      # Fermi resonances: |w_b + w_c - w_a| at most this (cm-1) ...
        'vpt2_martin': 1.0,         # ... and coupling^4 / gap^3 at least this (cm-1)
        'dipole_points': 500,       # well9d_dipole: finite-field CCSD(T) dipoles at this many computed points within
        'dipole_e_max_eV': 0.8,     # dipole_e_max_eV, spread by farthest-point sampling (6 runs each, 4 if planar)
        'dipole_field_au': 0.001,
        'dipole_basis': '',         # '' = the 9-D well's basis
        'dipole_orders': [1, 2, 3], # polynomial orders of the dipole surface's coefficients (held-out error picks)
        'dipole_jobs': 0,
        'vci_ecut': 7000.0,         # well9d_vci: basis = modes below 2500 cm-1 to this harmonic excitation energy (cm-1)
        'vci_ch_quanta': 3,         # ... times the two C-H stretches to this many quanta (product basis; 3 -> 4
                                    # changes the CH2OO fundamentals by < 1.5 cm-1)
        'vci_ecut_check': 6000.0,   # a smaller basis for the convergence report (0: none)
        'vci_ch_quanta_check': 3,
        'vci_nmax': 8,              # at most this many quanta in any one mode
        'vci_nmode': 3,             # n-mode representation of the potential (3; 4 adds 4-mode terms to vci_n4max quanta)
        'vci_n4max': 0,
        'vci_extra': 6,             # Gauss-Hermite points per mode beyond the basis size
        'vci_guard_cm': 12000.0,    # grid points this far up (harmonic) where the fit falls below half: harmonic value
        'vci_states_cm': 4500.0,    # levels computed to about this far above the zero-point level (hot populations)
        'vci_max_states': 1500,
        'vci_dipole_nmode': 2,      # n-mode representation of the dipole
        'vci_temperature': 300.0,   # absorption spectrum temperature (K)
        'vci_emission_kJmol': 13.0, # emission: vibrational energy above the zero-point level (kJ/mol), levels
                                    # populated at the vibrational temperature with that mean energy
        'vci_broaden_cm': 12.0,     # Gaussian FWHM of the spectra (cm-1)
        'band_T_rot': 300.0,        # well9d_bands: rotational temperature (K)
        'band_fwhm_cm': 1.0,        # instrument function, Gaussian FWHM (cm-1)
        'band_ground': 'experiment',  # ground-level rotational constants: "experiment" (Chang et al.) or "computed"
        'band_fraction': 0.98,      # rotationally resolve the strongest bands carrying this share of 780-1560 cm-1
        'band_max': 150,            # ... at most this many
        'iso_vci': ['CD2OO', 'CH2(18O)(18O)'],   # well9d_isotopes: species that also get VCI fundamentals
        'iso_ecut': 6000.0,         # ... with this basis cutoff (cm-1; C-H/C-D quanta as vci_ch_quanta)
    },
    'rpmd': {                       # thermostatted ring-polymer MD on the 9-D surface (diabml/workflow/rpmd9.py)
        'beads': [1, 16, 32],       # P = 1: classical MD with the same protocol (the control)
        'temperature': 300.0,       # K
        'trajectories': 64,         # per bead number
        'batch': 16,                # trajectories per process (one batched surface call per step)
        'jobs': 4,                  # processes in parallel
        'torch_threads': 1,
        'equil_fs': 2000.0,         # path-integral MD (PILE-L, every mode thermostatted) before recording
        'centroid_tau_fs': 100.0,   # centroid thermostat time constant during equilibration
        'run_fs': 10000.0,          # TRPMD, recorded (resolution ~ 1.44 / run time: 10 ps -> 4.8 cm-1)
        'dt': 0.25,                 # fs
        'every': 4,                 # record the bead-averaged dipole every 4 steps (1 fs)
        'lam': 0.5,                 # TRPMD internal-mode friction gamma_k = 2 lam omega_k (0: RPMD)
        'lam_scan': [],             # further lam values run at the largest bead number, e.g. [0.0, 0.25, 1.0]
        'bootstrap': 20,            # resamples for the band-centre error bars
        'progress_minutes': 5.0,    # log progress and the expected finish time this often
        'check_points': 40,         # rpmd_check: CCSD(T) at this many bead geometries outside the fitted range ...
        'check_controls': 10,       # ... and this many inside (they fix the energy offset)
        'check_beads': 0,           # the bead number whose sample is checked (0: the largest run)
        'check_jobs': 0,            # ORCA runs in parallel (0: [well9d] jobs)
        'broaden_cm': 0.0,
    },
    'uv_fc_check': {                # bright-state gap at FC at higher levels than the data (diabml/workflow/uv_fc_check.py)
        'n_points': 20,             # geometries from data/uv_ensemble.npz: nearest the S0 minimum, then farthest-point
        'inside_only': True,        # only samples inside the data's coordinate box
        'active_spaces': [[8, 6], [12, 10]],   # x bases; the data's own level is added as the control
        'bases': ['cc-pVDZ', 'aug-cc-pVTZ'],
        'nroots': 4,                # SA roots (A')
        'guess': 'mp2no',           # start of spaces larger than the control: 'mp2no' (RI-MP2 natural orbitals) or '' (ORCA default)
        'keywords': '',             # appended to the CASSCF '!' line, e.g. RI: 'RIJCOSX def2/J aug-cc-pVTZ/C'
        'eom': True,                # EOM-CCSD check (RHF, no symmetry) at the first eom_points points
        'eom_basis': 'aug-cc-pVTZ',
        'eom_points': 3,
        'eom_nroots': 6,
        'eom_keywords': '',
        'mrci': False,              # MRCI+Q check of the reference method (SA-CASSCF in the data's space, then MRCI)
        'mrci_basis': 'cc-pVTZ',
        'mrci_points': 5,           # at the first mrci_points points
        'mrci_space': [],           # [nel, norb]; empty: the data's active space
        'mrci_keywords': '',
        'jobs': 0,                  # 0: [compute] jobs
        'maxcore': 3000,            # MB per ORCA process
        'timeout_s': 14400,
    },
    'uv_band9': {                   # ab initio band at 9-D vs skeletal-only Wigner geometries (diabml/workflow/uv_band9.py)
        'well_model': '../31_cc4d/models/well9d.npz',   # 9-D CCSD(T) PolyWell (relative to the run folder)
        'n_points': 600,            # full-dimensional Wigner samples
        'n_control': 300,           # the first n_control of them with only the skeletal modes (r_OO, a_COO, r_CO) kept
        'basis': 'cc-pVDZ',
        'active_space': [],         # [nel, norb]; empty: the data's
        'nroots': 6,                # no symmetry: A'-like and A''-like roots together
        'temperature_K': 0.0,
        'broadening_eV': 0.08,      # Gaussian sd per root (fewer samples than uv_spectrum)
        'seed': 0,
        'keywords': '',
        'jobs': 0,                  # 0: [compute] jobs
        'maxcore': 3000,
        'timeout_s': 7200,
    },
    'uv_ch2_force': {               # ab initio CH2 forces along FSSH trajectories vs the restraints (diabml/workflow/uv_ch2_force.py)
        'wavelength_nm': 388.86,    # trajectories from data/fssh.jsonl at this wavelength
        'n_traj': 8,                # dissociated trajectories, spread over their dissociation times
        'times_fs': [0.0, 10.0, 20.0, 30.0, 40.0, 60.0, 80.0, 100.0],
        'r_max': 3.0,               # skip frames with r_OO beyond this (Angstrom)
        'h_bond': 0.01,             # finite-difference steps: Angstrom
        'h_angle': 1.0,             # degrees (H-C-O angles)
        'h_oop': 5.0,               # degrees (CH2 twist and wag; curvature only)
        'out_of_plane': True,
        'nroots_oop': 6,            # no-symmetry runs for the out-of-plane curvature: A' and A'' roots
        'level': 'qd',              # qd | sc (NEVPT2 energies used)
        'basis': '',                # empty: the data's
        'active_space': [],         # [nel, norb]; empty: the data's
        'keywords': '',
        'jobs': 0,                  # 0: [compute] jobs
        'maxcore': 3000,
        'timeout_s': 7200,
    },
    'uv_twist': {                   # ab initio CH2 twist / wag curvature per A' state (diabml/workflow/uv_twist.py)
        'grid_r_OO': [1.30, 1.36, 1.45, 1.55, 1.70, 1.85, 2.00, 2.20, 2.45, 2.75, 3.10, 3.60],
        'grid_a_COO': [105.0, 117.7, 130.0],
        'grid_r_CO': [1.22, 1.28, 1.36],
        'n_traj': 6,                # frames along this many dissociating trajectories of the run (0: grid only)
        'wavelength_nm': 388.86,
        'times_fs': [0.0, 10.0, 20.0, 30.0, 45.0, 60.0, 80.0, 100.0],
        'r_max': 3.6,
        'h_oop': 5.0,               # degrees; runs at h_oop x oop_steps
        'oop_steps': [1, 2],
        'nroots_oop': 6,            # no-symmetry roots: the A' states and the lowest A'' states
        'level': 'qd',
        'basis': '',
        'active_space': [],
        'keywords': '',
        'jobs': 0,
        'maxcore': 3000,
        'timeout_s': 7200,
    },
    'method_cut': {                 # CCSD(T) and FIC-NEVPT2 along r(O-O) cuts of a gs_grid (diabml/workflow/method_cut.py)
        'a_COO': 117.7,             # nearest grid value is used
        'r_CO': [1.244, 1.269, 1.294],
        'methods': ['ccsd_t', 'fic_nevpt2'],   # also 'qd_nevpt2': SA-CASSCF + QD-NEVPT2 (S0 with state mixing)
        'qd_nroots': 3,             # states in the QD-NEVPT2 average
        'jobs': 0,                  # 0: [compute] jobs
    },
    'fill': {
        'box': [],                  # [[fill.box]] lists of grid values per coordinate; empty = the inner-wall default
        'min_distance': 0.4,        # grid steps ([active.length_scales]) from the data and from each other
        'committee': True,          # train the committee first (error before training, T9 / A2)
        'max_S0_eV': None,          # skip candidates whose committee S0 is higher (None: keep all)
        'max_points': 400,
    },
    'compute': {
        'engine': 'pyscf',          # active-learning compute stage: 'pyscf' or 'orca' (see diabml/workflow/orca_compute.py)
        'orca': '',                 # ORCA folder (else [audit] orca, else ORCA_PATH)
        'jobs': 6, 'neighbours': 2, 'scratch': True, 'maxcore': 2000, 'timeout_s': 3600,
    },
    'repair': {
        'extras_tol_mEh': 1.0,      # repaired points closer than this to our solution keep their PySCF charges etc.
        'keep_unverified': True,    # keep points ORCA could not check ('orca higher', 'failed') in the repaired set
    },
    'production': {
        'members': 5, 'test_fraction': 0.1, 'final': True,
        'coupling_weight': 0.1, 'charge_weight': 1.0,
        'low_energy_weight': 0.0,   # training weight 1 + this * exp(-(S0 - min)/weight_width_eV): spectroscopy (e.g. 10)
        'weight_width_eV': 0.3,
        'max_S0_eV': 1.0,                               # dynamics region: S0 at most this far above CH2O + O(1D)
        'corner': {'r_OO': [0.0, 2.0], 'a_COO': [0.0, 70.0]},   # compressed low-angle corner, reported separately
    },
}

_COMMON_TRAIN = '''
[frame]
zeta_env = 1.0                 # overlap envelope exponent (1/bohr): how fast learned corrections die off with r_OO
r_ref = 1.35                   # envelope = 1 at this O-O distance (Angstrom)
feature_zetas = [0.6, 1.0, 1.6]
ion_wall_r_eq = 1.35           # Born-Mayer wall on the ion pair, balanced against the Coulomb pull at this r_OO (Angstrom)
ion_wall_rho = 0.3             # its range (Angstrom)
covalent_wall = [2000.0, 0.1]  # A (eV), rho (Angstrom) for the other structures: ~0.01 eV at 1.2 Angstrom, steep below

[train]
models = ["framed", "cdnn"]    # framed = ChannelFrame + small networks; cdnn = plain CDNN (Shu et al. 2025)
exclude_flagged = true         # skip unconverged points and points whose active space changed character
hidden_framed = [128, 64]
hidden_cdnn = [128, 64]
coupling_init = 0.1            # eV; framed couplings must not start at exactly 0 (their energy gradient vanishes there)
lr_framed = 2e-3
lr_cdnn = 1e-3
alpha2 = 1e-6                  # L2 weight penalty (eq. 5 of the CDNN paper)
epochs = {epochs}
restarts = {restarts}
seeds = {seeds}

[train.random_split]           # interpolation test: random train / validation / test split of all usable points
enabled = true
train_fraction = 0.75
val_fraction = 0.125

[train.extrapolation]          # train only on r_OO <= r_train_max, test beyond it
enabled = true
r_train_max = 2.3

[train.learning_curve]         # test error vs number of training points (fixed test set)
enabled = true
n_train = {n_train}
test_fraction = 0.2

[train.restraint]              # diabatic restraint: each state's zwitterion weight follows its CASSCF terminal-O charge
enabled = {restraint}
weights = [0.0, 0.1, 1.0, 10.0]
states = "all"                 # all: S0-S3 | ground: S0 only
q_ref = "auto"                 # charge of a pure zwitterion: "auto" = four-state charge sum at short range, or a number (e)
min_gap_eV = 0.1               # apply only where neighbouring states are this far apart (eigenvector derivatives blow up at degeneracies)

[train.coupling_fit]           # fit the ab initio couplings along r_OO (needs [nacs] points = "all"): makes the matrix diabatic along r
enabled = {coupfit}
weights = [0.0, 0.1, 1.0]
charge_weight = 1.0            # charge restraint applied together with the coupling fit
min_gap_eV = 0.1
cap = 5.0                      # 1/Angstrom: larger couplings (narrow avoided crossings) are left to the energies
'''

_NACS = '''
[nacs]                         # ab initio derivative couplings along r_OO at the equilibrium cut: tests how diabatic the matrix is
enabled = {nacs}
points = "{points}"                 # cut: the equilibrium-angle cut only (a test) | all: every grid point (needed to fit couplings)
pairs = [[0, 1], [1, 2], [2, 3]]
r_max = 4.0                    # skip larger O-O distances (couplings vanish; O(1D) components are degenerate)
energy_tolerance_eV = 0.01     # discard a geometry whose state energies differ from the reference data by more than this
'''

TEMPLATES = {
    'quick': '''# Smoke test: shipped SA4-CASSCF(8,6)/6-31G* data, short training. Takes a few minutes.
[run]
name = "quick"
description = "Smoke test of the workflow on the shipped CASSCF data"
threads = 8

[refs]
source = "file"
file = "{diabml}/data/ch2oo_casscf.npz"

[ladder]
compute = false
use = "experiment"
''' + _NACS.format(nacs='false', points='cut') + _COMMON_TRAIN.format(epochs=400, restarts=1, seeds='[0]', n_train='[20, 60]', restraint='true', coupfit='false'),

    'baseline': '''# Baseline: the shipped SA4-CASSCF(8,6)/6-31G* data with the talk's training settings.
[run]
name = "baseline"
description = "Shipped CASSCF data; reproduces the CH2OO results in the talk"
threads = 8

[refs]
source = "file"
file = "{diabml}/data/ch2oo_casscf.npz"

[ladder]
compute = false
use = "experiment"
''' + _NACS.format(nacs='true', points='all') + _COMMON_TRAIN.format(epochs=6000, restarts=2, seeds='[0, 1, 2]', n_train='[20, 40, 60, 90]', restraint='true', coupfit='true'),

    'nevpt2_2d': '''# Step 1: dynamic correlation. SA4-CASSCF(8,6) + SC-NEVPT2 with cc-pVDZ on the planar 2D grid (120 points).
[run]
name = "nevpt2_2d"
description = "SA4-CASSCF(8,6)/cc-pVDZ + SC-NEVPT2, planar (r_OO, angle COO)"
threads = 8                    # PySCF and PyTorch threads; use the number of performance cores

[refs]
source = "compute"
basis = "cc-pvdz"
ncas = 6                       # active space: C-O-O pi (3), O-O sigma/sigma*, terminal-O in-plane lone pair
nelecas = 8
nroots = 4                     # singlet A' states averaged with equal weights
spin = "singlet"
dynamic = "nevpt2"             # none | nevpt2 (state-specific SC-NEVPT2 on the SA-CASSCF orbitals)
energy = "nevpt2"              # which energies the models learn
max_cycle = 100

[refs.grid]                    # one list per coordinate; a single value holds that coordinate fixed
r_OO = [1.20, 1.275, 1.35, 1.425, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00, 2.15, 2.30, 2.50, 2.75, 3.00, 3.50, 4.00, 5.00, 6.50, 8.00]
a_COO = [65.0, 85.0, 100.0, 117.7, 135.0, 155.0]
r_CO = [1.272]

[ladder]
compute = true                 # delta-CCSD(T) IE(CH2O) and EA(O); about 10-30 min
basis = "aug-cc-pvtz"
use = "experiment"             # experiment | computed: which ion-pair asymptote the frame uses
''' + _NACS.format(nacs='true', points='all') + _COMMON_TRAIN.format(epochs=6000, restarts=2, seeds='[0, 1, 2]', n_train='[20, 40, 60, 90]', restraint='false', coupfit='false'),

    'cas_3d': '''# Step 2: add the C-O1 stretch. The zwitterion (H2C=O+ -O-) and biradical (H2C*-O-O*) structures prefer
# different C-O lengths, so r_CO is the next coordinate that changes state character. 20 x 6 x 4 = 480 points.
[run]
name = "cas_3d"
description = "SA4-CASSCF(8,6)/cc-pVDZ + SC-NEVPT2, planar (r_OO, angle COO, r_CO)"
threads = 8

[refs]
source = "compute"
basis = "cc-pvdz"
ncas = 6
nelecas = 8
nroots = 4
spin = "singlet"
dynamic = "nevpt2"
energy = "nevpt2"
max_cycle = 100

[refs.grid]
r_OO = [1.20, 1.275, 1.35, 1.425, 1.50, 1.60, 1.70, 1.80, 1.90, 2.00, 2.15, 2.30, 2.50, 2.75, 3.00, 3.50, 4.00, 5.00, 6.50, 8.00]
a_COO = [65.0, 85.0, 100.0, 117.7, 135.0, 155.0]
r_CO = [1.20, 1.272, 1.35, 1.45]

[ladder]
compute = false
use = "experiment"
''' + _NACS.format(nacs='true', points='cut') + _COMMON_TRAIN.format(epochs=6000, restarts=2, seeds='[0, 1, 2]', n_train='[40, 80, 160, 320]', restraint='false', coupfit='false'),

    'restraint': '''# Step 3: diabatic restraint. Reuse the references of an earlier run and tie the zwitterion structure's
# weight in the ground state to the computed terminal-O charge.
[run]
name = "restraint"
description = "Framed model with a charge-based diabatic restraint on the ionic structure"
threads = 8

[refs]
source = "file"
file = "../02_nevpt2_2d/data/refs.npz"  # relative to this run folder: the step-2 references

[ladder]
compute = false
use = "experiment"
''' + _NACS.format(nacs='false', points='cut') + _COMMON_TRAIN.format(epochs=6000, restarts=2, seeds='[0, 1, 2]', n_train='[20, 40, 60, 90]', restraint='true', coupfit='true'),
    'active': '''# One active-learning round: add reference points where a committee of models disagrees, then retrain.
# Make the next round with a new folder whose refs.file points at this folder's data/refs.npz.
[run]
name = "active"
description = "Active-learning round: new NEVPT2 points where the committee disagrees"
threads = 6

[refs]
source = "file"
file = "../03_cas_3d/data/refs.npz"   # the data to extend (its folder also supplies couplings and orbitals)

[ladder]
compute = false
use = "experiment"

[active]
enabled = true
committee = 5                  # framed models with different seeds, each on a 90 % bootstrap sample
bootstrap = 0.9
epochs = 4000
n_candidates = 20000           # random geometries inside the bounds where the committee is evaluated
r_max = 3.0                    # Angstrom: largest r_OO to propose (beyond it the frame fixes the surface)
states = [0, 1, 2, 3]
state_weights = [1.0, 1.0, 0.5, 0.5]   # S2 and S3 count half: their NEVPT2 is least smooth near crossings
max_S0_eV = 3.0                # skip candidates whose committee S0 is higher (eV above CH2O + O(1D)): not reached in dynamics
n_new = 60                     # geometries per round
min_distance = 1.0             # in units of length_scales, from existing points and from each other
nacs = true                    # also compute couplings along r_OO at the new points (r_OO <= [nacs] r_max)

[active.bounds]                # defaults: the range of the usable data (r_OO capped at r_max)
r_OO = [1.2, 3.0]

[active.length_scales]         # what counts as "one grid step" in each coordinate
r_OO = 0.1
a_COO = 10.0
r_CO = 0.05

# leave out the compressed dioxirane-like corner, where SA-CASSCF has more than one solution; delete to include it
[[active.exclude]]
r_OO = [1.2, 1.5]
a_COO = [65.0, 85.0]
''' + _NACS.format(nacs='false', points='cut') + _COMMON_TRAIN.format(epochs=6000, restarts=2, seeds='[0, 1, 2]', n_train='[90]', restraint='false', coupfit='true')
      .replace('models = ["framed", "cdnn"]', 'models = ["framed"]')
      .replace('[train.extrapolation]          # train only on r_OO <= r_train_max, test beyond it\nenabled = true',
               '[train.extrapolation]          # train only on r_OO <= r_train_max, test beyond it\nenabled = false')
      .replace('[train.learning_curve]         # test error vs number of training points (fixed test set)\nenabled = true',
               '[train.learning_curve]         # test error vs number of training points (fixed test set)\nenabled = false')
      .replace('weights = [0.0, 0.1, 1.0]\ncharge_weight', 'weights = [0.1]\ncharge_weight'),
}

def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load(run_dir) -> dict:
    run_dir = Path(run_dir)
    with open(run_dir / 'config.toml', 'rb') as fh:
        user = tomllib.load(fh)
    cfg = _merge(DEFAULTS, user)
    if 'grid' in user.get('refs', {}):            # a grid in the file replaces the default grid entirely
        cfg['refs']['grid'] = user['refs']['grid']
    return cfg


def resolve(path_str, run_dir) -> Path:
    s = str(path_str).replace('{diabml}', str(PACKAGE_ROOT))
    p = Path(s).expanduser()
    return p if p.is_absolute() else (Path(run_dir) / p).resolve()


TEMPLATES['explore'] = (TEMPLATES['active']
    .replace('# One active-learning round: add reference points where a committee of models disagrees, then retrain.',
             '# One round of active learning from dynamics: watched trajectories on the committee average stop where the\n'
             '# surface becomes uncertain; those geometries are computed, merged, and the model retrained.')
    .replace('name = "active"', 'name = "explore"')
    .replace('description = "Active-learning round: new NEVPT2 points where the committee disagrees"',
             'description = "Active learning from dynamics: new NEVPT2 points where trajectories found the surface uncertain"')
    .replace('\n[nacs]', '''
[explore]
enabled = true
r_oo = [1.35, 1.6, 1.9]          # starting O-O distances (Angstrom); every start runs at every temperature
temperatures = [1000.0, 1500.0, 2000.0]
seeds = 1                        # trajectories per (r_oo, temperature)
steps = 3000                     # x dt
dt = 0.1                         # fs
state = 0                        # adiabatic state the trajectories run on
spread_eV = 0.25                 # stop: ensemble members disagree this much on the active state (typical in the data: < 0.2)
data_distance = 1.5              # stop: this many grid steps ([active.length_scales]) from every reference point
jump_meV = 5.0                   # stop: total energy changes this much in one step
force_max = 25.0                 # stop: a force above this (eV/Angstrom)
lookahead_fs = 5.0               # after a stop signal, run this much longer to see where it was heading
gap_eV = 0.25                    # log a nonadiabatic region below this gap to a neighbouring state
massey = 0.1                     # ... or Massey parameter hbar|d.v|/dE above this
max_new = 40                     # new reference geometries per round
train_after = false              # all: skip the train and figures stages (the next round trains its own committee)

[nacs]''', 1))

_COMPUTE_ORCA = """
[compute]
engine = "orca"                  # new points with ORCA: lowest SA-CASSCF solution of scratch + neighbour orbitals
neighbours = 2                   # MORead attempts from the nearest points' converged orbitals (orca_orbitals.json)
jobs = 6                         # ORCA runs in parallel (ORCA from ORCA_PATH, or set orca = "/path/to/orca_folder")
"""
TEMPLATES['active'] += _COMPUTE_ORCA
TEMPLATES['explore'] += _COMPUTE_ORCA


# Step 6 of the UV plan: an active-learning round aimed at the Franck-Condon region and the B-state well, where the
# UV band is made. Same machinery as "active"; only the window, the state weights and the energy cap differ.
TEMPLATES['uv_active'] = (TEMPLATES['active']
    .replace('# One active-learning round: add reference points where a committee of models disagrees, then retrain.',
             '# UV active-learning round (plan step 6): new points where the committee disagrees on the excited states\n'
             '# over the Franck-Condon region of the B (pi pi*) state and its well. state_weights are set from\n'
             '# results/uv_states.json of the energy run by diabml.workflow.uv_parallel (1.0 on the bright state).')
    .replace('name = "active"', 'name = "uv_active"')
    .replace('description = "Active-learning round: new NEVPT2 points where the committee disagrees"',
             'description = "UV active-learning round: excited states over the Franck-Condon region"')
    .replace('state_weights = [1.0, 1.0, 0.5, 0.5]   # S2 and S3 count half: their NEVPT2 is least smooth near crossings',
             'state_weights = [0.25, 1.0, 0.5, 0.5]  # bright state 1.0 (rewritten by uv_parallel), S0 a quarter: the well is done')
    .replace('max_S0_eV = 3.0                # skip candidates whose committee S0 is higher (eV above CH2O + O(1D)): not reached in dynamics',
             'max_S0_eV = 1.0                # S0 at most 1 eV above CH2O + O(1D) (2-3 eV above the minimum): the v = 0 zone with margin')
    .replace('[active.bounds]                # defaults: the range of the usable data (r_OO capped at r_max)\nr_OO = [1.2, 3.0]',
             '[active.bounds]                # the Franck-Condon zone and the B-state well (coordinates not in the data are ignored)\n'
             'r_OO = [1.22, 2.3]\na_COO = [100.0, 135.0]\nr_CO = [1.20, 1.36]\na_HCO = [112.0, 128.0]'))
