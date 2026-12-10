#!/usr/bin/env python3
"""
Tests for ir_md_spectrum.py

Covers pure-Python utility functions (no PSI4 or real model files needed) and
lightweight component integration tests with synthetic data.

Run:
    python3 -m pytest test_ir_md_spectrum.py -v
    python3 test_ir_md_spectrum.py
"""

import csv
import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

REPO_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'modules'))

from ir_md_spectrum import (
    _hill_formula,
    _unicode_subscripts,
    identify_molecule,
    save_trajectory_xyz,
    save_spectrum_csv,
    compute_ir_spectrum,
    _parse_monitor_bonds,
    PESFamilyDriver,
    DeltaMLPESDriver,
    EnergyDeltaDriver,
    train_dipole_surface,
    predict_trajectory_dipoles,
    HARTREE_TO_KCAL,
)


# ─────────────────────────────────────────────────────────────────────────────
# Shared test fixtures
# ─────────────────────────────────────────────────────────────────────────────

class _MockBaseDriver:
    """Constant-energy, zero-force driver stub — no model files needed."""
    symbols = ['C', 'H', 'H', 'O', 'O']
    n_atoms = 5
    masses = np.array([12.011, 1.008, 1.008, 15.999, 15.999])
    _has_analytic = False
    _base_energy = -189.5  # Ha

    def energy(self, coords):
        return self._base_energy

    def forces(self, coords, delta=None):
        return np.zeros((self.n_atoms, 3))

    def predict(self, symbols, coords):
        return self.energy(coords)


# ─────────────────────────────────────────────────────────────────────────────
# _hill_formula
# ─────────────────────────────────────────────────────────────────────────────

class TestHillFormula(unittest.TestCase):
    def test_water(self):
        self.assertEqual(_hill_formula(['H', 'O', 'H']), 'H2O')

    def test_ch2oo(self):
        self.assertEqual(_hill_formula(['C', 'H', 'H', 'O', 'O']), 'CH2O2')

    def test_methane(self):
        self.assertEqual(_hill_formula(['C', 'H', 'H', 'H', 'H']), 'CH4')

    def test_co2(self):
        self.assertEqual(_hill_formula(['C', 'O', 'O']), 'CO2')

    def test_single_carbon(self):
        self.assertEqual(_hill_formula(['C']), 'C')

    def test_no_carbon_alphabetical(self):
        self.assertEqual(_hill_formula(['O', 'N', 'O']), 'NO2')

    def test_ozone(self):
        self.assertEqual(_hill_formula(['O', 'O', 'O']), 'O3')

    def test_mvko_c4h6o2(self):
        symbols = ['C'] * 4 + ['H'] * 6 + ['O'] * 2
        self.assertEqual(_hill_formula(symbols), 'C4H6O2')

    def test_c_before_h_before_rest(self):
        # Verify Hill ordering: C first, H second, then alphabetical
        formula = _hill_formula(['N', 'H', 'H', 'H', 'C'])
        self.assertTrue(formula.startswith('C'))
        self.assertIn('H', formula)


# ─────────────────────────────────────────────────────────────────────────────
# _unicode_subscripts
# ─────────────────────────────────────────────────────────────────────────────

class TestUnicodeSubscripts(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(_unicode_subscripts('CH2O2'), 'CH₂O₂')

    def test_no_numbers(self):
        self.assertEqual(_unicode_subscripts('CO'), 'CO')

    def test_double_digit(self):
        self.assertEqual(_unicode_subscripts('C10H16'), 'C₁₀H₁₆')

    def test_single_digit_every_element(self):
        self.assertEqual(_unicode_subscripts('H2O'), 'H₂O')

    def test_all_digits_converted(self):
        result = _unicode_subscripts('C0H1O2N3')
        for digit, subscript in zip('0123', '₀₁₂₃'):
            self.assertNotIn(digit, result)
            self.assertIn(subscript, result)


# ─────────────────────────────────────────────────────────────────────────────
# identify_molecule
# ─────────────────────────────────────────────────────────────────────────────

class TestIdentifyMolecule(unittest.TestCase):
    def test_ch2oo_known(self):
        info = identify_molecule(['C', 'H', 'H', 'O', 'O'])
        self.assertEqual(info['hill'], 'CH2O2')
        self.assertIn('Criegee', info['name'])
        self.assertEqual(info['n_atoms'], 5)
        self.assertIn('₂', info['unicode'])

    def test_water(self):
        info = identify_molecule(['H', 'O', 'H'])
        self.assertEqual(info['hill'], 'H2O')
        self.assertIn('water', info['name'].lower())
        self.assertIn('–', info['label'])  # known molecule gets name appended

    def test_mvko(self):
        symbols = ['C'] * 4 + ['H'] * 6 + ['O'] * 2
        info = identify_molecule(symbols)
        self.assertEqual(info['hill'], 'C4H6O2')
        self.assertIn('MVKO', info['name'])

    def test_unknown_molecule_label_is_unicode(self):
        # CF4 is not in _MOLECULE_NAMES
        info = identify_molecule(['C', 'F', 'F', 'F', 'F'])
        self.assertEqual(info['name'], info['hill'])
        self.assertEqual(info['label'], info['unicode'])

    def test_n_atoms_correct(self):
        symbols = ['C', 'H', 'H', 'O', 'O']
        info = identify_molecule(symbols)
        self.assertEqual(info['n_atoms'], len(symbols))

    def test_optional_coords_ignored(self):
        # coords kwarg should not change the output
        coords = np.zeros((5, 3))
        info_with = identify_molecule(['C', 'H', 'H', 'O', 'O'], coords)
        info_without = identify_molecule(['C', 'H', 'H', 'O', 'O'])
        self.assertEqual(info_with['hill'], info_without['hill'])


# ─────────────────────────────────────────────────────────────────────────────
# save_trajectory_xyz
# ─────────────────────────────────────────────────────────────────────────────

class TestSaveTrajectoryXyz(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        rng = np.random.default_rng(0)
        self.symbols = ['C', 'H', 'H', 'O', 'O']
        n_frames, n_atoms = 3, 5
        self.coords = rng.standard_normal((n_frames, n_atoms, 3))
        self.times = np.array([0.0, 0.5, 1.0])
        self.energies = np.array([-189.5, -189.4, -189.3])

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _path(self, name='traj.xyz'):
        return str(Path(self.tmpdir) / name)

    def test_file_created(self):
        with redirect_stdout(io.StringIO()):
            save_trajectory_xyz(self.coords, self.symbols, self.times,
                                self.energies, self._path())
        self.assertTrue(Path(self._path()).exists())

    def test_line_count(self):
        # Each frame: 1 atom-count line + 1 comment line + n_atoms coord lines
        with redirect_stdout(io.StringIO()):
            save_trajectory_xyz(self.coords, self.symbols, self.times,
                                self.energies, self._path())
        with open(self._path()) as f:
            lines = f.readlines()
        n_atoms = len(self.symbols)
        n_frames = len(self.coords)
        self.assertEqual(len(lines), n_frames * (n_atoms + 2))

    def test_first_line_is_atom_count(self):
        with redirect_stdout(io.StringIO()):
            save_trajectory_xyz(self.coords, self.symbols, self.times,
                                self.energies, self._path())
        with open(self._path()) as f:
            first = f.readline().strip()
        self.assertEqual(int(first), len(self.symbols))

    def test_comment_line_contains_energy(self):
        with redirect_stdout(io.StringIO()):
            save_trajectory_xyz(self.coords, self.symbols, self.times,
                                self.energies, self._path())
        with open(self._path()) as f:
            lines = f.readlines()
        comment = lines[1]  # second line of first frame
        self.assertIn('energy=', comment)
        self.assertIn('Ha', comment)

    def test_mol_info_label_in_comment(self):
        from ir_md_spectrum import identify_molecule
        mol = identify_molecule(self.symbols)
        with redirect_stdout(io.StringIO()):
            save_trajectory_xyz(self.coords, self.symbols, self.times,
                                self.energies, self._path(), mol_info=mol)
        with open(self._path()) as f:
            lines = f.readlines()
        self.assertIn(mol['hill'], lines[1])

    def test_coord_values_written(self):
        with redirect_stdout(io.StringIO()):
            save_trajectory_xyz(self.coords, self.symbols, self.times,
                                self.energies, self._path())
        with open(self._path()) as f:
            lines = f.readlines()
        # First coord line of first frame (line index 2)
        parts = lines[2].split()
        self.assertEqual(parts[0], self.symbols[0])
        np.testing.assert_allclose(
            [float(parts[1]), float(parts[2]), float(parts[3])],
            self.coords[0, 0], rtol=1e-6,
        )


# ─────────────────────────────────────────────────────────────────────────────
# save_spectrum_csv
# ─────────────────────────────────────────────────────────────────────────────

class TestSaveSpectrumCsv(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        rng = np.random.default_rng(1)
        self.freqs = np.linspace(100.0, 4000.0, 200)
        self.intens = rng.random(200)
        self.intens /= self.intens.max()
        self.meta = {
            'molecule': 'CH2O2', 'temperature': 300,
            'n_steps': 10000, 'dt_eff_fs': 0.5, 'date': '2026-05-11',
        }

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _csv_path(self):
        return str(Path(self.tmpdir) / 'spectrum.csv')

    def test_file_created(self):
        with redirect_stdout(io.StringIO()):
            save_spectrum_csv(self.freqs, self.intens, self._csv_path(), self.meta)
        self.assertTrue(Path(self._csv_path()).exists())

    def test_data_row_count(self):
        with redirect_stdout(io.StringIO()):
            save_spectrum_csv(self.freqs, self.intens, self._csv_path(), self.meta)
        with open(self._csv_path()) as f:
            rows = list(csv.reader(f))
        # Two-element rows that don't start with '#': column header + data rows
        data_rows = [r for r in rows if len(r) == 2 and not r[0].startswith('#')]
        self.assertEqual(len(data_rows) - 1, len(self.freqs))  # minus column header

    def test_column_header(self):
        with redirect_stdout(io.StringIO()):
            save_spectrum_csv(self.freqs, self.intens, self._csv_path(), self.meta)
        with open(self._csv_path()) as f:
            rows = list(csv.reader(f))
        headers = [r for r in rows if len(r) == 2 and r[0] == 'frequency_cm-1']
        self.assertEqual(len(headers), 1)

    def test_frequency_values_round_trip(self):
        with redirect_stdout(io.StringIO()):
            save_spectrum_csv(self.freqs, self.intens, self._csv_path(), self.meta)
        with open(self._csv_path()) as f:
            rows = list(csv.reader(f))
        data_rows = [r for r in rows if len(r) == 2 and not r[0].startswith('#')
                     and r[0] != 'frequency_cm-1']
        csv_freqs = np.array([float(r[0]) for r in data_rows])
        np.testing.assert_allclose(csv_freqs, self.freqs, rtol=1e-4)

    def test_molecule_name_in_header(self):
        with redirect_stdout(io.StringIO()):
            save_spectrum_csv(self.freqs, self.intens, self._csv_path(), self.meta)
        with open(self._csv_path()) as f:
            content = f.read()
        self.assertIn('CH2O2', content)


# ─────────────────────────────────────────────────────────────────────────────
# _parse_monitor_bonds
# ─────────────────────────────────────────────────────────────────────────────

class TestParseMonitrBonds(unittest.TestCase):
    def test_none_returns_none(self):
        self.assertIsNone(_parse_monitor_bonds(None))

    def test_empty_string_returns_none(self):
        self.assertIsNone(_parse_monitor_bonds(''))

    def test_single_unlabeled_pair(self):
        self.assertEqual(_parse_monitor_bonds('0-1'), [(0, 1)])

    def test_multiple_unlabeled_pairs(self):
        self.assertEqual(_parse_monitor_bonds('0-1,2-9'), [(0, 1), (2, 9)])

    def test_labeled_pair(self):
        self.assertEqual(_parse_monitor_bonds('0-1:O1-O2'), [(0, 1, 'O1-O2')])

    def test_mixed_labeled_and_unlabeled(self):
        result = _parse_monitor_bonds('0-1,2-9:C=O')
        self.assertEqual(result, [(0, 1), (2, 9, 'C=O')])

    def test_indices_are_ints(self):
        result = _parse_monitor_bonds('3-11')
        self.assertIsInstance(result[0][0], int)
        self.assertIsInstance(result[0][1], int)
        self.assertEqual(result[0], (3, 11))


# ─────────────────────────────────────────────────────────────────────────────
# PESFamilyDriver
# ─────────────────────────────────────────────────────────────────────────────

class TestPESFamilyDriver(unittest.TestCase):
    def setUp(self):
        self.family = MagicMock()
        self.family.symbols = ['C', 'H', 'H', 'O', 'O']
        self.family.blend_energy.return_value = -189.5
        self.family.blend_width = 3.0
        with redirect_stdout(io.StringIO()):
            self.driver = PESFamilyDriver(self.family)

    def test_energy_delegates_to_family(self):
        coords = np.random.randn(5, 3)
        self.assertAlmostEqual(self.driver.energy(coords), -189.5)
        self.family.blend_energy.assert_called()

    def test_predict_matches_energy(self):
        coords = np.random.randn(5, 3)
        self.assertAlmostEqual(
            self.driver.predict(self.family.symbols, coords),
            self.driver.energy(coords),
        )

    def test_forces_shape(self):
        coords = np.random.randn(5, 3)
        f = self.driver.forces(coords)
        self.assertEqual(f.shape, (5, 3))

    def test_forces_zero_for_constant_energy(self):
        # Constant energy ⟹ FD forces = 0 everywhere
        coords = np.random.randn(5, 3)
        f = self.driver.forces(coords)
        np.testing.assert_allclose(f, 0.0, atol=1e-10)

    def test_has_analytic_false(self):
        self.assertFalse(self.driver._has_analytic)

    def test_symbols_propagated(self):
        self.assertEqual(self.driver.symbols, ['C', 'H', 'H', 'O', 'O'])


# ─────────────────────────────────────────────────────────────────────────────
# DeltaMLPESDriver
# ─────────────────────────────────────────────────────────────────────────────

class TestDeltaMLPESDriver(unittest.TestCase):
    DELTA_E = 0.01  # Ha

    def _make_driver(self, mock_trainer_cls):
        mock_delta = MagicMock()
        mock_delta.predict.return_value = self.DELTA_E
        mock_trainer_cls.load.return_value = mock_delta
        with redirect_stdout(io.StringIO()):
            return DeltaMLPESDriver(_MockBaseDriver(), 'fake_delta.pkl')

    @patch('ir_md_spectrum.MLPESTrainer')
    def test_energy_is_base_plus_delta(self, MockTrainer):
        driver = self._make_driver(MockTrainer)
        coords = np.random.randn(5, 3)
        expected = _MockBaseDriver._base_energy + self.DELTA_E
        self.assertAlmostEqual(driver.energy(coords), expected)

    @patch('ir_md_spectrum.MLPESTrainer')
    def test_forces_shape(self, MockTrainer):
        driver = self._make_driver(MockTrainer)
        coords = np.random.randn(5, 3)
        f = driver.forces(coords)
        self.assertEqual(f.shape, (5, 3))

    @patch('ir_md_spectrum.MLPESTrainer')
    def test_forces_zero_for_constant_delta(self, MockTrainer):
        # Constant base + constant delta ⟹ forces ≈ 0
        driver = self._make_driver(MockTrainer)
        coords = np.random.randn(5, 3)
        f = driver.forces(coords)
        np.testing.assert_allclose(f, 0.0, atol=1e-8)

    @patch('ir_md_spectrum.MLPESTrainer')
    def test_symbols_and_n_atoms_propagated(self, MockTrainer):
        driver = self._make_driver(MockTrainer)
        self.assertEqual(driver.symbols, _MockBaseDriver.symbols)
        self.assertEqual(driver.n_atoms, _MockBaseDriver.n_atoms)

    @patch('ir_md_spectrum.MLPESTrainer')
    def test_predict_equals_energy(self, MockTrainer):
        driver = self._make_driver(MockTrainer)
        coords = np.random.randn(5, 3)
        self.assertAlmostEqual(
            driver.predict(driver.symbols, coords),
            driver.energy(coords),
        )


# ─────────────────────────────────────────────────────────────────────────────
# EnergyDeltaDriver
# ─────────────────────────────────────────────────────────────────────────────

class TestEnergyDeltaDriver(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        delta_data = {
            'dE_b3lyp_kcal': [1.0, 5.0, 10.0, 20.0, 30.0],
            'delta_kcal':    [0.1, 0.3,  0.5,  0.8,  1.0],
            'E_base_min_Ha': _MockBaseDriver._base_energy,
        }
        self.delta_json = str(Path(self.tmpdir) / 'delta.json')
        with open(self.delta_json, 'w') as fh:
            json.dump(delta_data, fh)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _driver(self, base=None):
        with redirect_stdout(io.StringIO()):
            return EnergyDeltaDriver(base or _MockBaseDriver(), self.delta_json)

    def test_zero_correction_at_minimum(self):
        # base energy == E_base_min ⟹ dE = 0 ⟹ delta = spline(0) = 0
        driver = self._driver()
        coords = np.zeros((5, 3))
        self.assertAlmostEqual(driver.energy(coords), _MockBaseDriver._base_energy, places=8)

    def test_positive_correction_above_min(self):
        # Move base energy up by 5 kcal/mol → spline(5) ≈ 0.3 kcal/mol
        shift_ha = 5.0 / HARTREE_TO_KCAL

        class ShiftedBase(_MockBaseDriver):
            def energy(self, coords):
                return _MockBaseDriver._base_energy + shift_ha

        driver = self._driver(ShiftedBase())
        delta_ha = driver._delta_energy(np.zeros((5, 3)))
        expected_ha = 0.3 / HARTREE_TO_KCAL
        self.assertAlmostEqual(delta_ha, expected_ha, places=5)

    def test_forces_shape(self):
        coords = np.random.randn(5, 3)
        self.assertEqual(self._driver().forces(coords).shape, (5, 3))

    def test_clamping_above_max_dE(self):
        # dE well above max_dE_kcal should still return a finite correction
        large_shift = 100.0 / HARTREE_TO_KCAL

        class HighBase(_MockBaseDriver):
            def energy(self, coords):
                return _MockBaseDriver._base_energy + large_shift

        driver = self._driver(HighBase())
        delta = driver._delta_energy(np.zeros((5, 3)))
        self.assertTrue(np.isfinite(delta))

    def test_symbols_propagated(self):
        driver = self._driver()
        self.assertEqual(driver.symbols, _MockBaseDriver.symbols)


# ─────────────────────────────────────────────────────────────────────────────
# compute_ir_spectrum
# ─────────────────────────────────────────────────────────────────────────────

class TestComputeIrSpectrum(unittest.TestCase):
    """Use a simple sinusoidal dipole trajectory; test shapes and sanity."""

    @staticmethod
    def _make_dipoles(n_frames=2000, freq_cm1=500.0, dt_fs=0.5, amplitude=1.5):
        # ω [rad/fs] = 2π × freq_cm⁻¹ × c [cm/fs]
        omega = 2 * np.pi * freq_cm1 * 3e-5
        t = np.arange(n_frames) * dt_fs
        mu_x = amplitude * np.sin(omega * t)
        return np.column_stack([mu_x, np.zeros(n_frames), np.zeros(n_frames)])

    def _spectrum(self, **kw):
        dipoles = self._make_dipoles()
        with redirect_stdout(io.StringIO()):
            return compute_ir_spectrum(
                dipoles, timestep_fs=0.5, save_every=1,
                temperature=300.0, **kw,
            )

    def test_output_is_five_tuple(self):
        result = self._spectrum()
        self.assertEqual(len(result), 5)

    def test_freq_and_intensity_same_shape(self):
        freqs, intens, _, _, _ = self._spectrum()
        self.assertEqual(freqs.shape, intens.shape)
        self.assertGreater(len(freqs), 0)

    def test_acf_arrays_same_length(self):
        _, _, acf_t, acf_v, _ = self._spectrum()
        self.assertEqual(len(acf_t), len(acf_v))
        self.assertGreater(len(acf_t), 0)

    def test_intensities_non_negative(self):
        _, intens, _, _, _ = self._spectrum()
        self.assertTrue(np.all(intens >= -1e-12))

    def test_intensities_finite(self):
        _, intens, _, _, _ = self._spectrum()
        self.assertTrue(np.all(np.isfinite(intens)))

    def test_frequency_range_bounded_by_max_freq(self):
        max_freq = 2000.0
        freqs, _, _, _, _ = self._spectrum(max_freq=max_freq)
        self.assertTrue(np.all(freqs <= max_freq + 1.0))

    def test_peaks_are_pairs(self):
        _, _, _, _, peaks = self._spectrum()
        for peak in peaks:
            self.assertEqual(len(peak), 2)
            self.assertIsInstance(float(peak[0]), float)
            self.assertIsInstance(float(peak[1]), float)

    def test_save_every_scales_effective_dt(self):
        # save_every=2 halves the Nyquist; max frequency in output should be lower
        dipoles = self._make_dipoles(n_frames=2000, dt_fs=0.5)
        with redirect_stdout(io.StringIO()):
            # max_freq above both Nyquist limits so the cut-off is Nyquist
            freqs_1, _, _, _, _ = compute_ir_spectrum(
                dipoles, timestep_fs=0.5, save_every=1, temperature=300.0,
                max_freq=1e6)
            freqs_2, _, _, _, _ = compute_ir_spectrum(
                dipoles, timestep_fs=0.5, save_every=2, temperature=300.0,
                max_freq=1e6)
        self.assertLess(freqs_2.max(), freqs_1.max() + 1.0)
        self.assertAlmostEqual(freqs_2.max() / freqs_1.max(), 0.5, delta=0.01)


class TestIrSpectrumPhysics(unittest.TestCase):
    """Regression tests: peak positions, intensity ratios, drift rejection.

    Guards against the 2π frequency-axis error and the |FT[ACF]|² intensity
    squaring that the old IRSpectrumCalculator had.
    """

    C_CM_PER_FS = 2.99792458e-5
    DT = 0.5

    def _signal(self, components, n=30000, drift=0.0, noise=0.0, seed=0):
        t = np.arange(n) * self.DT
        rng = np.random.default_rng(seed)
        mu_x = drift * t / t[-1]
        for nu, amp, phase in components:
            mu_x = mu_x + amp * np.cos(2 * np.pi * nu * self.C_CM_PER_FS * t + phase)
        mu_x = mu_x + noise * rng.standard_normal(n)
        return np.column_stack([mu_x, np.zeros(n), np.zeros(n)])

    def _spec(self, dipoles, **kw):
        with redirect_stdout(io.StringIO()):
            return compute_ir_spectrum(dipoles, timestep_fs=self.DT, save_every=1,
                                       temperature=300.0, **kw)

    @staticmethod
    def _peak_near(freqs, intens, target, half_width=40.0):
        m = np.abs(freqs - target) < half_width
        j = np.argmax(intens[m])
        return freqs[m][j], intens[m][j]

    def test_peak_positions_in_cm1(self):
        for nu in (300.0, 1000.0, 3000.0):
            freqs, intens, _, _, _ = self._spec(self._signal([(nu, 1.0, 0.0)]))
            peak = freqs[np.argmax(intens)]
            self.assertAlmostEqual(peak, nu, delta=10.0,
                                   msg=f"{nu} cm⁻¹ sinusoid peaked at {peak:.1f}")

    def test_intensity_ratios_follow_nu2_amp2(self):
        # I ∝ ν² A²  →  1000:1500:3000 with A = 1, 0.5, 0.3 → 1 : 0.5625 : 0.81
        dip = self._signal([(1000.0, 1.0, 0.0), (1500.0, 0.5, 2.0),
                            (3000.0, 0.3, 1.0)], noise=0.05)
        freqs, intens, _, _, _ = self._spec(dip, max_freq=4000.0)
        _, i1 = self._peak_near(freqs, intens, 1000.0)
        _, i2 = self._peak_near(freqs, intens, 1500.0)
        _, i3 = self._peak_near(freqs, intens, 3000.0)
        self.assertAlmostEqual(i2 / i1, 0.5625, delta=0.05)
        self.assertAlmostEqual(i3 / i1, 0.81, delta=0.05)

    def test_slow_drift_does_not_swamp_spectrum(self):
        # Large conformational drift (3 D over the run) plus a weak C-H-like band
        dip = self._signal([(3000.0, 0.05, 0.0)], drift=3.0)
        freqs, intens, _, _, _ = self._spec(dip)
        self.assertAlmostEqual(freqs[np.argmax(intens)], 3000.0, delta=10.0)
        self.assertLess(intens[freqs < 200.0].max(), 0.05)

    def test_unnormalized_spectra_average_correctly(self):
        dip = self._signal([(1000.0, 1.0, 0.0)])
        _, i_a, _, _, peaks = self._spec(dip, normalize=False)
        _, i_b, _, _, _ = self._spec(2.0 * dip, normalize=False)
        self.assertEqual(peaks, [])
        self.assertAlmostEqual(i_b.max() / i_a.max(), 4.0, places=6)

    def test_short_trajectory_still_works(self):
        # Shorter than one Welch segment
        freqs, intens, _, _, _ = self._spec(self._signal([(1000.0, 1.0, 0.0)], n=1500))
        self.assertAlmostEqual(freqs[np.argmax(intens)], 1000.0, delta=30.0)


class _HarmonicDriver:
    """Bent triatomic with harmonic springs on all three pairs (Ha/Å²)."""
    symbols = ['C', 'O', 'O']
    n_atoms = 3
    masses = np.array([12.011, 15.999, 15.999])
    _pairs = ((0, 1), (1, 2), (0, 2))

    def __init__(self, k=1.0):
        self.k = k
        self.x_eq = np.array([[0.0, 0.0, 0.0], [1.3, 0.0, 0.0], [1.8, 1.2, 0.0]])
        self.r0 = {p: np.linalg.norm(self.x_eq[p[1]] - self.x_eq[p[0]])
                   for p in self._pairs}

    def energy(self, coords):
        return sum(0.5 * self.k * (np.linalg.norm(coords[j] - coords[i])
                                   - self.r0[(i, j)]) ** 2
                   for i, j in self._pairs)

    def forces(self, coords):
        F = np.zeros_like(coords)
        for i, j in self._pairs:
            d = coords[j] - coords[i]
            r = np.linalg.norm(d)
            f = -self.k * (r - self.r0[(i, j)]) * d / r
            F[j] += f
            F[i] -= f
        return F


class TestBakkenEquilibrationThenNVE(unittest.TestCase):
    def _run(self, **kw):
        from bakken import run_md
        drv = _HarmonicDriver()
        x0 = drv.x_eq + np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, -0.04, 0.0]])
        with redirect_stdout(io.StringIO()):
            return drv, run_md(drv, x0, 4000, 300.0, timestep=0.25,
                               thermostat_tau=20.0, seed=1, **kw)

    def test_default_keeps_thermostat(self):
        _, md = self._run()
        self.assertEqual(md['equilibration_steps'], 0)
        self.assertEqual(len(md['coords_traj']), 4000)

    @staticmethod
    def _conservation_residual(drv, md, dt=0.25):
        """Relative std of KE + s·PE with s fitted by least squares.

        Fitting s keeps the test independent of the engine's force-unit
        convention; an NVE trajectory conserves some such combination, a
        strongly thermostatted one does not.
        """
        X = md['coords_traj']
        m = drv.masses * 1822.888486
        v = (X[2:] - X[:-2]) / (2 * dt) * 1.88972612456 / 41.341374575751
        ke = 0.5 * (m[None, :, None] * v ** 2).sum(axis=(1, 2))
        pe = np.array([drv.energy(x) for x in X[1:-1]])
        A = np.column_stack([pe - pe.mean(), np.ones_like(pe)])
        coef, *_ = np.linalg.lstsq(A, -(ke - ke.mean()), rcond=None)
        e = ke + coef[0] * pe
        return np.std(e) / np.mean(e)

    def test_production_is_nve_after_equilibration(self):
        drv, md = self._run(equilibration_steps=2000)
        self.assertEqual(md['equilibration_steps'], 2000)
        self.assertEqual(len(md['coords_traj']), 4000)
        self.assertLess(self._conservation_residual(drv, md), 0.01)

    def test_thermostat_on_breaks_conservation(self):
        # Sanity check of the residual metric itself (τ=20 fs, far from 300 K start)
        from bakken import run_md
        drv = _HarmonicDriver()
        x0 = drv.x_eq + np.array([[0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.0, -0.1, 0.0]])
        with redirect_stdout(io.StringIO()):
            md = run_md(drv, x0, 4000, 50.0, timestep=0.25,
                        thermostat_tau=5.0, seed=1)
        self.assertGreater(self._conservation_residual(drv, md), 0.01)


class TestForceUnitChain(unittest.TestCase):
    """Ha/Å forces must give the harmonic frequency in MD, in the validator and
    in the data check (regression for the ANGSTROM_TO_BOHR² force-unit bug)."""

    C_CM_PER_FS = 2.99792458e-5

    @staticmethod
    def _harmonic_freqs(drv, h=1e-4):
        """Reference frequencies (cm⁻¹) from first principles in SI units."""
        x = drv.x_eq.flatten()
        n3 = len(x)
        H = np.zeros((n3, n3))
        for a in range(n3):
            xp, xm = x.copy(), x.copy()
            xp[a] += h
            xm[a] -= h
            H[:, a] = -(drv.forces(xp.reshape(-1, 3))
                        - drv.forces(xm.reshape(-1, 3))).flatten() / (2 * h)
        H_si = H * 4.3597447222071e-18 / 1e-20                  # Ha/Å² → J/m²
        m_si = np.repeat(drv.masses, 3) * 1.66053906660e-27     # amu → kg
        ev = np.linalg.eigvalsh(H_si / np.sqrt(np.outer(m_si, m_si)))
        ev = ev[ev > 1e-3 * ev.max()]
        return np.sqrt(ev) / (2 * np.pi * 2.99792458e10)        # cm⁻¹

    def test_bakken_md_oscillates_at_harmonic_frequency(self):
        from bakken import run_md
        drv = _HarmonicDriver()
        ref = self._harmonic_freqs(drv)
        x0 = drv.x_eq + 0.005 * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0],
                                          [0.0, -1.0, 0.0]])
        with redirect_stdout(io.StringIO()):
            md = run_md(drv, x0, 40000, 1.0, timestep=0.25,
                        thermostat_tau=1e12, seed=3)
        r = np.linalg.norm(md['coords_traj'][:, 1] - md['coords_traj'][:, 0], axis=1)
        r = (r - r.mean()) * np.hanning(len(r))
        S = np.abs(np.fft.rfft(r, 4 * len(r))) ** 2
        nu = np.fft.rfftfreq(4 * len(r), 0.25) / self.C_CM_PER_FS
        top = nu[np.argmax(S * (nu > 200))]
        self.assertLess(np.min(np.abs(ref - top)) / top, 0.02,
                        msg=f"MD peak {top:.0f} cm⁻¹ vs harmonic {np.round(ref)}")

    def test_validator_frequencies_match_harmonic(self):
        from validate_pes_frequencies import compute_normal_modes
        drv = _HarmonicDriver()
        drv.n_atoms = 3
        ref = self._harmonic_freqs(drv)
        with redirect_stdout(io.StringIO()):
            freqs = compute_normal_modes(drv, drv.x_eq)[0]
        np.testing.assert_allclose(np.sort(freqs)[-3:], np.sort(ref), rtol=1e-3)

    def test_maxwell_boltzmann_velocities_in_angstrom_per_fs(self):
        from bakken import maxwell_boltzmann_velocities, kinetic_temperature
        masses = np.full(2000, 1.00794)
        v = maxwell_boltzmann_velocities(masses, 300.0, np.random.default_rng(0))
        # rms speed of H at 300 K: sqrt(3kT/m) = 2.72 km/s = 0.0272 Å/fs
        rms = np.sqrt((v ** 2).sum(axis=1).mean())
        self.assertAlmostEqual(rms, 0.0272, delta=0.001)
        self.assertAlmostEqual(kinetic_temperature(v, masses), 300.0, delta=15.0)

    def test_force_energy_slope_detects_legacy_units(self):
        from modules.force_units import force_energy_slope, classify_slope
        drv = _HarmonicDriver()
        rng = np.random.default_rng(0)
        X = drv.x_eq + 0.02 * rng.standard_normal((300, 3, 3))
        X = np.concatenate([X, X + 0.003 * rng.standard_normal(X.shape)])
        E = np.array([drv.energy(x) for x in X])
        F = np.array([drv.forces(x) for x in X])
        good = force_energy_slope(X, E, F, max_pair_dist=0.01)
        bad = force_energy_slope(X, E, F / 1.88972612456 ** 2, max_pair_dist=0.01)
        self.assertEqual(classify_slope(good['slope']), 'ok')
        self.assertEqual(classify_slope(bad['slope']), 'legacy')

    def test_psi4_drivers_multiply_gradient_by_angstrom_to_bohr(self):
        import re
        bad = []
        for f in REPO_ROOT.glob('*.py'):
            src = f.read_text(errors='ignore')
            if re.search(r"forces\s*=\s*-grad\w*\s*/\s*(ANGSTROM_TO_BOHR|ANG_TO_BOHR)", src):
                bad.append(f.name)
        src = (REPO_ROOT / 'modules' / 'direct_md.py').read_text()
        if re.search(r"forces\s*=\s*-grad\w*\s*/\s*ANGSTROM_TO_BOHR", src):
            bad.append('modules/direct_md.py')
        self.assertEqual(bad, [], msg="Ha/Bohr gradient must be MULTIPLIED by "
                                       "ANGSTROM_TO_BOHR to give Ha/Å forces")


class TestNMPESDriverXHWall(unittest.TestCase):
    """X-H wall: zero inside the cutoff, restoring force outside."""

    def _driver(self, factor=1.3, k=1.0):
        from modules.nm_pes import NMPESDriver
        drv = NMPESDriver.__new__(NMPESDriver)
        drv.symbols = ['C', 'H', 'O']
        drv._bond_pairs, drv._bond_wall_k = [], 0.0
        drv._xh_wall_k = k
        drv._xh_pairs = [(1, 0, 1.09, factor * 1.09)]
        return drv

    def _coords(self, r_ch):
        return np.array([[0.0, 0.0, 0.0], [r_ch, 0.0, 0.0], [-1.3, 0.0, 0.0]])

    def test_no_wall_inside_cutoff(self):
        drv = self._driver()
        x = self._coords(1.2)
        self.assertEqual(drv._bond_wall_energy(x), 0.0)
        self.assertTrue(np.allclose(drv._bond_wall_forces(x), 0.0))

    def test_wall_energy_and_force_consistent(self):
        drv = self._driver()
        x = self._coords(1.6)
        d_cut = 1.3 * 1.09
        self.assertAlmostEqual(drv._bond_wall_energy(x), 0.5 * (1.6 - d_cut) ** 2)
        F = drv._bond_wall_forces(x)
        self.assertLess(F[1, 0], 0.0)      # H pulled back toward C
        self.assertGreater(F[0, 0], 0.0)   # C pulled toward H
        h = 1e-5
        xp, xm = x.copy(), x.copy()
        xp[1, 0] += h
        xm[1, 0] -= h
        fd = -(drv._bond_wall_energy(xp) - drv._bond_wall_energy(xm)) / (2 * h)
        self.assertAlmostEqual(F[1, 0], fd, places=6)


# ─────────────────────────────────────────────────────────────────────────────
# predict_trajectory_dipoles
# ─────────────────────────────────────────────────────────────────────────────

class TestPredictTrajectoryDipoles(unittest.TestCase):
    def test_output_shape(self):
        mock_surface = MagicMock()
        mock_surface.predict.side_effect = lambda c: np.array([1.0, 2.0, 3.0])
        coords_traj = np.random.randn(10, 5, 3)
        with redirect_stdout(io.StringIO()):
            dipoles = predict_trajectory_dipoles(mock_surface, coords_traj)
        self.assertEqual(dipoles.shape, (10, 3))

    def test_predict_called_once_per_frame(self):
        mock_surface = MagicMock()
        mock_surface.predict.return_value = np.zeros(3)
        n_frames = 7
        coords_traj = np.random.randn(n_frames, 5, 3)
        with redirect_stdout(io.StringIO()):
            predict_trajectory_dipoles(mock_surface, coords_traj)
        self.assertEqual(mock_surface.predict.call_count, n_frames)

    def test_values_match_mock(self):
        fixed_dipole = np.array([1.5, -0.3, 2.1])
        mock_surface = MagicMock()
        mock_surface.predict.return_value = fixed_dipole.copy()
        coords_traj = np.random.randn(5, 5, 3)
        with redirect_stdout(io.StringIO()):
            dipoles = predict_trajectory_dipoles(mock_surface, coords_traj)
        np.testing.assert_allclose(dipoles[0], fixed_dipole)
        np.testing.assert_allclose(dipoles[-1], fixed_dipole)


# ─────────────────────────────────────────────────────────────────────────────
# train_dipole_surface (integration)
# ─────────────────────────────────────────────────────────────────────────────

class TestTrainDipoleSurface(unittest.TestCase):
    """Integration: train DipoleSurface on synthetic CH₂OO-like data."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        rng = np.random.default_rng(42)
        n, n_atoms = 30, 5
        base = np.array([
            [0.0,  0.0, 0.0],
            [0.9,  0.8, 0.0],
            [-0.9, 0.8, 0.0],
            [0.0, -1.2, 0.0],
            [0.0, -2.4, 0.0],
        ])
        coords = base[None] + rng.standard_normal((n, n_atoms, 3)) * 0.05
        dipoles = rng.standard_normal((n, 3)) + np.array([0.0, 0.0, 3.5])

        self.npz = str(Path(self.tmpdir) / 'train.npz')
        np.savez(self.npz,
                 symbols=np.array(['C', 'H', 'H', 'O', 'O']),
                 coordinates=coords,
                 dipoles=dipoles)
        self.out_pkl = str(Path(self.tmpdir) / 'dipole_surface.pkl')

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_trains_and_pkl_saved(self):
        with redirect_stdout(io.StringIO()):
            train_dipole_surface(self.npz, self.out_pkl)
        self.assertTrue(Path(self.out_pkl).exists())

    def test_loaded_model_predicts_shape(self):
        from ir_spectroscopy import DipoleSurface
        with redirect_stdout(io.StringIO()):
            train_dipole_surface(self.npz, self.out_pkl)
        loaded = DipoleSurface.load(self.out_pkl)
        coords_test = np.random.randn(5, 3)
        pred = loaded.predict(coords_test)
        self.assertEqual(pred.shape, (3,))

    def test_raises_on_all_zero_dipoles(self):
        bad_npz = str(Path(self.tmpdir) / 'bad.npz')
        np.savez(bad_npz,
                 symbols=np.array(['C', 'H', 'H', 'O', 'O']),
                 coordinates=np.random.randn(5, 5, 3),
                 dipoles=np.zeros((5, 3)))
        with self.assertRaises(RuntimeError):
            with redirect_stdout(io.StringIO()):
                train_dipole_surface(bad_npz, str(Path(self.tmpdir) / 'bad.pkl'))

    def test_returns_dipole_surface_instance(self):
        from ir_spectroscopy import DipoleSurface
        with redirect_stdout(io.StringIO()):
            surface = train_dipole_surface(self.npz, self.out_pkl)
        self.assertIsInstance(surface, DipoleSurface)

    def test_train_rmse_in_metadata(self):
        with redirect_stdout(io.StringIO()):
            surface = train_dipole_surface(self.npz, self.out_pkl)
        self.assertIn('train_rmse', surface.metadata)
        self.assertGreater(surface.metadata['train_rmse'], 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
