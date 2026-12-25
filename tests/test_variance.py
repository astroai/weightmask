import unittest
import warnings
from unittest.mock import patch

import numpy as np

from weightmask.config import default_config
from weightmask.process import header_gain_read_noise
from weightmask.variance import (
    _calculate_empirical_noise_params,
    _calculate_inverse_variance_theoretical,
    _rescale_variance_robust,
    _subtracted_sky,
    amplifier_gain_map,
    calculate_inverse_variance,
)


class TestVariance(unittest.TestCase):
    def test_calculate_inverse_variance_theoretical(self):
        """Test theoretical inverse variance calculation."""
        # Create test data
        sky_map = np.full((100, 100), 100.0, dtype=np.float32)
        flat_map = np.ones((100, 100), dtype=np.float32)
        gain = 1.5
        read_noise_e = 5.0
        bkg_rms_map = None  # Not used for theoretical method
        epsilon = 1e-9

        inv_variance = calculate_inverse_variance(
            variance_cfg={
                "method": "theoretical",
                "epsilon": epsilon,
            },
            sky_map=sky_map,
            flat_map=flat_map,
            bkg_rms_map=bkg_rms_map,
            gain=gain,
            read_noise_e=read_noise_e,
            sci_data=None,
            obj_mask=None,
        )

        # Check that we got a result
        self.assertIsNotNone(inv_variance)

        # If we got a result, check its properties
        if inv_variance is not None:
            # Check that result has correct shape
            self.assertEqual(inv_variance.shape, sky_map.shape)

            # Check that result is finite
            self.assertTrue(np.isfinite(inv_variance).all())

            # Check that values are positive
            self.assertTrue(np.all(inv_variance >= 0))

    def test_a_subtracted_sky_still_counts_in_the_noise(self):
        rng = np.random.default_rng(4)
        flat = np.linspace(0.8, 1.2, 160000, dtype=np.float32).reshape(400, 400)
        sky = np.full(flat.shape, 1000.0, dtype=np.float32) + 3.0 * np.sin(np.arange(400) / 30.0)
        rms = np.sqrt(sky / (1.5 * flat) + (5.0 / (1.5 * flat)) ** 2).astype(np.float32)
        frame = sky + rms * rng.standard_normal(flat.shape).astype(np.float32)
        free = np.zeros(flat.shape, dtype=bool)

        def inverse_variance(level):
            return calculate_inverse_variance({}, sky - level, flat, rms, 1.5, 5.0, frame - level, free)

        np.testing.assert_allclose(inverse_variance(1000.0), inverse_variance(0.0), rtol=0.02)

    def test_a_dark_sky_is_not_taken_for_a_subtracted_one(self):
        plane = np.ones((200, 200), dtype=np.float32)
        for sky, noise in ((10.0, 1.0), (0.5, 1.02), (0.0, 1.1), (900.0, 3.0), (0.0, 0.0), (0.0, np.inf)):
            with self.subTest(sky=sky, noise=noise):
                rms = plane * np.float32(noise * np.sqrt(sky / 1.5 + (5.0 / 1.5) ** 2))
                self.assertEqual(_subtracted_sky(sky * plane, plane, rms, 1.5, 5.0), 0.0)

    def test_pixels_in_electrons_have_a_gain_of_one(self):
        cfg = default_config()["variance"]
        for unit in ("ELECTRONS", "electron", "ELECTRONS/S", "e-", " e-/s "):
            with self.subTest(unit=unit):
                self.assertEqual(header_gain_read_noise({"BUNIT": unit, "CCDGAIN": 2.0}, cfg)[0], 1.0)
        for unit in ("ADU", "", None, 3, "Data Value"):
            with self.subTest(unit=unit):
                self.assertEqual(header_gain_read_noise({"BUNIT": unit, "GAIN": 6.1, "READNOI": 8.8}, cfg), (6.1, 8.8))

    def test__calculate_inverse_variance_theoretical_happy_path(self):
        """Test internal theoretical inverse variance logic with normal values."""
        sky_map = np.array([[100.0, 100.0], [100.0, 100.0]], dtype=np.float32)
        flat_map = np.array([[1.0, 0.5], [1.0, 1.0]], dtype=np.float32)
        gain = 2.0
        read_noise_e = 4.0
        epsilon = 1e-9

        inv_var = _calculate_inverse_variance_theoretical(
            sky_map=sky_map,
            flat_map=flat_map,
            gain=gain,
            read_noise_e=read_noise_e,
            epsilon=epsilon,
        )

        # Calculate expected values manually
        # Top-left: sky=100, flat=1. inv_var = 2^2 * 1^2 / (100*2 + 4^2) = 4 / 216 = 1/54
        # Top-right: sky=100, flat=0.5. inv_var = 2^2 * 0.5^2 / (100*2*0.5 + 4^2) = 1.0 / 116
        # Bottom-left/right: same as Top-left
        expected_inv_var = np.array([[4.0 / 216.0, 1.0 / 116.0], [4.0 / 216.0, 4.0 / 216.0]], dtype=np.float32)

        np.testing.assert_allclose(inv_var, expected_inv_var, rtol=1e-5)

    def test_theoretical_f_half_is_flat_fielded_poisson(self):
        """Flat-fielded Poisson variance includes F in the sky term."""
        sky_map = np.array([[1000.0]], dtype=np.float32)
        flat_map = np.array([[0.5]], dtype=np.float32)
        gain = 1.5
        read_noise_e = 5.0
        inv_var = _calculate_inverse_variance_theoretical(
            sky_map=sky_map,
            flat_map=flat_map,
            gain=gain,
            read_noise_e=read_noise_e,
            epsilon=1e-9,
        )
        poisson_flat = (gain**2 * 0.5**2) / (1000.0 * gain * 0.5 + read_noise_e**2)
        np.testing.assert_allclose(inv_var[0, 0], poisson_flat, rtol=1e-5)

    def test_epsilon_is_not_added_to_denominator(self):
        sky = np.array([[0.0]], dtype=np.float32)
        flat = np.array([[1.0]], dtype=np.float32)
        inv_var = _calculate_inverse_variance_theoretical(sky, flat, gain=2.0, read_noise_e=0.0, epsilon=1e-3)
        self.assertEqual(float(inv_var[0, 0]), 0.0)

    def test_flat_rel_noise_propagates_to_output_adu_variance(self):
        expected_variance = {0.25: 2100.0, 0.5: 1100.0, 1.0: 600.0, 2.0: 350.0}
        sky = np.array([[1000.0]], dtype=np.float32)

        for flat_value, variance in expected_variance.items():
            with self.subTest(flat=flat_value):
                flat = np.array([[flat_value]], dtype=np.float32)
                got = _calculate_inverse_variance_theoretical(
                    sky, flat, gain=2.0, read_noise_e=0.0, epsilon=1e-9, flat_rel_noise=0.01
                )
                np.testing.assert_allclose(got[0, 0], 1.0 / variance, rtol=1e-6)

    def test_flat_rel_noise_boosts_below_median_uncertainty(self):
        sky = np.full((1, 2), 1000.0, dtype=np.float32)
        flat = np.array([[1.0, 0.25]], dtype=np.float32)
        got = _calculate_inverse_variance_theoretical(
            sky, flat, gain=2.0, read_noise_e=0.0, epsilon=1e-9, flat_rel_noise=0.01
        )
        np.testing.assert_allclose(got, [[1.0 / 562.5, 1.0 / 2250.0]], rtol=1e-6)

    def test_canonical_yaml_rel_term_is_not_the_bare_kernel(self):
        rel = float(default_config()["variance"]["flat_rel_noise"])
        self.assertGreater(rel, 0.0)
        sky = np.full((8, 8), 1000.0, dtype=np.float32)
        flat = np.ones((8, 8), dtype=np.float32)
        bare = _calculate_inverse_variance_theoretical(sky, flat, 1.5, 5.0, 1e-9, 0.0)
        shipped = _calculate_inverse_variance_theoretical(sky, flat, 1.5, 5.0, 1e-9, rel)
        self.assertGreater(float(np.median(np.abs(shipped - bare) / np.maximum(bare, 1e-12))), 1e-4)

    def test__calculate_inverse_variance_theoretical_edge_cases(self):
        """Test internal theoretical inverse variance logic with edge cases like negative sky and zero flat."""
        sky_map = np.array([[100.0, -50.0], [100.0, 100.0]], dtype=np.float32)  # Negative sky
        flat_map = np.array([[1.0, 1.0], [1e-10, -1.0]], dtype=np.float32)  # Flat <= epsilon and negative flat
        gain = 2.0
        read_noise_e = 4.0
        epsilon = 1e-9

        inv_var = _calculate_inverse_variance_theoretical(
            sky_map=sky_map,
            flat_map=flat_map,
            gain=gain,
            read_noise_e=read_noise_e,
            epsilon=epsilon,
        )

        # Expected calculations
        # Top-left: sky=100, flat=1 -> 4 / ((100/1)*2 + 16) = 4 / 216
        # Top-right: sky=-50 (clamped to 0), flat=1 -> variance_e = (0/1)*2 + 16 = 16. inv_var = 4 / 16 = 0.25
        # Bottom-left: flat=1e-10 (<= epsilon). Should be masked to 0.0.
        # Bottom-right: flat=-1.0 (<= epsilon). Should be masked to 0.0.

        expected_inv_var = np.array([[4.0 / 216.0, 0.25], [0.0, 0.0]], dtype=np.float32)

        np.testing.assert_allclose(inv_var, expected_inv_var, rtol=1e-5)
        self.assertEqual(inv_var.dtype, np.float32)

    def test__calculate_inverse_variance_theoretical_zero_read_noise(self):
        """Test internal theoretical inverse variance logic with zero read noise."""
        sky_map = np.array([[100.0]], dtype=np.float32)
        flat_map = np.array([[1.0]], dtype=np.float32)
        gain = 2.0
        read_noise_e = 0.0
        epsilon = 1e-9

        inv_var = _calculate_inverse_variance_theoretical(
            sky_map=sky_map,
            flat_map=flat_map,
            gain=gain,
            read_noise_e=read_noise_e,
            epsilon=epsilon,
        )

        # variance_e = (100/1)*2 + 0 = 200. inv_var = 4 / 200 = 0.02
        expected_inv_var = np.array([[0.02]], dtype=np.float32)
        np.testing.assert_allclose(inv_var, expected_inv_var, rtol=1e-5)

    def test_calculate_inverse_variance_rms_map(self):
        """Test RMS map inverse variance calculation."""
        # Create test data
        sky_map = None  # Not used for rms_map method
        flat_map = None  # Not used for rms_map method
        gain = 1.5  # Not used for rms_map method
        read_noise_e = 5.0  # Not used for rms_map method
        bkg_rms_map = np.full((100, 100), 10.0, dtype=np.float32)
        epsilon = 1e-9

        inv_variance = calculate_inverse_variance(
            variance_cfg={
                "method": "rms_map",
                "epsilon": epsilon,
            },
            sky_map=sky_map,
            flat_map=flat_map,
            bkg_rms_map=bkg_rms_map,
            gain=gain,
            read_noise_e=read_noise_e,
            sci_data=None,
            obj_mask=None,
        )

        # Check that we got a result
        self.assertIsNotNone(inv_variance)

        # If we got a result, check its properties
        if inv_variance is not None:
            # Check that result has correct shape
            self.assertEqual(inv_variance.shape, bkg_rms_map.shape)

            # Check that result is finite
            self.assertTrue(np.isfinite(inv_variance).all())

            # Check that values are positive
            self.assertTrue(np.all(inv_variance >= 0))

    def test_calculate_inverse_variance_invalid_method(self):
        with self.assertRaisesRegex(ValueError, "variance.method"):
            calculate_inverse_variance({"method": "invalid"}, None, None, None, 1.5, 5.0)

    @patch("weightmask.variance._calculate_empirical_noise_params")
    def test_calculate_inverse_variance_empirical_fit_fallback(self, mock_emp_noise):
        """Test empirical fit fallback to theoretical method."""
        # Setup mock to fail
        mock_emp_noise.return_value = (None, None)

        # Create test data
        sky_map = np.full((10, 10), 100.0, dtype=np.float32)
        flat_map = np.ones((10, 10), dtype=np.float32)
        sci_data = np.full((10, 10), 110.0, dtype=np.float32)
        obj_mask = np.zeros((10, 10), dtype=bool)

        gain = 1.5
        read_noise_e = 5.0
        epsilon = 1e-9

        variance_cfg = {
            "method": "empirical_fit",
            "epsilon": epsilon,
            "empirical_patch_size": 128,
            "empirical_clip_sigma": 3.0,
            "flat_rel_noise": 0.0,
            "rescale_variance": False,
        }

        # Calculate inverse variance
        inv_variance = calculate_inverse_variance(
            variance_cfg=variance_cfg,
            sky_map=sky_map,
            flat_map=flat_map,
            bkg_rms_map=None,
            gain=gain,
            read_noise_e=read_noise_e,
            sci_data=sci_data,
            obj_mask=obj_mask,
        )

        # Check that we got a result
        self.assertIsNotNone(inv_variance)

        # Expected theoretical calculation (F=1):
        # inv_var = g² / (S g + RN²) = 1.5² / (100*1.5 + 25)
        expected_val = (gain**2) / ((100.0 / 1.0) * gain + read_noise_e**2)

        np.testing.assert_allclose(inv_variance, expected_val, rtol=1e-5)

        # Verify that the mock was called
        mock_emp_noise.assert_called_once_with(sci_data, obj_mask, 128, 3.0)

    def test_rescale_variance_robust_ignores_invalid_inverse_variance(self):
        inv_variance = np.array([[0.04, -1.0], [np.nan, 0.04]], dtype=np.float32)
        sci_data = np.full((2, 2), 110.0, dtype=np.float32)
        sky_map = np.full((2, 2), 100.0, dtype=np.float32)
        obj_mask = np.zeros((2, 2), dtype=bool)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scaled = _rescale_variance_robust(inv_variance, sci_data, sky_map, obj_mask, 1e-9)

        self.assertEqual(scaled.shape, inv_variance.shape)
        self.assertFalse(
            any("invalid value encountered in sqrt" in str(w.message) for w in caught),
            "Variance rescaling should ignore invalid inverse variance inputs.",
        )

    def test_calculate_empirical_noise_params_success(self):
        """Test successful calculation of empirical noise parameters."""

        rng = np.random.default_rng(42)

        # True parameters
        true_gain = 2.0
        true_rn_e = 5.0
        true_rn_adu = true_rn_e / true_gain

        shape = (1024, 1024)
        patch_size = 64
        sci_data = np.zeros(shape, dtype=np.float32)
        obj_mask = np.zeros(shape, dtype=bool)

        # Generate synthetic data
        for y in range(0, shape[0], patch_size):
            for x in range(0, shape[1], patch_size):
                median_signal = rng.uniform(50, 1000)
                var_adu = true_rn_adu**2 + median_signal / true_gain
                std_adu = np.sqrt(var_adu)

                noise = rng.normal(loc=0, scale=std_adu, size=(patch_size, patch_size))
                patch_data = median_signal + noise
                sci_data[y : y + patch_size, x : x + patch_size] = patch_data

        emp_gain, emp_rn_e = _calculate_empirical_noise_params(sci_data, obj_mask, patch_size, robust_sigma_clip=3.0)

        # Verify that we got a result
        self.assertIsNotNone(emp_gain)
        self.assertIsNotNone(emp_rn_e)

        # Check if the calculated values are close to the true values
        # Tolerance is relatively large because it's an empirical fit on random data
        self.assertAlmostEqual(emp_gain, true_gain, delta=0.2)
        self.assertAlmostEqual(emp_rn_e, true_rn_e, delta=0.5)

    def test_calculate_empirical_noise_params_not_enough_pixels(self):
        """Test empirical calculation when mostly masked."""

        shape = (256, 256)
        patch_size = 64
        rng = np.random.default_rng(0)
        sci_data = rng.normal(100, 10, shape).astype(np.float32)

        # Mask almost everything so valid_pixels.size < 100
        obj_mask = np.ones(shape, dtype=bool)

        emp_gain, emp_rn_e = _calculate_empirical_noise_params(sci_data, obj_mask, patch_size, robust_sigma_clip=3.0)

        self.assertIsNone(emp_gain)
        self.assertIsNone(emp_rn_e)

    def test_calculate_empirical_noise_params_not_enough_patches(self):
        """Test empirical calculation with too few patches."""

        # Shape 128x128 with patch size 64 -> only 4 patches (needs 10)
        shape = (128, 128)
        patch_size = 64
        rng = np.random.default_rng(1)
        sci_data = rng.normal(100, 10, shape).astype(np.float32)
        obj_mask = np.zeros(shape, dtype=bool)

        emp_gain, emp_rn_e = _calculate_empirical_noise_params(sci_data, obj_mask, patch_size, robust_sigma_clip=3.0)

        self.assertIsNone(emp_gain)
        self.assertIsNone(emp_rn_e)

    def test_calculate_empirical_noise_params_zero_variance(self):
        """Test empirical calculation when patches have zero variance."""

        shape = (512, 512)
        patch_size = 64
        # Constant data, variance is 0
        sci_data = np.ones(shape, dtype=np.float32) * 100.0
        obj_mask = np.zeros(shape, dtype=bool)

        emp_gain, emp_rn_e = _calculate_empirical_noise_params(sci_data, obj_mask, patch_size, robust_sigma_clip=3.0)

        self.assertIsNone(emp_gain)
        self.assertIsNone(emp_rn_e)

    def test_calculate_empirical_noise_params_linear_regression_failure(self):
        """Test empirical calculation when linear regression fails (invalid slope/intercept)."""

        rng = np.random.default_rng(42)

        shape = (1024, 1024)
        patch_size = 64
        sci_data = np.zeros(shape, dtype=np.float32)
        obj_mask = np.zeros(shape, dtype=bool)

        # Create patches such that variance decreases as median increases
        # This will result in a negative slope, triggering the invalid slope error.

        for y in range(0, shape[0], patch_size):
            for x in range(0, shape[1], patch_size):
                median_signal = rng.uniform(50, 1000)
                # Intentionally make variance negatively correlated with signal
                var_adu = 1000.0 / median_signal
                std_adu = np.sqrt(var_adu)

                noise = rng.normal(loc=0, scale=std_adu, size=(patch_size, patch_size))
                patch_data = median_signal + noise
                sci_data[y : y + patch_size, x : x + patch_size] = patch_data

        emp_gain, emp_rn_e = _calculate_empirical_noise_params(sci_data, obj_mask, patch_size, robust_sigma_clip=3.0)

        self.assertIsNone(emp_gain)
        self.assertIsNone(emp_rn_e)

    def test_the_rescaling_of_a_large_image_does_not_depend_on_the_draw(self):
        rng = np.random.default_rng(0)
        scales = []
        for _ in range(6):
            noise = rng.normal(0.0, 3.0, (1500, 1500)).astype(np.float32)
            inv_variance = np.ones_like(noise)
            scaled = _rescale_variance_robust(inv_variance, noise, 0.0, np.zeros(noise.shape, bool), 1e-9)
            scales.append(9.0 * float(scaled[0, 0]))
        np.testing.assert_allclose(scales, 1.0, atol=0.01)
        self.assertLess(np.std(scales), 0.004)

    def test_rescale_variance_robust_none_inputs(self):
        """Test _rescale_variance_robust with None inputs."""

        inv_variance = np.ones((10, 10))
        sci_data = np.ones((10, 10))
        sky_map = np.zeros((10, 10))
        obj_mask = np.zeros((10, 10), dtype=bool)

        # Test None inv_variance
        res = _rescale_variance_robust(None, sci_data, sky_map, obj_mask, epsilon=1e-9)
        self.assertIsNone(res)

        # Test None sci_data
        res = _rescale_variance_robust(inv_variance, None, sky_map, obj_mask, epsilon=1e-9)
        np.testing.assert_array_equal(res, inv_variance)

        # Test None obj_mask
        res = _rescale_variance_robust(inv_variance, sci_data, sky_map, None, epsilon=1e-9)
        np.testing.assert_array_equal(res, inv_variance)

    def test_rescale_variance_robust_few_valid_pixels(self):
        """Test _rescale_variance_robust when there are fewer than 100 valid pixels."""

        inv_variance = np.ones((10, 10))
        sci_data = np.ones((10, 10))
        sky_map = np.zeros((10, 10))
        obj_mask = np.ones((10, 10), dtype=bool)  # All masked

        res = _rescale_variance_robust(inv_variance, sci_data, sky_map, obj_mask, epsilon=1e-9)
        np.testing.assert_array_equal(res, inv_variance)

    def test_rescale_variance_robust_zero_stdev(self):
        """Test _rescale_variance_robust when robust standard deviation is zero."""

        # Constant data means variance and stdev is 0
        inv_variance = np.ones((20, 20))
        sci_data = np.ones((20, 20)) * 5.0
        sky_map = np.zeros((20, 20))
        obj_mask = np.zeros((20, 20), dtype=bool)

        res = _rescale_variance_robust(inv_variance, sci_data, sky_map, obj_mask, epsilon=1e-9)
        np.testing.assert_array_equal(res, inv_variance)

    def test_rescale_variance_robust_success(self):
        """Test _rescale_variance_robust happy path where scaling should happen."""

        rng = np.random.default_rng(42)
        shape = (100, 100)

        # We want SNR to have a specific standard deviation.
        # snr = (sci_data - sky_map) * sqrt(inv_variance)
        # Let's say sky_map = 0, inv_variance = 1.0 everywhere.
        # Then snr = sci_data
        # If we set sci_data to normal(0, target_stdev), the calculated stdev should be target_stdev.

        target_stdev = 2.0
        sci_data = rng.normal(loc=0.0, scale=target_stdev, size=shape)
        sky_map = np.zeros(shape)
        inv_variance = np.ones(shape)
        obj_mask = np.zeros(shape, dtype=bool)

        res = _rescale_variance_robust(inv_variance, sci_data, sky_map, obj_mask, epsilon=1e-9)

        # The scale factor should be 1.0 / (robust_stdev**2)
        # We know robust_stdev ~ 2.0, so scale_factor ~ 1.0 / 4.0 = 0.25
        # Output should be scaled inv_variance

        self.assertIsNotNone(res)

        # Check that scaling happened (res shouldn't be exactly inv_variance)
        self.assertFalse(np.allclose(res, inv_variance))

        # Since inv_variance is 1, res should be filled with the scale factor
        calculated_scale_factor = res[0, 0]

        # Stdev should be close to 2.0, so scale factor close to 0.25
        self.assertAlmostEqual(calculated_scale_factor, 0.25, delta=0.05)

    def test_rescale_variance_robust_non_finite_snr(self):
        """Test _rescale_variance_robust with non-finite SNR values."""

        rng = np.random.default_rng(42)
        shape = (20, 20)

        sci_data = rng.normal(0, 1, shape)
        sky_map = np.zeros(shape)
        inv_variance = np.ones(shape)
        obj_mask = np.zeros(shape, dtype=bool)

        # Inject non-finite values into SNR computation:
        # Since snr = sci_data * sqrt(inv_variance), we can make inv_variance < 0,
        # which yields NaN in sqrt.
        inv_variance[0:5, 0:5] = -1.0

        res = _rescale_variance_robust(inv_variance, sci_data, sky_map, obj_mask, epsilon=1e-9)

        # Should still run successfully and scale using the valid parts
        self.assertIsNotNone(res)
        # Check it's not the same as input
        self.assertFalse(np.allclose(res, inv_variance))

    def test_sky_dominated_flat_fielded_weight_scales_linearly_with_flat(self):
        """At zero read noise, ivar = g*F/S."""
        sky = np.array([[1000.0, 1000.0]], dtype=np.float32)
        flat = np.array([[0.7, 1.0]], dtype=np.float32)
        photon = _calculate_inverse_variance_theoretical(sky, flat, 1.5, 0.0, 1e-9)
        self.assertAlmostEqual(float(photon[0, 0] / photon[0, 1]), 0.7, places=5)

    def test_theoretical_infinite_rms_has_zero_weight(self):
        sky = np.full((8, 8), 100.0, dtype=np.float32)
        flat = np.ones((8, 8), dtype=np.float32)
        rms = np.ones((8, 8), dtype=np.float32)
        rms[:, 3] = np.inf
        inv = calculate_inverse_variance(
            {"method": "theoretical", "rescale_variance": False},
            sky,
            flat,
            rms,
            1.5,
            5.0,
        )
        self.assertEqual(float(inv[0, 3]), 0.0)
        self.assertGreater(float(inv[0, 0]), 0.0)

    def test_rescale_ignores_masked_defect_outliers(self):
        rng = np.random.default_rng(0)
        shape = (40, 40)
        sci = rng.normal(0.0, 1.0, shape).astype(np.float32)
        sci[:, :12] = 50.0
        sky = np.zeros(shape, dtype=np.float32)
        inv = np.ones(shape, dtype=np.float32)
        masked = np.zeros(shape, dtype=bool)
        masked[:, :12] = True
        kept = _rescale_variance_robust(inv, sci, sky, masked, 1e-9)
        contaminated = _rescale_variance_robust(inv, sci, sky, np.zeros(shape, dtype=bool), 1e-9)
        self.assertAlmostEqual(float(kept[20, 20]), 1.0, delta=0.25)
        self.assertLess(float(contaminated[20, 20]), float(kept[20, 20]))

    def test_dual_amplifier_gain_map_splits_the_hdu(self):
        header = {
            "GAINA": 1.0,
            "GAINB": 2.0,
            "DETSECA": "[1:4,1:4]",
            "DETSECB": "[5:8,1:4]",
        }
        gain = amplifier_gain_map(header, (4, 8), fallback=1.5)
        self.assertIsNotNone(gain)
        self.assertTrue(np.all(gain[:, :4] == 1.0))
        self.assertTrue(np.all(gain[:, 4:] == 2.0))
        sky = np.full((4, 8), 100.0, dtype=np.float32)
        flat = np.ones((4, 8), dtype=np.float32)
        inv = _calculate_inverse_variance_theoretical(sky, flat, gain, 0.0, 1e-9)
        self.assertAlmostEqual(float(inv[0, 4] / inv[0, 0]), 2.0, places=4)

    def test_amplifier_gain_map_tries_local_sections_after_detector_coordinates(self):
        header = {
            "GAINA": 1.0,
            "GAINB": 2.0,
            "DETSECA": "[101:104,1:4]",
            "DETSECB": "[105:108,1:4]",
            "DATASECA": "[1:4,1:4]",
            "DATASECB": "[5:8,1:4]",
        }
        gain = amplifier_gain_map(header, (4, 8), fallback=1.0)
        self.assertTrue(np.all(gain[:, :4] == 1.0))
        self.assertTrue(np.all(gain[:, 4:] == 2.0))

    def test_theoretical_per_pixel_gain_ignores_object_flux(self):
        gain = np.array([[1.0, 2.0]], dtype=np.float32)
        result = calculate_inverse_variance(
            {"method": "theoretical", "flat_rel_noise": 0.0, "rescale_variance": False},
            np.full((1, 2), 100.0, dtype=np.float32),
            np.ones((1, 2), dtype=np.float32),
            np.full((1, 2), 10.0, dtype=np.float32),
            gain,
            0.0,
            sci_data=np.full((1, 2), 199.0, dtype=np.float32),
        )
        np.testing.assert_allclose(result, [[0.01, 0.02]], rtol=1e-6)

    def test_public_estimators_reject_retired_keys_before_estimation(self):
        for method in ("theoretical", "rms_map", "empirical_fit"):
            for key in ("unbias_variance", "flat_fielded_poisson", "readnoise_keyword"):
                for value in (True, False, None):
                    with self.subTest(method=method, key=key, value=value):
                        with self.assertRaisesRegex(ValueError, key):
                            calculate_inverse_variance({"method": method, key: value}, None, None, None, 1.0, 0.0)

    def test_public_theoretical_default_is_flat_fielded_poisson(self):
        sky = np.array([[100.0, 100.0]], dtype=np.float32)
        flat = np.array([[0.5, 1.0]], dtype=np.float32)
        result = calculate_inverse_variance(
            {"flat_rel_noise": 0.0, "rescale_variance": False}, sky, flat, None, 2.0, 4.0
        )
        np.testing.assert_allclose(result, [[1.0 / 116.0, 4.0 / 216.0]], rtol=1e-6)

    def test_background_only_variance_rejects_duplicate_poisson_subtraction(self):
        sky = np.full((2, 2), 100.0, dtype=np.float32)
        flat = np.ones_like(sky)
        rms = np.full_like(sky, 10.0)
        data = sky + 10.0
        config = {"method": "theoretical", "flat_rel_noise": 0.0, "rescale_variance": False}
        result = calculate_inverse_variance(config, sky, flat, rms, 1.0, 0.0, sci_data=data)
        np.testing.assert_allclose(result, 0.01, rtol=1e-6)
        with self.assertRaisesRegex(ValueError, "unbias_variance"):
            calculate_inverse_variance({**config, "unbias_variance": True}, sky, flat, rms, 1.0, 0.0, sci_data=data)


if __name__ == "__main__":
    unittest.main()
