import unittest
import unittest.mock

import numpy as np

from weightmask.config import section_config
from weightmask.satur import (
    _pile_up_start,
    _tail_histogram,
    detect_saturated_pixels,
    estimate_saturation_robust_clump,
    grow_bleed_trails,
)


class TestTailHistogram(unittest.TestCase):
    """``_tail_histogram`` must be indistinguishable from ``np.histogram``."""

    def test_matches_numpy_on_a_realistic_sparse_tail(self):
        rng = np.random.default_rng(0)
        values = (1000.0 + 30.0 * rng.standard_normal(2_000_000)).astype(np.float32)
        values[rng.integers(0, values.size, 400)] = 68_000.0
        edges = np.linspace(30_000.0, 69_000.0, 100)

        expected, _ = np.histogram(values, bins=edges)
        got, got_edges = _tail_histogram(values, edges)

        np.testing.assert_array_equal(got, expected)
        self.assertEqual(got.dtype, expected.dtype)
        np.testing.assert_array_equal(got_edges, edges)

    def test_matches_numpy_on_fuzzed_bin_edges_including_exact_hits(self):
        rng = np.random.default_rng(7)
        for _ in range(300):
            edges = np.sort(rng.uniform(0.0, 10.0, 7))
            edges[0] = 0.0
            # Include values sitting exactly on edges, plus out-of-range ones,
            # which numpy drops rather than clipping into the end bins.
            values = rng.choice(
                np.concatenate([edges, rng.uniform(-1.0, 11.0, 60)]),
                size=200,
            )
            expected, _ = np.histogram(values, bins=edges)
            got, _ = _tail_histogram(values, edges)
            np.testing.assert_array_equal(got, expected)

    def test_empty_tail_returns_all_zero_counts(self):
        edges = np.linspace(10.0, 20.0, 8)
        got, _ = _tail_histogram(np.array([0.0, 1.0, 99.0], dtype=np.float32), edges)
        np.testing.assert_array_equal(got, np.zeros(7, dtype=np.intp))

    def test_clump_result_is_identical_with_the_original_histogram(self):
        """The fast histogram must not move the detected level."""
        rng = np.random.default_rng(3)
        data = (1000.0 + 25.0 * rng.standard_normal(200_000)).astype(np.float32)
        data[rng.integers(0, data.size, 300)] = 65_000.0

        fast = estimate_saturation_robust_clump(data)
        # Put the original np.histogram call back and re-run the same input.
        with unittest.mock.patch(
            "weightmask.satur._tail_histogram",
            side_effect=lambda values, edges: np.histogram(values, bins=edges),
        ):
            reference = estimate_saturation_robust_clump(data)
        self.assertEqual(fast, reference)


class TestSaturation(unittest.TestCase):
    def setUp(self):
        self.config = {
            "keyword": "SATURATE",
            "effective_full_scale": 65535.0,
            "fallback_level": 65000.0,
            "histogram_params": {
                "hist_min_adu": 30000.0,
                "hist_max_adu": None,
                "guard_fraction": 0.75,
                "max_upper_factor": 1.05,
                "min_tail_pixels": 8,
            },
        }

    def test_retired_method_selector_is_rejected(self):
        data = np.ones((16, 16), dtype=np.float32)
        for method in ("histogram", "header", "invalid", None):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, "saturation.method"):
                detect_saturated_pixels(data, {}, {"method": method})

    def test_integer_full_scale_saturation_needs_no_header(self):
        for dtype in (np.int16, np.uint8, np.uint16):
            with self.subTest(dtype=dtype):
                maximum = np.iinfo(dtype).max
                data = np.full((32, 32), 10, dtype=dtype)
                data[10:20, 10:20] = maximum
                level, _, mask = detect_saturated_pixels(data, {}, {})
                self.assertLessEqual(level, maximum)
                self.assertTrue(mask[10:20, 10:20].all())
                self.assertFalse(mask[:10].any())

    def test_detect_saturated_pixels_histogram_cascade(self):
        """Test saturation detection using the histogram cascade."""
        # Create test science data
        rng = np.random.default_rng(0)
        sci_data = rng.poisson(100, (100, 100)).astype(np.float32)

        # Add some saturated pixels
        sci_data[10:20, 10:20] = 65000.0

        # Create a simple header
        sci_hdr = {}

        config = {
            "keyword": "SATURATE",
            "fallback_level": 65000.0,
        }

        saturation_level, sat_method_used, mask = detect_saturated_pixels(sci_data, sci_hdr, config)

        # Check that we got a result
        self.assertIsNotNone(saturation_level)
        self.assertIsNotNone(sat_method_used)
        self.assertIsNotNone(mask)

        # Check that saturated pixels are identified
        self.assertTrue(np.any(mask[10:20, 10:20]))

    def test_detect_saturated_pixels_advisory_header(self):
        """Test that header values are advisory, not the primary saturation source."""
        # Create test science data
        rng = np.random.default_rng(1)
        sci_data = rng.poisson(100, (100, 100)).astype(np.float32)

        # Add some saturated pixels
        sci_data[10:20, 10:20] = 65000.0

        # Create a header with saturation keyword
        sci_hdr = {"SATURATE": 60000.0}

        config = {"keyword": "SATURATE", "fallback_level": 65000.0}

        saturation_level, sat_method_used, mask = detect_saturated_pixels(sci_data, sci_hdr, config)

        # Guarded histogram logic may still accept the header as an advisory fallback,
        # but it should never yield a nonsensical value below the upper tail.
        self.assertGreaterEqual(saturation_level, 60000.0)
        self.assertIn(sat_method_used, {"histogram (guarded)", "header advisory fallback", "plateau-tail fallback"})

        # Check that saturated pixels are identified
        self.assertTrue(np.any(mask[10:20, 10:20]))

    def test_detect_saturated_pixels_fallback(self):
        """Test saturation detection fallback to default level."""
        # Create test science data
        rng = np.random.default_rng(2)
        sci_data = rng.poisson(100, (100, 100)).astype(np.float32)

        # Add some saturated pixels above fallback level
        sci_data[10:20, 10:20] = 70000.0

        # Create a header without saturation keyword
        sci_hdr = {}

        config = {"keyword": "SATURATE", "fallback_level": 65000.0}

        saturation_level, sat_method_used, mask = detect_saturated_pixels(sci_data, sci_hdr, config)

        # Check that we fell back to a guarded high-end estimate
        self.assertGreaterEqual(saturation_level, 65000.0)
        self.assertIn(sat_method_used, {"plateau-tail fallback", "default guarded fallback"})

        # Check that saturated pixels are identified
        self.assertTrue(np.any(mask[10:20, 10:20]))

    def test_detect_saturated_pixels_no_saturation(self):
        """Test saturation detection with no saturated pixels."""
        # Create test science data with no saturation - use a narrow distribution
        # with values well below what would be considered saturated
        # Use a distribution that clearly doesn't have saturation
        rng = np.random.default_rng(42)
        sci_data = rng.normal(100, 5, (100, 100)).astype(np.float32)
        # Clip to ensure no extreme values that might be interpreted as saturation
        sci_data = np.clip(sci_data, 0, 200)

        # Create a header
        sci_hdr = {}

        config = {
            "keyword": "SATURATE",
            "fallback_level": 65000.0,
        }

        saturation_level, sat_method_used, mask = detect_saturated_pixels(sci_data, sci_hdr, config)

        # Check that we got a result
        self.assertIsNotNone(saturation_level)
        self.assertIsNotNone(sat_method_used)
        self.assertIsNotNone(mask)

        # With no saturation present, guarded fallback should stay high enough
        # that no pixels are marked as saturated.
        self.assertGreaterEqual(saturation_level, 65000.0)
        self.assertEqual(sat_method_used, "default guarded fallback")
        self.assertEqual(np.sum(mask), 0)

    def test_sparse_repeated_plateau_is_not_moved_by_one_outlier(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:8] = 50000.0
        data.flat[8] = 65000.0

        level, method, mask = detect_saturated_pixels(data, {}, self.config)

        self.assertEqual(level, 50000.0)
        self.assertEqual(method, "plateau-tail fallback")
        self.assertEqual(np.count_nonzero(mask), 9)

    def test_fallback_selects_the_highest_qualifying_repeated_plateau(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:9] = 50000.0
        data.flat[9:17] = 60000.0
        data.flat[17] = 65000.0

        level, method, mask = detect_saturated_pixels(data, {}, self.config)

        self.assertEqual(level, 60000.0)
        self.assertEqual(method, "plateau-tail fallback")
        self.assertEqual(np.count_nonzero(mask), 9)

    def test_smooth_upper_tail_is_not_a_saturation_plateau(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:16] = np.linspace(49000.0, 64000.0, 16)

        level, method, mask = detect_saturated_pixels(data, {}, self.config)

        self.assertEqual(level, 65000.0)
        self.assertEqual(method, "default guarded fallback")
        self.assertFalse(mask.any())

    def test_isolated_upper_tail_outlier_is_not_a_saturation_plateau(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[0] = 64000.0

        level, method, mask = detect_saturated_pixels(data, {}, self.config)

        self.assertEqual(level, 65000.0)
        self.assertEqual(method, "default guarded fallback")
        self.assertFalse(mask.any())

    def test_plateau_smaller_than_minimum_repetition_is_ignored(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:7] = 50000.0
        data.flat[7] = 64000.0

        level, method, mask = detect_saturated_pixels(data, {}, self.config)

        self.assertEqual(level, 65000.0)
        self.assertEqual(method, "default guarded fallback")
        self.assertFalse(mask.any())

    def test_min_tail_pixels_requires_a_strict_positive_integer(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:8] = 50000.0
        data.flat[8] = 65000.0

        for value in (0, -1, True, False, 8.0, 8.5, "8"):
            with self.subTest(value=value):
                config = {
                    **self.config,
                    "histogram_params": {**self.config["histogram_params"], "min_tail_pixels": value},
                }
                with self.assertRaisesRegex(ValueError, "min_tail_pixels"):
                    detect_saturated_pixels(data, {}, config)

    def test_invalid_min_tail_pixels_is_rejected_without_finite_data(self):
        data = np.full((4, 4), np.nan, dtype=np.float32)
        config = {
            **self.config,
            "histogram_params": {**self.config["histogram_params"], "min_tail_pixels": 0},
        }

        with self.assertRaisesRegex(ValueError, "min_tail_pixels"):
            detect_saturated_pixels(data, {}, config)

    def test_valid_header_precedes_sparse_plateau_fallback(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:8] = 50000.0
        data.flat[8] = 65000.0

        level, method, mask = detect_saturated_pixels(data, {"SATURATE": 62000.0}, self.config)

        self.assertEqual(level, 62000.0)
        self.assertEqual(method, "header advisory fallback")
        self.assertEqual(np.count_nonzero(mask), 1)

    def test_well_supported_plateau_precedes_nearby_valid_header(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:20] = 64750.0
        config = {
            **self.config,
            "histogram_params": {**self.config["histogram_params"], "hist_max_adu": 40000.0},
        }

        level, method, mask = detect_saturated_pixels(data, {"SATURATE": 65000.0}, config)

        self.assertEqual(level, 64750.0)
        self.assertEqual(method, "plateau-tail fallback")
        self.assertEqual(np.count_nonzero(mask), 20)

    def test_invalid_header_does_not_override_sparse_plateau(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        data.flat[:8] = 50000.0
        data.flat[8] = 65000.0

        level, method, mask = detect_saturated_pixels(data, {"SATURATE": "invalid"}, self.config)

        self.assertEqual(level, 50000.0)
        self.assertEqual(method, "plateau-tail fallback")
        self.assertEqual(np.count_nonzero(mask), 9)


class TestGrowBleedTrails(unittest.TestCase):
    def setUp(self):
        self.shape = (100, 100)
        self.sci_data = np.zeros(self.shape, dtype=np.float32)
        self.sat_mask = np.zeros(self.shape, dtype=bool)
        self.sky_map = np.zeros(self.shape, dtype=np.float32)
        self.bkg_rms_map = np.full(self.shape, 10.0, dtype=np.float32)
        self.config = {
            "mask_bleed_trails": True,
            "bleed_thresh_sigma": 5.0,
            "bleed_grow_vertical": 10,
            "bleed_grow_horizontal": 0,
        }

    @staticmethod
    def _flat_fielded_field(seed=3):
        """A star field whose bright stars are clipped at 65535 ADU before the division by the flat."""
        rng = np.random.default_rng(seed)
        yy, xx = np.mgrid[:600, :600]
        raw = np.full((600, 600), 3000.0)
        for flux, y, x in zip(rng.uniform(5e3, 2e5, 60), *rng.uniform(10, 590, (2, 60)), strict=True):
            raw += flux * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 2.5**2))
        raw += rng.normal(0, 50, raw.shape)
        clipped = raw >= 65535
        flat = 1 + 0.02 * np.sin(xx / 60) * np.cos(yy / 80)
        return (np.minimum(raw, 65535) / flat).astype(np.float32), clipped

    def test_saturated_pixels_that_the_flat_spread_are_all_found(self):
        data, clipped = self._flat_fielded_field()
        # The archive clips the image again and writes that level as SATURATE.
        level = np.percentile(data[clipped], 40)
        data = np.minimum(data, level).astype(np.float32)
        yy, xx = np.mgrid[: data.shape[0], : data.shape[1]]
        sky = 3000 + 200 * np.sin(xx / 100) + 200 * np.cos(yy / 100)
        for name, image in (("with its sky", data), ("sky subtracted", (data - sky).astype(np.float32))):
            with self.subTest(name):
                _, _, mask = detect_saturated_pixels(image, {"SATURATE": level}, section_config("saturation"))
                self.assertGreater(np.mean(mask[clipped]), 0.99)
                self.assertGreater(np.min(data[mask]), 0.85 * 65535)

    def test_the_wings_of_bright_stars_are_no_pile_up(self):
        values = 65535.0 * np.random.default_rng(5).power(0.2, 200_000)  # ever fewer pixels up to full scale
        values = values[values < 60_000].astype(np.float32)
        self.assertIsNone(_pile_up_start(values, 65535.0, section_config("saturation")["histogram_params"]))

    def test_a_sky_near_full_scale_is_no_pile_up(self):
        sky = np.random.default_rng(6).normal(55_000, 200, 40_000).astype(np.float32)
        self.assertIsNone(_pile_up_start(sky, 65535.0, section_config("saturation")["histogram_params"]))

    def test_one_hot_pixel_does_not_switch_the_level_of_the_header_off(self):
        data = np.random.default_rng(7).normal(1000, 10, (200, 200)).astype(np.float32)
        data[50:55, 60:90] = 20_000.0
        for hot in (0, 28_000, 1e6):
            with self.subTest(hot=hot):
                data[150, 150] = hot
                level, _, mask = detect_saturated_pixels(data, {"SATURATE": 20_000.0}, section_config("saturation"))
                self.assertLessEqual(level, 20_000.0)
                self.assertTrue(mask[50:55, 60:90].all())
                self.assertEqual(np.count_nonzero(mask), 150 + (hot > 0))

    def test_grow_bleed_trails_disabled(self):
        """Test that no growth occurs when mask_bleed_trails is False."""
        self.config["mask_bleed_trails"] = False
        self.sat_mask[50, 50] = True
        self.sci_data[50, 50] = 60000.0
        # Set values that would normally trigger growth
        self.sci_data[40:60, 50] = 1000.0

        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)
        np.testing.assert_array_equal(mask, self.sat_mask)

    def test_grow_bleed_trails_basic_vertical(self):
        """Test basic vertical growth of bleed trails."""
        self.sat_mask[50, 50] = True
        self.sci_data[50, 50] = 60000.0

        # Create a trail: pixels 45 to 55 in column 50 are above threshold
        # Threshold is 0 + 5 * 10 = 50
        self.sci_data[45:56, 50] = 100.0

        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)

        # Should have grown to cover 45:56
        expected_indices = np.arange(45, 56)
        self.assertTrue(np.all(mask[expected_indices, 50]))
        # Check that it didn't grow further (max_grow is 10, but trail ends at 45/55)
        self.assertFalse(mask[44, 50])
        self.assertFalse(mask[56, 50])

    def test_grow_bleed_trails_threshold_stop(self):
        """Test that growth stops when pixel values hit the background threshold."""
        self.sat_mask[50, 50] = True
        self.sci_data[50, 50] = 60000.0

        # Threshold = 0 + 5 * 10 = 50
        # Set pixels above threshold until 48 and 52
        self.sci_data[48:53, 50] = 100.0
        # Pixels 47 and 53 are at background level (0)
        self.sci_data[47, 50] = 0.0
        self.sci_data[53, 50] = 0.0

        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)

        self.assertTrue(np.all(mask[48:53, 50]))
        self.assertFalse(mask[47, 50])
        self.assertFalse(mask[53, 50])

    def test_grow_bleed_trails_max_grow_limit(self):
        """Test that growth is limited by bleed_grow_vertical."""
        self.config["bleed_grow_vertical"] = 5
        self.sat_mask[50, 50] = True
        self.sci_data[50, 50] = 60000.0

        # Trail extends very far
        self.sci_data[:, 50] = 100.0

        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)

        # Saturated core is at 50. Max grow 5 up and 5 down.
        # Should cover 45 to 55 inclusive (50-5=45, 50+5=55)
        self.assertTrue(np.all(mask[45:56, 50]))
        self.assertFalse(mask[44, 50])
        self.assertFalse(mask[56, 50])

    def test_grow_bleed_trails_horizontal_dilation(self):
        """Test that the mask is expanded horizontally."""
        self.config["bleed_grow_horizontal"] = 2
        self.sat_mask[50, 50] = True
        self.sci_data[50, 50] = 60000.0

        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)

        # Saturated pixel at (50, 50).
        # Horizontal dilation of 2 should mark (50, 48) to (50, 52)
        self.assertTrue(np.all(mask[50, 48:53]))
        self.assertFalse(mask[50, 47])
        self.assertFalse(mask[50, 53])

    def test_grow_bleed_trails_no_saturation(self):
        """Test behavior when there are no saturated pixels."""
        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)
        self.assertFalse(np.any(mask))

    def test_grow_bleed_trails_image_boundaries(self):
        """Test that growth handles image boundaries correctly."""
        # Top boundary
        self.sat_mask[0, 50] = True
        self.sci_data[0, 50] = 60000.0
        self.sci_data[1:10, 50] = 100.0

        # Bottom boundary
        self.sat_mask[99, 20] = True
        self.sci_data[99, 20] = 60000.0
        self.sci_data[90:99, 20] = 100.0

        mask = grow_bleed_trails(self.sci_data, self.sat_mask, self.sky_map, self.bkg_rms_map, self.config)

        # Check top growth (downwards)
        self.assertTrue(np.all(mask[0:10, 50]))
        # Check bottom growth (upwards)
        self.assertTrue(np.all(mask[90:100, 20]))

    def test_grow_bleed_trails_with_nonzero_sky(self):
        """Test bleed trail growth with realistic elevated sky background (e.g. 500 ADU)."""
        sky_map = np.full(self.shape, 500.0, dtype=np.float32)
        bkg_rms_map = np.full(self.shape, 10.0, dtype=np.float32)
        sci_data = np.full(self.shape, 500.0, dtype=np.float32)

        sat_mask = np.zeros(self.shape, dtype=bool)
        sat_mask[50, 50] = True
        sci_data[50, 50] = 60000.0

        # Bleed trail extending from row 45 to row 55 (flux 600 ADU > 500 + 5*10 = 550 ADU)
        sci_data[45:56, 50] = 600.0

        mask = grow_bleed_trails(sci_data, sat_mask, sky_map, bkg_rms_map, self.config)

        self.assertTrue(np.all(mask[45:56, 50]))
        # Outside the trail is at sky (500 ADU < 550 ADU), should not be masked
        self.assertFalse(mask[44, 50])
        self.assertFalse(mask[56, 50])


if __name__ == "__main__":
    unittest.main()
