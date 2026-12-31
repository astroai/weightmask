import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import fitsio
import numpy as np
from scipy.ndimage import median_filter, uniform_filter

from weightmask import QUALITY_BITS
from weightmask.bad import (
    _detect_bad_pixels_local,
    compute_flat_bad_mask,
    detect_bad_columns,
    detect_dark_hot_pixels,
)
from weightmask.config import default_config
from weightmask.mef import process_all_hdus
from weightmask.process import process_image
from weightmask.satur import detect_saturated_pixels


def _gaussian_column(shape, column, fwhm):
    """A trail along the columns with a peak of 1."""
    return np.exp(-4.0 * np.log(2.0) * ((np.arange(shape[1]) - column) / fwhm) ** 2) * np.ones((shape[0], 1))


class TestBadPixels(unittest.TestCase):
    def test_detect_bad_pixels_with_flat_data(self):
        """Test bad pixel detection with realistic flat field data."""
        # Create test flat field data
        flat_data = np.ones((100, 100), dtype=np.float32)

        # Add some bad pixels
        flat_data[10, 10] = 0.3  # Below threshold
        flat_data[20, 20] = 2.5  # Above threshold
        flat_data[30, 30] = np.nan  # NaN value
        flat_data[40, 40] = np.inf  # Inf value

        config = {"local_low_thresh": 0.5, "local_high_thresh": 2.0, "col_enable": False}

        mask = compute_flat_bad_mask(flat_data, config)

        # Check that bad pixels are correctly identified
        self.assertTrue(mask[10, 10])  # Low value
        self.assertTrue(mask[20, 20])  # High value
        self.assertTrue(mask[30, 30])  # NaN
        self.assertTrue(mask[40, 40])  # Inf
        self.assertFalse(mask[50, 50])  # Normal pixel

    def test_detect_bad_pixels_column_detection(self):
        """Test bad column detection."""
        flat_data = np.ones((100, 100), dtype=np.float32)

        # Create a bad column (low variance)
        flat_data[:, 50] = 0.1

        config = {
            "local_low_thresh": 0.5,
            "local_high_thresh": 2.0,
            "col_enable": True,
            "col_deriv_sigma": 5.0,
            "col_dead_thresh": 0.1,
        }

        mask = compute_flat_bad_mask(flat_data, config)

        # Check that the bad column is identified
        self.assertTrue(np.all(mask[:, 50]))

    def test_detect_bad_pixels_no_finite_data(self):
        """Test bad pixel detection with no finite data."""
        flat_data = np.full((100, 100), np.nan, dtype=np.float32)

        config = {"local_low_thresh": 0.5, "local_high_thresh": 2.0, "col_enable": False}

        mask = compute_flat_bad_mask(flat_data, config)

        # No usable flat response means every pixel is bad.
        self.assertTrue(mask.all())

    def test_nonfinite_flat_tiles_remain_bad(self):
        flat = np.ones((8, 8), dtype=np.float32)
        flat[:4, :4] = np.inf
        mask = compute_flat_bad_mask(flat, {"col_enable": False}, tile_size=4)
        self.assertTrue(mask[:4, :4].all())
        self.assertFalse(mask[4:, 4:].any())

    def test_tiled_local_mask_matches_full_mask_near_tile_boundaries(self):
        y, x = np.mgrid[:48, :48]
        flat = (1.0 + 0.001 * x + 0.002 * y).astype(np.float32)
        defects = np.zeros(flat.shape, dtype=bool)
        for rows, columns in (
            (slice(5, 8), slice(13, 16)),
            (slice(20, 23), slice(16, 19)),
            (slice(13, 16), slice(5, 8)),
            (slice(16, 19), slice(24, 27)),
        ):
            flat[rows, columns] = 0.2
            defects[rows, columns] = True
        config = {
            "local_filter_size": 5,
            "local_low_thresh": 0.5,
            "local_high_thresh": 2.0,
            "col_enable": False,
        }

        full = compute_flat_bad_mask(flat, config)

        self.assertTrue(full[defects].all())
        for tile_size in (8, 16, 24):
            with self.subTest(tile_size=tile_size):
                tiled = compute_flat_bad_mask(flat, config, tile_size=tile_size)
                np.testing.assert_array_equal(tiled, full)

    def test_tiled_column_statistics_cover_the_full_hdu(self):
        flat = np.ones((64, 64), dtype=np.float32)
        flat[:40, 31] = 0.2
        config = {
            "local_low_thresh": 1e-6,
            "local_high_thresh": 10.0,
            "col_enable": True,
            "col_deriv_sigma": 3.0,
            "col_dead_thresh": 0.5,
        }

        full = compute_flat_bad_mask(flat, config)

        self.assertTrue(full[:, 31].all())
        for tile_size in (8, 16, 32):
            with self.subTest(tile_size=tile_size):
                tiled = compute_flat_bad_mask(flat, config, tile_size=tile_size)
                np.testing.assert_array_equal(tiled, full)

    def test_bad_column_derivative_is_attributed_to_the_deviating_column(self):
        flat = np.broadcast_to(np.linspace(0.9, 1.1, 96, dtype=np.float32), (64, 96)).copy()
        flat[:, 47] = 1.8
        config = {
            "local_low_thresh": 1e-6,
            "local_high_thresh": 10.0,
            "col_enable": True,
            "col_deriv_sigma": 5.0,
            "col_dead_thresh": 0.0,
        }

        mask = compute_flat_bad_mask(flat, config)

        self.assertTrue(mask[:, 47].all())
        self.assertFalse(mask[:, :47].any())
        self.assertFalse(mask[:, 48:].any())

    def test_bad_column_attribution_handles_adjacent_and_edge_defects(self):
        config = {
            "local_low_thresh": 1e-6,
            "local_high_thresh": 10.0,
            "col_enable": True,
            "col_deriv_sigma": 5.0,
            "col_dead_thresh": 0.0,
        }
        for columns, value in (((0,), 1.8), ((95,), 0.2), ((47, 48), 1.8)):
            with self.subTest(columns=columns):
                flat = np.broadcast_to(np.linspace(0.9, 1.1, 96, dtype=np.float32), (64, 96)).copy()
                flat[:, columns] = value
                expected = np.zeros(flat.shape, dtype=bool)
                expected[:, columns] = True

                mask = compute_flat_bad_mask(flat, config)

                np.testing.assert_array_equal(mask, expected)

    def test_tiled_local_filter_working_set_is_limited_to_core_plus_halo(self):
        shapes = []

        def recording_filter(values, *args, **kwargs):
            shapes.append(values.shape)
            return uniform_filter(values, *args, **kwargs)

        flat = np.ones((48, 48), dtype=np.float32)
        config = {"local_filter_size": 5, "col_enable": False}
        with patch("weightmask.bad.uniform_filter", side_effect=recording_filter):
            compute_flat_bad_mask(flat, config, tile_size=16)

        self.assertIn((20, 20), shapes)
        self.assertTrue(all(height <= 20 and width <= 20 for height, width in shapes))

    def test_local_ratio_mask_equals_the_full_median_filter(self):
        rng = np.random.default_rng(5)
        for size in (1, 4, 15):
            for scatter in (0.01, 0.4):
                flat = rng.normal(1.0, scatter, (60, 83)) * np.linspace(0.4, 1.6, 83)
                defects = rng.random(flat.shape)
                flat[defects < 0.03] *= 0.45
                flat[(defects > 0.03) & (defects < 0.05)] *= 2.2
                flat[(defects > 0.05) & (defects < 0.06)] = 0.0
                flat[(defects > 0.06) & (defects < 0.07)] = np.nan
                flat[:, 20:30] = 0.0
                flat = flat.astype(np.float32)
                level = float(np.nanmedian(flat))
                local = median_filter(np.where(np.isfinite(flat), flat, np.float32(level)), size=size)
                local[local <= 0] = 1e-6
                ratio = flat / local
                expected = ~np.isfinite(flat) | (flat <= 0) | (ratio <= 0.5) | (ratio >= 2.0)
                config = {"local_filter_size": size, "local_low_thresh": 0.5, "local_high_thresh": 2.0}

                with self.subTest(size=size, scatter=scatter):
                    np.testing.assert_array_equal(_detect_bad_pixels_local(flat, config, level), expected)

    def test_tiled_mask_allocates_only_one_full_hdu_boolean_array(self):
        flat = np.ones((48, 64), dtype=np.float32)
        original_zeros = np.zeros
        full_hdu_boolean_allocations = []

        def recording_zeros(shape, *args, **kwargs):
            dtype = kwargs.get("dtype", args[0] if args else float)
            allocation_shape = (shape,) if np.isscalar(shape) else tuple(shape)
            if allocation_shape == flat.shape and np.dtype(dtype) == np.dtype(bool):
                full_hdu_boolean_allocations.append(allocation_shape)
            return original_zeros(shape, *args, **kwargs)

        with patch("weightmask.bad.np.zeros", side_effect=recording_zeros):
            compute_flat_bad_mask(flat, {"local_filter_size": 5}, tile_size=16)

        self.assertEqual(full_hdu_boolean_allocations, [flat.shape])

    def test_detect_bad_pixels_empty_config(self):
        """Test bad pixel detection with empty configuration."""
        flat_data = np.ones((100, 100), dtype=np.float32)
        flat_data[10, 10] = 0.3

        config = {}

        mask = compute_flat_bad_mask(flat_data, config)

        # Should use default thresholds
        self.assertTrue(mask[10, 10])

    def test_nonfinite_science_has_no_data_and_zero_weight(self):
        data = np.random.default_rng(0).normal(100, 2, (32, 32)).astype(np.float32)
        data[0, :3] = [np.nan, np.inf, -np.inf]
        config = {
            "cosmic_ray": {"niter": 0, "faint_cr": {"enable": False}},
            "sep_background": {"iterations": 1},
            "sep_objects": {"extract_thresh": 1e6},
            "saturation": {"mask_bleed_trails": False},
        }
        mask, ivar, weight, _confidence, _sky, info = process_image(data, {}, None, config)
        self.assertTrue(np.all(mask[0, :3] & QUALITY_BITS["NO_DATA"]))
        self.assertTrue(info["individual_masks"]["nodata"][0, :3].all())
        self.assertTrue(np.all(weight[0, :3] == 0))
        self.assertTrue(np.isfinite(ivar).all())
        self.assertGreater(weight[16, 16], 0)

    def test_science_requires_a_nonempty_image(self):
        for data in (np.array(1), np.zeros(3), np.zeros((0, 3)), np.zeros((2, 2, 2))):
            with self.subTest(shape=data.shape), self.assertRaisesRegex(ValueError, "nonempty 2-D"):
                process_image(data, {}, None, {})

    def test_integer_science_preserves_saturation_full_scale(self):
        config = default_config()
        config["saturation"]["mask_bleed_trails"] = False
        config["cosmic_ray"] = {"niter": 0, "faint_cr": {"enable": False}}
        config["sep_background"]["iterations"] = 0
        config["streak_masking"]["enable"] = False
        for dtype in (np.uint8, np.int16, np.uint16):
            with self.subTest(dtype=dtype):
                data = np.full((32, 32), 100, dtype=dtype)
                data[10:20, 10:20] = np.iinfo(dtype).max
                expected_level, expected_method, expected_mask = detect_saturated_pixels(data, {}, config["saturation"])
                self.assertEqual(np.count_nonzero(expected_mask), 100)
                mask, _ivar, weight, _confidence, _sky, info = process_image(data, {}, None, config)
                np.testing.assert_array_equal((mask & QUALITY_BITS["SAT"]) != 0, expected_mask)
                self.assertEqual(info["SAT_LVL"], expected_level)
                self.assertEqual(info["SAT_METH"], expected_method)
                self.assertTrue(np.all(weight[expected_mask] == 0))

    def test_float32_pipeline_saturation_matches_direct_detection(self):
        config = default_config()
        config["saturation"]["mask_bleed_trails"] = False
        config["cosmic_ray"] = {"niter": 0, "faint_cr": {"enable": False}}
        config["sep_background"]["iterations"] = 0
        config["streak_masking"]["enable"] = False
        data = np.random.default_rng(0).normal(100.0, 2.0, (32, 32)).astype(np.float32)
        data[10:20, 10:20] = 65535.0
        expected_level, expected_method, expected_mask = detect_saturated_pixels(data, {}, config["saturation"])
        mask, _ivar, _weight, _confidence, _sky, info = process_image(data, {}, None, config)
        np.testing.assert_array_equal((mask & QUALITY_BITS["SAT"]) != 0, expected_mask)
        self.assertEqual(info["SAT_LVL"], expected_level)
        self.assertEqual(info["SAT_METH"], expected_method)

    def test_integer_bad_masks_are_pixel_masks(self):
        data = np.random.default_rng(0).normal(100, 2, (32, 32)).astype(np.float32)
        supplied = np.zeros(data.shape, dtype=np.uint8)
        supplied[5, 5] = 1
        original = supplied.copy()
        config = {
            "cosmic_ray": {"niter": 0, "faint_cr": {"enable": False}},
            "sep_background": {"iterations": 0},
            "saturation": {"mask_bleed_trails": False},
        }
        for name in ("bad_mask", "badpix_mask"):
            with self.subTest(name=name):
                mask, _ivar, weight, _confidence, _sky, info = process_image(data, {}, None, config, **{name: supplied})
                np.testing.assert_array_equal(info["individual_masks"]["bad"], supplied.astype(bool))
                self.assertEqual(weight[5, 5], 0)
                self.assertGreater(weight[16, 16], 0)
                np.testing.assert_array_equal(supplied, original)
                self.assertEqual(mask.shape, supplied.shape)

    def test_bad_mask_shape_must_match_science(self):
        for name in ("bad_mask", "badpix_mask"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "mask shape"):
                process_image(np.ones((32, 32)), {}, None, {}, **{name: np.zeros(32, dtype=bool)})

    def test_zero_dark_only_masks_positive_hot_pixels(self):
        with TemporaryDirectory() as directory:
            science_path, dark_path = (str(Path(directory) / name) for name in ("science.fits", "dark.fits"))
            image = np.ones((32, 32), dtype=np.float32)
            fitsio.write(science_path, image)
            for hot in (False, True):
                dark = np.zeros_like(image)
                if hot:
                    dark[5, 5] = 100
                fitsio.write(dark_path, dark, clobber=True)
                with fitsio.FITS(science_path) as science, fitsio.FITS(dark_path) as dark_hdul:
                    with patch("weightmask.mef.process_hdu", side_effect=RuntimeError("skip")) as process:
                        process_all_hdus(
                            [0],
                            science,
                            None,
                            {},
                            {},
                            hdul_dark=dark_hdul,
                            max_workers=1,
                        )
                actual = process.call_args.kwargs["extra_bad_mask"]
                expected = np.zeros(image.shape, dtype=bool)
                expected[5, 5] = hot
                np.testing.assert_array_equal(actual, expected)

    def test_dark_hot_mask_ignores_pedestal_and_flags_nonfinite_values(self):
        data = np.random.default_rng(0).normal(0, 1, (32, 32)).astype(np.float32)
        data[5, 5] = 100
        data[3, 3] = np.nan
        expected = np.zeros(data.shape, dtype=bool)
        expected[5, 5] = expected[3, 3] = True
        for pedestal in (0, 100, -100):
            np.testing.assert_array_equal(detect_dark_hot_pixels(data + pedestal, {}), expected)

    def test_a_dark_in_whole_numbers_with_little_noise_is_not_all_hot(self):
        # More than half of the pixels hold one value, so that the median deviation is 0.
        rng = np.random.default_rng(1)
        for noise, step in ((0.0, 1.0), (0.3, 1.0), (0.6, 1.0), (0.3, 0.01), (0.6, 0.01)):
            with self.subTest(noise=noise, step=step):
                dark = (step * np.rint(rng.normal(300.0, noise, (256, 256)))).astype(np.float32)
                dark[100, 50] += 20 * step
                self.assertEqual(np.argwhere(detect_dark_hot_pixels(dark, {})).tolist(), [[100, 50]])

    def test_dark_configuration_rejects_unknown_keys_and_invalid_sigma(self):
        for config in (
            {"col_enable": True},
            {"hot_sigma": 0},
            {"hot_sigma": np.nan},
            {"hot_sigma": np.inf},
            {"hot_sigma": True},
            {"hot_sigma": False},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                detect_dark_hot_pixels(np.zeros((8, 8)), config)


class TestBadColumnsInTheImage(unittest.TestCase):
    """Columns at twice the sky, with ordinary neighbours, as in MegaCam exposure 2501491p."""

    SHAPE = (1000, 300)

    def _found(self, signal, masked=None, noise=1.0, **config):
        data = np.random.default_rng(2).normal(0.0, noise, self.SHAPE) + noise * signal
        masked = np.zeros(self.SHAPE, dtype=bool) if masked is None else masked
        rms = np.full(self.SHAPE, noise, dtype=np.float32)
        return detect_bad_columns(data.astype(np.float32), rms, masked, config)

    def test_a_stretch_is_found_from_its_first_to_its_last_row(self):
        for level in (26.0, 8.0, -30.0):
            for columns in (slice(100, 101), slice(100, 102), slice(0, 1), slice(299, 300)):
                for rows in (slice(0, 1000), slice(333, 777), slice(700, 1000)):
                    with self.subTest(level=level, columns=columns, rows=rows):
                        signal = np.zeros(self.SHAPE)
                        signal[rows, columns] = level
                        found = self._found(signal, noise=25.0)
                        self.assertGreater(np.mean(found[rows, columns]), 0.98)
                        self.assertLess(np.count_nonzero(found[signal == 0]), 16)

    def test_a_dark_column_beside_a_bright_one_is_found(self):
        # The charge that one column lacks is in the next: MegaCam 2785842p, CCD 27, -65 and 33 sky RMS.
        for levels in ((-65.0, 33.0), (33.0, -65.0), (-26.0, 6.0)):
            with self.subTest(levels=levels):
                signal = np.zeros(self.SHAPE)
                signal[300:, 100:102] = levels
                found = self._found(signal)
                self.assertGreater(np.mean(found[300:, 100:102]), 0.98)
                self.assertLess(np.count_nonzero(found[signal == 0]), 16)

    def test_columns_on_both_sides_of_a_blanked_one_are_found(self):
        signal, masked = np.zeros(self.SHAPE), np.zeros(self.SHAPE, dtype=bool)
        signal[:, 99:102] = 26.0
        masked[:, 100] = True
        found = self._found(signal, masked)
        self.assertTrue(np.all(found[:, [99, 101]]))
        self.assertEqual(np.count_nonzero(found), 2 * self.SHAPE[0])

    def test_light_is_wider_than_a_bad_column(self):
        for fwhm in (2.0, 3.0, 6.0):
            for column in (150.0, 150.5):
                with self.subTest(fwhm=fwhm, column=column):
                    self.assertFalse(np.any(self._found(300.0 * _gaussian_column(self.SHAPE, column, fwhm))))

    def test_faint_short_or_unmeasured_columns_are_left_alone(self):
        signal = np.zeros(self.SHAPE)
        signal[:, 100] = 3.0
        signal[400:460, 200] = 50.0
        self.assertFalse(np.any(self._found(signal)))
        signal[:, 100] = 26.0
        self.assertTrue(np.any(self._found(signal)))
        self.assertFalse(np.any(self._found(signal, sigma=0)))
        self.assertFalse(np.any(self._found(signal, np.ones(self.SHAPE, dtype=bool))))
        no_rms = np.full(self.SHAPE, np.inf, dtype=np.float32)
        self.assertFalse(np.any(detect_bad_columns(signal, no_rms, np.zeros(self.SHAPE, dtype=bool), {})))
        self.assertFalse(np.any(detect_bad_columns(np.ones((50, 50)), np.ones((50, 50)), np.zeros((50, 50), bool), {})))

    def test_a_long_column_needs_less(self):
        # A column of zeros is only 4 sky RMS deep where the sky is faint, as in the u band.
        rows = 3000
        rng = np.random.default_rng(3)
        for level, columns, length, seen in (
            (-4.0, slice(80, 81), 3000, True),
            (1.6, slice(80, 82), 2200, True),
            (4.0, slice(80, 81), 700, False),
            (0.8, slice(80, 81), 3000, False),
        ):
            with self.subTest(level=level, length=length):
                data = rng.normal(0.0, 1.0, (rows, 200)).astype(np.float32)
                data[rows - length :, columns] += level
                found = detect_bad_columns(data, np.ones_like(data), np.zeros(data.shape, dtype=bool), {})
                self.assertEqual(np.mean(found[rows - length :, columns]) > 0.95, seen)
                self.assertLess(np.count_nonzero(found[:, 90:]) + np.count_nonzero(found[:, :80]), 1)
                self.assertLess(np.count_nonzero(found[: rows - length]), 100)

    def test_a_faint_trail_along_the_columns_is_no_bad_column(self):
        noise = np.random.default_rng(3).normal(0.0, 1.0, (3000, 200)).astype(np.float32)
        for fwhm in (2.0, 3.0, 6.0):
            for column in (80.0, 80.5):
                for peak in (1.5, 4.0, 30.0):
                    with self.subTest(fwhm=fwhm, column=column, peak=peak):
                        data = noise + (peak * _gaussian_column((3000, 200), column, fwhm)).astype(np.float32)
                        self.assertFalse(
                            np.any(detect_bad_columns(data, np.ones_like(data), np.zeros(data.shape, dtype=bool), {}))
                        )

    def test_the_column_is_bad_and_its_neighbours_keep_their_weight(self):
        data = np.random.default_rng(6).normal(600.0, 20.0, self.SHAPE).astype(np.float32)
        data[200:, 120] += 600.0
        given = np.zeros(self.SHAPE, dtype=bool)
        mask, _ivar, weight, _confidence, _sky, info = process_image(
            data, {"GAIN": 1.6, "RDNOISE": 5.0, "SATURATE": 65535.0}, None, {}, bad_mask=given
        )
        column = np.zeros(self.SHAPE, dtype=bool)
        column[200:, 120] = True
        self.assertGreater(np.mean((mask[column] & QUALITY_BITS["BAD"]) > 0), 0.99)
        self.assertGreater(np.mean(weight[column] == 0), 0.99)
        self.assertFalse(np.any(mask & QUALITY_BITS["STREAK"]))
        self.assertGreater(np.mean(weight[200:, [119, 121]] > 0), 0.99)
        self.assertTrue(np.all(info["individual_masks"]["bad"] == ((mask & QUALITY_BITS["BAD"]) > 0)))
        self.assertFalse(np.any(given), "the caller's mask is left alone")


if __name__ == "__main__":
    unittest.main()
