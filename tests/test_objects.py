import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import sep

from weightmask.errors import StageFailure
from weightmask.objects import detect_objects


class TestObjects(unittest.TestCase):
    def setUp(self):
        # Create a small synthetic image
        self.shape = (100, 100)
        # Background is random noise around 0
        self.rng = np.random.default_rng(0)
        self.data_sub = self.rng.normal(0, 1.0, self.shape).astype(np.float32)
        self.bkg_rms_map = np.ones(self.shape, dtype=np.float32)
        self.existing_mask = np.zeros(self.shape, dtype=bool)

    def test_fixture_generation_preserves_global_rng_state(self):
        before = np.random.get_state()
        TestObjects().setUp()
        after = np.random.get_state()

        self.assertEqual(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def add_star(self, data, y, x, flux, radius):
        """Add a simple 2D Gaussian star."""
        Y, X = np.ogrid[: data.shape[0], : data.shape[1]]
        dist_sq = (X - x) ** 2 + (Y - y) ** 2
        # Use simple gaussian profile
        star = flux * np.exp(-dist_sq / (2.0 * radius**2))
        data += star

    def test_detect_objects_basic(self):
        """Test basic object detection without diffraction spikes or dynamic halos."""
        # Add a star at the center
        self.add_star(self.data_sub, 50, 50, flux=100.0, radius=2.0)

        config = {
            "extract_thresh": 3.0,
            "min_area": 5,
            "dynamic_halo_scaling": False,
            "spike_enable": False,
        }

        obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, config).added

        # Check that objects were detected
        self.assertTrue(np.sum(obj_mask) > 0)
        # The star is at (50, 50), so this pixel should be masked
        self.assertTrue(obj_mask[50, 50])
        # Background should not be masked
        self.assertFalse(obj_mask[10, 10])

    def test_an_object_larger_than_the_buffer_of_sep_is_found(self):
        limits = sep.get_extract_pixstack(), sep.get_sub_object_limit()
        sep.set_extract_pixstack(2000)
        self.addCleanup(sep.set_extract_pixstack, limits[0])
        self.data_sub[20:80, 20:80] += 50.0

        with self.assertRaisesRegex(Exception, "pixel buffer full"):
            sep.extract(self.data_sub, 3.0, err=self.bkg_rms_map)
        found = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, {}).added

        self.assertTrue(np.all(found[20:80, 20:80]))
        # The larger buffer costs memory in proportion, so it is not kept.
        self.assertEqual((sep.get_extract_pixstack(), sep.get_sub_object_limit()), (2000, limits[1]))

    def test_compact_seed_survives_empty_second_pass(self):
        data = np.zeros((64, 64), dtype=np.float32)
        data[30:35, 30:35] = 40.0
        config = {"spike_enable": False, "dynamic_halo_scaling": False}
        mask = detect_objects(data, np.ones_like(data), None, config).added
        self.assertTrue(mask[32, 32], "a seed swallowed by its ellipse is still an object")

    def test_empty_config_hands_off_an_elongated_source(self):
        data = np.zeros((120, 120), dtype=np.float32)
        data[58:62, 20:100] = 40.0
        handoff = detect_objects(data, np.ones_like(data), None, {}).handoff
        self.assertTrue(handoff[60, 60])

    def test_detect_objects_with_spikes(self):
        """Test detection with diffraction spike masking."""
        # Add a very bright star to trigger spike masking
        self.add_star(self.data_sub, 50, 50, flux=200000.0, radius=3.0)

        config = {
            "extract_thresh": 3.0,
            "min_area": 5,
            "dynamic_halo_scaling": False,
            "spike_enable": True,
            "spike_flux_thresh": 1e4,  # Lower threshold to ensure our star triggers it
            "spike_length_base": 20,
            "spike_width": 3,
        }

        obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, config).added

        self.assertTrue(np.sum(obj_mask) > 0)
        self.assertTrue(obj_mask[50, 50])

        # Check horizontal spike
        self.assertTrue(obj_mask[50, 50 + 15])
        self.assertTrue(obj_mask[50, 50 - 15])

        # Check vertical spike
        self.assertTrue(obj_mask[50 + 15, 50])
        self.assertTrue(obj_mask[50 - 15, 50])

    def test_detect_objects_dynamic_halo(self):
        """Test detection with dynamic halo scaling enabled."""
        # Add two stars, one bright, one faint
        self.add_star(self.data_sub, 25, 25, flux=1000.0, radius=2.0)
        self.add_star(self.data_sub, 75, 75, flux=20.0, radius=2.0)

        config = {
            "extract_thresh": 3.0,
            "min_area": 5,
            "dynamic_halo_scaling": True,
            "halo_brightness_factor": 0.5,
            "spike_enable": False,
        }

        obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, config).added

        self.assertTrue(np.sum(obj_mask) > 0)
        self.assertTrue(obj_mask[25, 25])
        self.assertTrue(obj_mask[75, 75])

    def test_detect_objects_capped_halo_growth(self):
        """Dynamic halo scaling should be capped by max_halo_multiplier."""
        self.add_star(self.data_sub, 50, 50, flux=50000.0, radius=2.0)

        config = {
            "extract_thresh": 3.0,
            "min_area": 5,
            "dynamic_halo_scaling": True,
            "halo_brightness_factor": 1.0,
            "max_halo_multiplier": 1.3,
            "ellipse_k": 2.0,
            "spike_enable": False,
        }

        obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, config).added

        self.assertTrue(obj_mask[50, 50])
        self.assertFalse(obj_mask[50, 70])

    def test_detect_objects_clutter_scaling(self):
        """Test adaptive thresholding in highly cluttered images."""
        # Create a highly cluttered image to trigger the mad_approx logic
        # We need tail_ratio > 3.0 and enough valid data
        rng = np.random.default_rng(1)
        cluttered_data = rng.normal(0, 1.0, (150, 150)).astype(np.float32)
        # Add many bright "clutter" pixels to create a fat tail
        clutter_indices_y = rng.integers(0, 150, 500)
        clutter_indices_x = rng.integers(0, 150, 500)
        cluttered_data[clutter_indices_y, clutter_indices_x] = 20.0

        bkg_rms = np.ones((150, 150), dtype=np.float32)

        config = {
            "extract_thresh": 3.0,
            "min_area": 5,
        }

        # This should trigger the "Clutter penalty" print statement
        obj_mask = detect_objects(cluttered_data, bkg_rms, None, config).added

        # As long as it doesn't crash and returns a boolean array, we are good
        self.assertIsInstance(obj_mask, np.ndarray)
        self.assertEqual(obj_mask.dtype, bool)
        self.assertEqual(obj_mask.shape, (150, 150))

    def test_detect_objects_empty_input(self):
        """Test behavior with no objects detected."""
        # Very high threshold, no stars
        config = {
            "extract_thresh": 100.0,
            "min_area": 5,
        }

        obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, config).added

        self.assertIsInstance(obj_mask, np.ndarray)
        self.assertEqual(obj_mask.dtype, bool)
        self.assertEqual(np.sum(obj_mask), 0)

    def test_detect_objects_empty_input_reports_no_error(self):
        """Zero detections is a normal outcome, not a failure.

        The returned mask was always correct here (all-False), which is why the
        existing empty-input test never caught this: an assignment left inside
        the `keep_objects` branch raised UnboundLocalError, the handler turned
        it into an empty mask, and only the spurious ERROR line revealed it.
        """
        config = {"extract_thresh": 100.0, "min_area": 5}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, config).added
        log = buf.getvalue()

        self.assertEqual(np.sum(obj_mask), 0)
        self.assertNotIn("ERROR", log)
        self.assertNotIn("failed", log)

    def test_detect_objects_with_existing_mask(self):
        """Test that already masked pixels are not included in the returned new mask."""
        self.add_star(self.data_sub, 50, 50, flux=100.0, radius=2.0)

        config = {
            "extract_thresh": 3.0,
            "min_area": 5,
        }

        # Mask the center pixel manually beforehand
        existing_mask = np.zeros(self.shape, dtype=bool)
        existing_mask[50, 50] = True

        obj_mask = detect_objects(self.data_sub, self.bkg_rms_map, existing_mask, config).added

        # The star is detected, but the center pixel shouldn't be in the *new* mask
        self.assertFalse(obj_mask[50, 50])
        # But pixels around it should be in the new mask
        self.assertTrue(obj_mask[50, 51] or obj_mask[51, 50])

    def test_detect_objects_handoff_elongated_sources(self):
        """Highly elongated detections should be left for the streak pipeline."""
        data_sub = np.zeros((120, 120), dtype=np.float32)
        data_sub[58:62, 20:100] = 40.0
        bkg_rms_map = np.ones_like(data_sub)

        mask = detect_objects(
            data_sub,
            bkg_rms_map,
            None,
            {
                "extract_thresh": 2.0,
                "min_area": 5,
                "max_elongation": 2.0,
                "handoff_elongated_to_streak": True,
                "spike_enable": False,
            },
        ).added

        self.assertFalse(np.any(mask))

    def test_detect_objects_exception_handling(self):
        data_sub = np.ones(10, dtype=np.float32)
        bkg_rms_map = np.ones(10, dtype=np.float32)

        with self.assertRaisesRegex(StageFailure, "objects.seed") as raised:
            detect_objects(data_sub, bkg_rms_map, None, {})

        self.assertEqual(raised.exception.stage, "objects.seed")

    def test_sep_main_failure_is_not_an_empty_detection(self):
        no_objects = np.empty(0, dtype=[(f, "f8") for f in ("x", "y", "a", "b", "theta", "flux", "npix")])
        nothing = no_objects, np.zeros(self.data_sub.shape, dtype=np.int32)

        with patch("weightmask.objects._run_sep_extract", side_effect=[nothing, OSError("main failure")]):
            with self.assertRaisesRegex(StageFailure, "objects.main") as raised:
                detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, {})

        self.assertEqual(raised.exception.stage, "objects.main")
        self.assertIsInstance(raised.exception.__cause__, OSError)

    def test_object_postprocessing_failure_is_not_an_empty_detection(self):
        objects = np.array(
            [(50.0, 50.0, 2.0, 2.0, 0.0, 100.0, 50)],
            dtype=[(f, "f8") for f in ("x", "y", "a", "b", "theta", "flux")] + [("npix", "i8")],
        )
        segmap = np.zeros(self.data_sub.shape, dtype=np.int32)

        with (
            patch("weightmask.objects._run_sep_extract", return_value=(objects, segmap)),
            patch("weightmask.objects._apply_vectorized_ellipse_mask", side_effect=ValueError("ellipse failure")),
        ):
            with self.assertRaisesRegex(StageFailure, "objects.postprocess") as raised:
                detect_objects(self.data_sub, self.bkg_rms_map, self.existing_mask, {})

        self.assertEqual(raised.exception.stage, "objects.postprocess")
        self.assertIsInstance(raised.exception.__cause__, ValueError)

    def test_detect_objects_happy_path_smoke(self):
        """Minimal happy-path smoke alongside PR #11 suite."""
        data_sub = np.zeros((100, 100), dtype=np.float32)
        bkg_rms_map = np.ones((100, 100), dtype=np.float32)
        data_sub[45:55, 45:55] = 100.0

        mask = detect_objects(data_sub, bkg_rms_map, None, {"extract_thresh": 3.0}).added

        self.assertEqual(mask.shape, data_sub.shape)
        self.assertTrue(np.any(mask))
        self.assertEqual(mask.dtype, bool)


if __name__ == "__main__":
    unittest.main()
