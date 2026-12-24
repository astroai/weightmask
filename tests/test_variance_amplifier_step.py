"""The step between a CCD's two amplifiers stays out of the variance.

A flat in counts carries the ratio of the two amplifiers' true gains. The noise of
the calibrated sky does not, because dividing by that flat evens the gains out. So
``gain * flat``, the electrons behind one calibrated ADU, must be continuous where
the amplifiers meet, whatever the header says about the gains.
"""

import unittest
from unittest.mock import patch

import numpy as np
from astropy.stats import mad_std

from weightmask.config import default_config
from weightmask.process import process_image
from weightmask.variance import amplifier_gain_map, amplifier_offsets, amplifier_sections, level_amplifiers

SHAPE = (300, 400)
SIDE_BY_SIDE = ((0, 300, 0, 200), (0, 300, 200, 400))
# ccd00 of a CFHT MegaCam exposure: mosaic coordinates in DETSEC, this HDU's pixels in DSEC.
MEGACAM = {
    "GAIN": 1.585,
    "GAINA": 1.54,
    "GAINB": 1.63,
    "RDNOISE": 5,
    "DETSECA": "[4160:3137,19351:14740]",
    "DETSECB": "[2113:3136,19351:14740]",
    "DSECA": "[33:1056,1:4612]",
    "DSECB": "[1057:2080,1:4612]",
}


def _light(shape):
    """A smooth illumination that falls by 10% toward the corners."""
    y, x = np.mgrid[-1 : 1 : shape[0] * 1j, -1 : 1 : shape[1] * 1j]
    return (1 - 0.05 * (x**2 + y**2)).astype(np.float32)


def _seam_ratio(plane, column):
    return float(np.median(plane[:, column - 10 : column]) / np.median(plane[:, column : column + 10]))


class TestSections(unittest.TestCase):
    def test_megacam_sections_are_the_local_ones(self):
        self.assertEqual(amplifier_sections(MEGACAM, (4644, 2112)), ((0, 4612, 32, 1056), (0, 4612, 1056, 2080)))

    def test_megacam_sections_make_no_gain_map(self):
        self.assertIsNone(amplifier_gain_map(MEGACAM, (4644, 2112), fallback=1.585))

    def test_sections_do_not_need_the_gains(self):
        header = {"DATASECA": "[1:200,1:300]", "DATASECB": "[201:400,1:300]"}
        self.assertEqual(amplifier_sections(header, SHAPE), SIDE_BY_SIDE)

    def test_no_header_or_no_section_gives_none(self):
        for header in (None, 5, {}, {"DSECA": "[1:200,1:300]"}):
            with self.subTest(header=header):
                self.assertIsNone(amplifier_sections(header, SHAPE))


class TestLeveling(unittest.TestCase):
    def setUp(self):
        self.light = _light(SHAPE)
        self.flat = self.light.copy()
        self.flat[:, 200:] /= 1.06  # the right amplifier has 6% more electrons per ADU

    def test_the_step_goes_and_the_shape_stays(self):
        leveled = level_amplifiers(self.flat, SIDE_BY_SIDE)
        self.assertAlmostEqual(_seam_ratio(self.flat, 200), 1.06, delta=0.002)
        np.testing.assert_allclose(leveled, self.light * 1.06**-0.5, rtol=1e-3)

    def test_the_input_is_not_modified(self):
        before = self.flat.copy()
        level_amplifiers(self.flat, SIDE_BY_SIDE)
        np.testing.assert_array_equal(self.flat, before)

    def test_the_order_of_the_sections_does_not_matter(self):
        np.testing.assert_array_equal(
            level_amplifiers(self.flat, SIDE_BY_SIDE), level_amplifiers(self.flat, SIDE_BY_SIDE[::-1])
        )

    def test_without_a_step_nothing_moves(self):
        np.testing.assert_allclose(level_amplifiers(self.light, SIDE_BY_SIDE), self.light, rtol=1e-3)

    def test_amplifiers_one_above_the_other(self):
        leveled = level_amplifiers(self.flat.T, ((0, 200, 0, 300), (200, 400, 0, 300)))
        np.testing.assert_array_equal(leveled, level_amplifiers(self.flat, SIDE_BY_SIDE).T)

    def test_bad_columns_beside_the_seam(self):
        flat = self.flat.copy()
        flat[:, 206:215] = 0.6
        bad = flat == np.float32(0.6)
        leveled = level_amplifiers(flat, SIDE_BY_SIDE, bad)
        np.testing.assert_allclose(leveled[~bad], self.light[~bad] * 1.06**-0.5, rtol=1e-3)

    def test_nothing_to_compare_or_a_dead_amplifier_changes_nothing(self):
        dead = self.flat.copy()
        dead[:, 200:] = 0.01
        unusable = np.where(np.arange(400) < 200, self.flat, np.nan)
        for name, flat in (("dead", dead), ("not finite", unusable), ("zero", np.zeros(SHAPE, np.float32))):
            with self.subTest(name):
                np.testing.assert_array_equal(level_amplifiers(flat, SIDE_BY_SIDE), flat)

    def test_sections_narrower_than_the_strips_change_nothing(self):
        flat = np.array([[1, 1, 1, 1, 2, 2, 2, 2]] * 4, dtype=np.float32)
        np.testing.assert_array_equal(level_amplifiers(flat, ((0, 4, 0, 4), (0, 4, 4, 8))), flat)


class TestRawFrame(unittest.TestCase):
    """The bias levels of a raw frame's two amplifiers."""

    header = {"DATASECA": "[1:200,1:300]", "DATASECB": "[201:400,1:300]"}

    def setUp(self):
        self.frame = np.random.default_rng(2).normal(1500.0, 20.0, SHAPE).astype(np.float32)
        self.free = np.zeros(SHAPE, dtype=bool)

    def test_the_step_is_measured_on_the_sky(self):
        self.frame[:, 200:] += 150.0
        self.frame[40:80, 190:215] += 9000.0
        self.free[100:120, 201:230] = True
        self.frame[self.free] = np.nan
        offsets = amplifier_offsets(self.frame, self.header, self.free)
        self.assertTrue(np.all(offsets[:, :200] == 0))
        np.testing.assert_allclose(offsets[:, 200:], 150.0, atol=5.0)

    def test_one_amplifier_above_the_other(self):
        self.frame[200:] -= 100.0
        header = {"DATASECA": "[1:400,1:200]", "DATASECB": "[1:400,201:300]"}
        offsets = amplifier_offsets(self.frame, header, self.free)
        self.assertTrue(np.all(offsets[:200] == 0))
        np.testing.assert_allclose(offsets[200:], -100.0, atol=5.0)

    def test_nothing_to_do(self):
        self.frame[:, 200:] += 5.0
        self.assertIsNone(amplifier_offsets(self.frame, self.header, self.free))
        self.assertIsNone(amplifier_offsets(self.frame, {}, self.free))
        self.assertIsNone(amplifier_offsets(self.frame, self.header, ~self.free))

    def test_the_step_is_no_trail_and_stays_in_the_sky(self):
        rng = np.random.default_rng(3)
        frame = rng.normal(1500.0, 20.0, (1200, 1000)).astype(np.float32)
        frame[:, 500:] += 150.0
        header = {"DATASECA": "[1:500,1:1200]", "DATASECB": "[501:1000,1:1200]", "GAIN": 1.5}
        mask, _ivar, _weight, _confidence, sky, info = process_image(frame, header, None, default_config())
        self.assertFalse(np.any(info["individual_masks"]["streak"]))
        self.assertLess(np.count_nonzero(mask), 100)
        np.testing.assert_allclose(sky, np.where(np.arange(1000) < 500, 1500.0, 1650.0) * np.ones((1200, 1)), atol=8.0)


class TestProcessImage(unittest.TestCase):
    """Two amplifiers of 1.5 and 1.8 e-/ADU behind one smooth illumination, detrended with a flat in counts."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        shape = (512, 512)
        light = _light(shape)
        gain = np.where(np.arange(512) < 256, 1.5, 1.8).astype(np.float32)
        counts = (rng.poisson(1200 * light) + 5 * rng.standard_normal(shape)) / gain
        cls.flat = (light * 1.65 / gain).astype(np.float32)
        cls.image = (counts / cls.flat).astype(np.float32)
        cls.header = {"GAIN": 1.65, "RDNOISE": 5.0, "SATURATE": 60000.0}
        cls.sections = {"DSECA": "[1:256,1:512]", "DSECB": "[257:512,1:512]"}

    def _run(self, header, flat, image=None, method="theoretical"):
        config = default_config()
        config["streak_masking"]["enable"] = False
        config["variance"]["method"] = method
        image = self.image if image is None else image
        mask, inverse_variance, _weight, _confidence, sky, _info = process_image(image, header, flat, config)
        return mask, inverse_variance, sky

    def _halves(self, header, image=None, method="theoretical"):
        """The scatter of the background's S/N in the left half over the right half: 1 for right weights."""
        mask, inverse_variance, sky = self._run(header, self.flat, image, method)
        image = self.image if image is None else image
        snr = np.where(mask == 0, (image - sky) * np.sqrt(inverse_variance), np.nan)
        return float(mad_std(snr[:, :256], ignore_nan=True) / mad_std(snr[:, 256:], ignore_nan=True))

    def test_both_halves_get_the_right_weight(self):
        self.assertAlmostEqual(self._halves({**self.header, **self.sections}), 1.0, delta=0.015)
        # Without the sections the step stays in: sqrt(1.8 / 1.5) = 1.095.
        self.assertAlmostEqual(self._halves(self.header), 1.095, delta=0.015)

    def test_wrong_header_gains_do_not_bring_a_step_back(self):
        header = {"GAINA": 1.8, "GAINB": 1.5, "RDNOISE": 5.0, "SATURATE": 60000.0}
        header |= {"DATASECA": "[1:256,1:512]", "DATASECB": "[257:512,1:512]"}
        self.assertAlmostEqual(self._halves(header), 1.0, delta=0.015)

    def test_a_fitted_gain_does_not_bring_a_step_back(self):
        header = {"GAINA": 1.5, "GAINB": 1.8, "RDNOISE": 5.0, "SATURATE": 60000.0}
        header |= {"DATASECA": "[1:256,1:512]", "DATASECB": "[257:512,1:512]"}
        with patch("weightmask.variance._calculate_empirical_noise_params", return_value=(1.7, 5.0)):
            self.assertAlmostEqual(self._halves(header, method="empirical_fit"), 1.0, delta=0.015)

    def test_an_object_along_the_seam_does_not_hide_the_step(self):
        # As on a real MegaCam CCD: the science image's mask covers every pixel beside the seam.
        image = self.image + 400 * np.exp(-0.5 * ((np.arange(512, dtype=np.float32) - 256) / 12) ** 2)
        header = {**self.header, **self.sections}
        mask, _, _ = self._run(header, self.flat, image)
        self.assertGreater(np.mean(mask[:, 238:274] > 0), 0.99)
        self.assertAlmostEqual(self._halves(header, image), 1.0, delta=0.015)

    def test_a_method_that_ignores_the_flat_leaves_it_alone(self):
        with patch("weightmask.process.level_amplifiers") as leveling:
            self._run({**self.header, **self.sections}, self.flat, method="rms_map")
        leveling.assert_not_called()

    def test_without_a_flat_nothing_changes(self):
        for with_sections, without in zip(
            self._run({**self.header, **self.sections}, None), self._run(self.header, None)
        ):
            np.testing.assert_array_equal(with_sections, without)

    def test_the_masks_do_not_depend_on_the_leveling(self):
        leveled, _, _ = self._run({**self.header, **self.sections}, self.flat)
        as_given, _, _ = self._run(self.header, self.flat)
        np.testing.assert_array_equal(leveled, as_given)


if __name__ == "__main__":
    unittest.main()
