"""Bright stars leave no STREAK (issue 80), and a trail that passes one keeps its own."""

import contextlib
import io
import unittest

import numpy as np

from weightmask.objects import detect_objects
from weightmask.streaks import _denser_than_its_flanks, _fades_from_a_star, detect_streaks

SHAPE = (700, 1500)
STAR = (740.0, 340.0)  # x, y
PEAK = 1800.0  # of a saturated star, in units of the noise


def _noise(seed=0):
    return np.random.default_rng(seed).normal(0.0, 1.0, SHAPE).astype(np.float32)


def _line(frame, *, angle_deg, brightness, fwhm=6.0, through=STAR):
    """Add a line whose peak is ``brightness(distance from the star)``; returns the pixels inside its FWHM."""
    yy, xx = np.indices(SHAPE)
    theta = np.radians(angle_deg)
    along = (xx - through[0]) * np.cos(theta) + (yy - through[1]) * np.sin(theta)
    across = -(xx - through[0]) * np.sin(theta) + (yy - through[1]) * np.cos(theta)
    level = np.broadcast_to(brightness(np.maximum(np.abs(along), 20.0)), SHAPE)
    frame += (level * np.exp(-0.5 * (across / (fwhm / 2.355)) ** 2)).astype(np.float32)
    return np.abs(across) <= 0.5 * fwhm


def _saturated_star(frame, halo=20.0):
    """Add a saturated star with a halo; returns the mask that the earlier stages give it."""
    yy, xx = np.indices(SHAPE)
    distance = np.hypot(xx - STAR[0], yy - STAR[1])
    frame += (halo * (60.0 / np.maximum(distance, 20.0)) ** 2.5).astype(np.float32)
    core = distance < 40
    frame[core] = PEAK
    return core


def _spikes(frame, power=3.0):
    """The split, tilted arms that MegaCam shows on both sides of a saturated star."""
    for angle_deg in (2.4, -1.7):
        _line(frame, angle_deg=angle_deg, brightness=lambda r: 4.0 * (250.0 / r) ** power)


def _detect(frame, existing):
    with contextlib.redirect_stdout(io.StringIO()):
        return detect_streaks(frame, np.ones(SHAPE, dtype=np.float32), existing, {}).mask


class TestStarSpikes(unittest.TestCase):
    def test_spikes_and_halo_of_a_saturated_star_are_no_streak(self):
        for power in (2.0, 3.0):
            for seed in range(2):
                with self.subTest(power=power, seed=seed):
                    frame = _noise(seed)
                    _spikes(frame, power)
                    existing = _saturated_star(frame)
                    self.assertEqual(np.count_nonzero(_detect(frame, existing)), 0)

    def test_a_trail_across_the_star_and_its_spikes_is_kept(self):
        for angle_deg, sigmas in ((35.0, (2.0, 30.0)), (100.0, (4.0, 30.0)), (-20.0, (2.0, 8.0))):
            for sigma in sigmas:
                with self.subTest(angle_deg=angle_deg, sigma=sigma):
                    frame = _noise(4)
                    _spikes(frame)
                    trail = _line(frame, angle_deg=angle_deg, brightness=lambda r: sigma, fwhm=4.0)
                    existing = _saturated_star(frame)
                    self.assertGreater(np.mean(_detect(frame, existing)[trail & ~existing]), 0.9)


class TestFadesFromAStar(unittest.TestCase):
    def setUp(self):
        self.positions = np.arange(1200.0)
        self.noise = np.full(1200, 0.4)
        self.strip = np.zeros((1200, 80))
        self.strip[590:611, 30:50] = PEAK
        self.distance = np.maximum(np.abs(self.positions - 600.0), 1.0)
        self.scatter = np.random.default_rng(0).normal(0.0, 0.4, 1200)

    def _fades(self, flux, strip=None):
        flux = np.where(self.distance < 100, np.nan, flux + self.scatter)
        return _fades_from_a_star(self.strip if strip is None else strip, flux, self.noise, self.positions)

    def test_a_spike_fades_and_a_trail_does_not(self):
        for power in (2.0, 3.0):
            self.assertTrue(self._fades(4.0 * (250.0 / self.distance) ** power))
        for level in (0.7, 3.0, 30.0):
            self.assertFalse(self._fades(np.full(1200, level)))

    def test_a_trail_along_a_faint_spike_is_saved_by_its_far_end(self):
        self.assertFalse(self._fades(3.0 + 4.0 * (100.0 / self.distance) ** 3))

    def test_without_a_bright_star_nothing_is_a_spike(self):
        self.assertFalse(self._fades(4.0 * (250.0 / self.distance) ** 3, strip=np.minimum(self.strip, 200.0)))


class TestFlanks(unittest.TestCase):
    def test_a_line_through_a_halo_is_no_denser_than_its_flanks(self):
        ends = np.array([100.0, 0.0]), np.array([100.0, 300.0])
        everywhere = np.argwhere(np.ones((200, 300), dtype=bool))
        on_line = np.count_nonzero(np.abs(everywhere[:, 0] - 100) <= 1.5)
        self.assertFalse(_denser_than_its_flanks(everywhere, *ends, on_line, 1.5))
        line = everywhere[np.abs(everywhere[:, 0] - 100) <= 3]
        self.assertTrue(_denser_than_its_flanks(line, *ends, on_line, 1.5))


class TestTrailThroughAStarAsAnObject(unittest.TestCase):
    def test_the_blend_does_not_blank_the_sky_beside_it(self):
        """The trail and the star it crosses are one SEP object, whose ellipse has no meaning."""
        frame = _noise(6)
        trail = _line(frame, angle_deg=35.0, brightness=lambda r: 20.0, fwhm=5.0)
        existing = _saturated_star(frame)
        yy, xx = np.indices(SHAPE)
        star_only = _noise(6)
        _saturated_star(star_only)

        def covered(data):
            with contextlib.redirect_stdout(io.StringIO()):
                found = detect_objects(data, np.ones(SHAPE, dtype=np.float32), existing, {})
            return found.added | found.handoff

        both = covered(frame)
        self.assertGreater(np.mean(both[trail & ~existing]), 0.95)
        beside = ~covered(star_only) & (np.hypot(xx - STAR[0], yy - STAR[1]) > 200) & ~trail
        self.assertLess(np.mean(both[beside]), 0.06)


if __name__ == "__main__":
    unittest.main()
