"""Bright stars leave no STREAK (issue 80), and a trail that passes one keeps its own."""

import contextlib
import io
import unittest

import numpy as np

from weightmask.config import default_config
from weightmask.objects import detect_objects
from weightmask.streaks import (
    _denser_than_its_flanks,
    _fades_from_a_star,
    _is_new_trail,
    _is_steady,
    _refine_trail_mask,
    detect_streaks,
)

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


class TestBrightAndWideTrails(unittest.TestCase):
    """Real satellites pass 90 sky RMS and 10 pixels FWHM on MegaCam (931329p, 831147p)."""

    def test_any_steady_line_across_the_pixel_grid_is_a_trail(self):
        for sigma, fwhm in ((90.0, 6.0), (1000.0, 6.0), (3.0, 11.0)):
            with self.subTest(sigma=sigma, fwhm=fwhm):
                frame = _noise(8)
                trail = _line(frame, angle_deg=2.0, brightness=lambda r: sigma, fwhm=fwhm)
                self.assertGreater(np.mean(_detect(frame, np.zeros(SHAPE, dtype=bool))[trail]), 0.98)

    def test_a_bright_line_along_the_pixel_grid_is_a_defect(self):
        frame = _noise(8)
        line = _line(frame, angle_deg=90.0, brightness=lambda r: 90.0)
        self.assertFalse(np.any(_detect(frame, np.zeros(SHAPE, dtype=bool)) & line))

    def test_a_line_is_judged_as_a_whole(self):
        refined = np.zeros((200, 400), dtype=bool)
        refined[100:106, :] = True
        rms = np.ones(refined.shape, dtype=np.float32)
        data = np.where(refined, 90.0, 0.0).astype(np.float32)
        limits = default_config()["streak_masking"]["mask_params"]

        def is_new(masked_columns=0, steady=True, drift=50.0, width=10, **changes):
            existing = np.zeros(refined.shape, dtype=bool)
            existing[:, :masked_columns] = True
            info = {"steady": steady, "drift": drift, "support_width": width}
            return bool(_is_new_trail(refined, info, data, rms, existing, limits | changes))

        self.assertTrue(is_new())
        self.assertFalse(is_new(steady=False))
        self.assertFalse(is_new(drift=5.0))
        self.assertTrue(is_new(steady=False, max_component_sigma=None))
        # Only a detector band is as wide as this along the pixel grid.
        self.assertTrue(is_new(width=18, max_component_sigma=None))
        self.assertTrue(is_new(width=12, drift=5.0, max_component_sigma=None))
        self.assertFalse(is_new(width=13, drift=5.0, max_component_sigma=None))
        # An earlier stage had it: more than max_premasked_fraction of all its pixels.
        self.assertTrue(is_new(masked_columns=80))
        self.assertFalse(is_new(masked_columns=120))


class TestFadesFromAStar(unittest.TestCase):
    def setUp(self):
        self.positions = np.arange(1200.0)
        self.noise = np.full(1200, 0.4)
        self.strip = np.zeros((1200, 80))
        self.strip[590:611, 30:50] = PEAK
        self.distance = np.maximum(np.abs(self.positions - 600.0), 1.0)
        self.scatter = np.random.default_rng(0).normal(0.0, 0.4, 1200)

    def _fades(self, flux, strip=None, dashed=False):
        flux = np.where(self.distance < 100, np.nan, flux + self.scatter)
        return _fades_from_a_star(self.strip if strip is None else strip, flux, self.noise, self.positions, dashed)

    def test_a_spike_fades_and_a_trail_does_not(self):
        for power in (2.0, 3.0):
            self.assertTrue(self._fades(4.0 * (250.0 / self.distance) ** power))
        for level in (0.7, 3.0, 30.0):
            self.assertFalse(self._fades(np.full(1200, level)))

    def test_a_trail_along_a_faint_spike_is_saved_by_its_far_end(self):
        self.assertFalse(self._fades(3.0 + 4.0 * (100.0 / self.distance) ** 3))

    def test_the_gaps_of_a_dashed_trail_are_no_fading(self):
        # Two thirds of its outer part is gap.
        flux = np.where((self.distance < 400) | (self.positions % 150 < 50), 3.0, 0.0)
        self.assertTrue(self._fades(flux))
        self.assertFalse(self._fades(flux, dashed=True))
        self.assertTrue(self._fades(4.0 * (250.0 / self.distance) ** 3, dashed=True))

    def test_a_spike_that_falls_slowly_is_known_by_its_reach(self):
        """Within the reach of the star's light, sqrt(0.2 L) pixels, a line may lose a quarter."""
        slow = 4.0 * (250.0 / self.distance) ** 0.7
        self.assertGreater(np.sqrt(0.2 * np.sum(self.strip)), 300)
        near = np.where(self.distance < 380, slow, np.nan)
        self.assertTrue(self._fades(near))
        # The same light on a longer line, or on a line that passes beside the star, proves nothing.
        self.assertFalse(self._fades(slow))
        self.assertFalse(self._fades(near, strip=np.roll(self.strip, 20, axis=1)))
        # A trail does not, and one may be brighter away from the star.
        for trail in (4.0, 2.0 + 0.005 * self.distance):
            self.assertFalse(self._fades(np.where(self.distance < 380, trail, np.nan)))

    def test_a_piece_of_the_edge_of_a_spike_is_known_by_its_reach(self):
        """It misses the star, so that it need not be brightest beside it."""
        edge = np.where((self.positions < 600) & (self.distance < 380), 4.0 + 0.03 * self.distance, np.nan)
        self.assertFalse(self._fades(edge))
        self.assertTrue(self._fades(edge, dashed=True))
        self.assertFalse(self._fades(np.where(np.isfinite(edge), 8.0, np.nan), dashed=True))

    def test_without_a_bright_star_nothing_is_a_spike(self):
        self.assertFalse(self._fades(4.0 * (250.0 / self.distance) ** 3, strip=np.minimum(self.strip, 200.0)))


class TestIsSteady(unittest.TestCase):
    def test_a_halo_may_brighten_one_fifth_of_a_trail(self):
        trail = np.full(500, 2.0)
        self.assertTrue(_is_steady(trail))
        trail[200:300] = 9.0
        self.assertTrue(_is_steady(trail))
        self.assertFalse(_is_steady(4.0 * (100.0 / np.arange(100.0, 600.0)) ** 2))
        self.assertFalse(_is_steady(np.full(500, np.nan)))

    def test_only_a_steady_line_counts_over_its_own_length(self):
        """The score of a line that covers a part of the frame's chord (issue 80)."""
        candidate = {"source": "houghpeaks", "clipped_endpoints": ((0.0, 200.0), (1499.0, 200.0))}
        inside = np.abs(np.indices(SHAPE)[1] - 600) < 300
        for brightness, fraction in ((lambda r: 4.0, 0.4), (lambda r: 600.0 / r, 1.0)):
            line = np.zeros(SHAPE, dtype=np.float32)
            _line(line, angle_deg=0.0, brightness=brightness, fwhm=4.0, through=(300.0, 200.0))
            _mask, info = _refine_trail_mask(
                _noise() + np.where(inside, line, 0.0),
                np.ones(SHAPE, dtype=np.float32),
                candidate,
                default_config()["streak_masking"]["mask_params"],
            )
            self.assertAlmostEqual(info["span_fraction"], fraction, delta=0.03)


class TestFlanks(unittest.TestCase):
    def test_a_line_through_a_halo_is_no_denser_than_its_flanks(self):
        ends = np.array([100.0, 0.0]), np.array([100.0, 300.0])
        everywhere = np.argwhere(np.ones((200, 300), dtype=bool))
        self.assertFalse(_denser_than_its_flanks(everywhere, *ends, 1.5))
        line = everywhere[np.abs(everywhere[:, 0] - 100) <= 3]
        self.assertTrue(_denser_than_its_flanks(line, *ends, 1.5))
        star = everywhere[np.hypot(everywhere[:, 0] - 108, everywhere[:, 1] - 150) < 12]
        self.assertTrue(_denser_than_its_flanks(np.concatenate([line, star]), *ends, 1.5))
        # The existing mask covers one side.
        self.assertFalse(_denser_than_its_flanks(everywhere[everywhere[:, 0] <= 102], *ends, 1.5))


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
