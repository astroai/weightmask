"""The mask of a confirmed trail: all of it, whatever its brightness, and nothing past its ends."""

import contextlib
import io
import unittest

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.measure import LineModelND, ransac

from weightmask.config import section_config
from weightmask.streaks import _near_line_through, _ransac_line, _refine_trail_mask, detect_streaks, frame_trail_family

SHAPE = (900, 800)


def _add_trail(frame, *, angle_deg, through, sigma, fwhm, span=None):
    """Add a Gaussian trail in units of the noise; returns the pixels inside its FWHM."""
    yy, xx = np.indices(frame.shape)
    theta = np.radians(angle_deg)
    along = (xx - through[0]) * np.cos(theta) + (yy - through[1]) * np.sin(theta)
    across = -(xx - through[0]) * np.sin(theta) + (yy - through[1]) * np.cos(theta)
    lit = np.ones(frame.shape, dtype=bool) if span is None else (along >= span[0]) & (along <= span[1])
    frame += np.where(lit, sigma * np.exp(-0.5 * (across / (fwhm / 2.355)) ** 2), 0.0).astype(np.float32)
    return lit & (np.abs(across) <= 0.5 * fwhm)


def _noise(seed=0):
    return np.random.default_rng(seed).normal(0.0, 1.0, SHAPE).astype(np.float32)


def _detect(frame, existing=None):
    existing = np.zeros(frame.shape, dtype=bool) if existing is None else existing
    with contextlib.redirect_stdout(io.StringIO()):
        return detect_streaks(frame, np.ones(frame.shape, dtype=np.float32), existing, {}).mask


class TestTrailMask(unittest.TestCase):
    def test_a_trail_is_masked_whole_at_any_brightness(self):
        for sigma in (1.5, 3.0, 4.0, 6.0, 12.0):
            for fwhm in (3.5, 6.0):
                with self.subTest(sigma=sigma, fwhm=fwhm):
                    frame = _noise()
                    trail = _add_trail(frame, angle_deg=62.0, through=(400, 450), sigma=sigma, fwhm=fwhm)
                    mask = _detect(frame)
                    self.assertGreater(np.mean(mask[trail]), 0.97)
                    self.assertLess(np.count_nonzero(mask & ~binary_dilation(trail, iterations=12)), 20)

    def test_the_mask_stops_where_the_trail_stops(self):
        frame = _noise(1)
        trail = _add_trail(frame, angle_deg=70.0, through=(300, 100), sigma=3.0, fwhm=4.0, span=(0, 480))
        mask = _detect(frame)

        self.assertGreater(np.mean(mask[trail]), 0.97)
        self.assertFalse(np.any(mask & ~binary_dilation(trail, np.ones((3, 3)), iterations=40)))

    def test_two_crossing_trails_both_survive(self):
        frame = _noise(2)
        trails = [
            _add_trail(frame, angle_deg=angle, through=(400, 450), sigma=4.0, fwhm=4.0) for angle in (35.0, 118.0)
        ]
        mask = _detect(frame)

        for trail in trails:
            self.assertGreater(np.mean(mask[trail]), 0.97)

    def test_a_trail_resumes_past_a_mostly_masked_stretch(self):
        frame = _noise(3)
        trail = _add_trail(frame, angle_deg=90.0, through=(400, 450), sigma=2.0, fwhm=4.0)
        existing = np.zeros(SHAPE, dtype=bool)
        existing[500:620, 380:403] = True
        mask = _detect(frame, existing)

        for rows in (slice(0, 480), slice(640, None)):
            self.assertGreater(np.mean(mask[rows][trail[rows]]), 0.97)

    def test_a_candidate_off_by_most_of_a_degree_is_brought_onto_the_trail(self):
        frame = _noise(4)
        trail = _add_trail(frame, angle_deg=90.0, through=(400, 450), sigma=1.5, fwhm=4.0)
        drift = 450 * np.tan(np.radians(0.8))
        candidate = {"source": "houghpeaks", "clipped_endpoints": ((400 - drift, 0.0), (400 + drift, 899.0))}
        config = section_config("streak_masking", {})["mask_params"]

        mask, info = _refine_trail_mask(frame, np.ones(SHAPE), candidate, config)

        self.assertGreater(info["row_hit_fraction"], 0.97)
        self.assertGreater(np.mean(mask[trail]), 0.97)

    def test_a_broken_satellite_trail_is_not_a_star_trail_family(self):
        frame = _noise(5)
        trail = np.zeros(SHAPE, dtype=bool)
        for start in range(-440, 440, 34):
            span = (start, start + 24)
            trail |= _add_trail(frame, angle_deg=80.0, through=(400, 450), sigma=8.0, fwhm=4.0, span=span)

        self.assertIsNone(frame_trail_family(frame, np.ones(SHAPE)))
        self.assertGreater(np.mean(_detect(frame)[trail]), 0.95)


class TestRansacLine(unittest.TestCase):
    def test_batched_search_matches_skimage(self):
        for seed in range(12):
            rng = np.random.default_rng(seed)
            points = rng.integers(0, 600, (900, 2))
            along = rng.uniform(0, 600, 40)
            points = np.unique(np.vstack([points, np.stack([along, 90 + 0.7 * along], axis=1).astype(int)]), axis=0)
            model, expected = ransac(points, LineModelND, min_samples=2, residual_threshold=1.5, max_trials=100, rng=0)

            inliers = _ransac_line(points, 1.5, 100)

            np.testing.assert_array_equal(inliers, expected)
            near = _near_line_through(points, points[inliers], 1.5)
            np.testing.assert_array_equal(near, model.residuals(points) <= 1.5)

    def test_no_trials_find_nothing(self):
        self.assertIsNone(_ransac_line(np.arange(10).reshape(5, 2), 1.5, 0))
