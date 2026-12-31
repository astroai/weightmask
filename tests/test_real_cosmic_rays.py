"""Real cosmic rays, cut from dark frames, on real stars, galaxies and sky of CFHT MegaCam.

``benchmarks/dark_hits.py --fixture`` made the sample, and scores whole CCDs. No finder chose these hits.
"""

import contextlib
import io
import unittest
from pathlib import Path

import numpy as np

from weightmask.cosmics import _bright_peaks, _fwhm_from_stars, detect_cosmic_rays

SAMPLE = Path(__file__).parent / "fixtures" / "real_cosmic_rays.npz"


class TestRealCosmicRays(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(SAMPLE) as sample:
            cls.light = sample["light"].astype(np.float32)
            cls.noise, cls.gain, cls.level = (float(sample[key]) for key in ("noise", "gain", "sky"))
            cls.stars, cls.galaxies = sample["stars"], sample["galaxies"]
            ends = np.cumsum(sample["shapes"].prod(axis=1))[:-1]
            cls.hits = [
                flat.reshape(shape) / cls.gain
                for flat, shape in zip(np.split(sample["electrons"].astype(np.float32), ends), sample["shapes"])
            ]
            cls.bright = np.empty(len(cls.hits), dtype=object)
            cls.bright[:] = cls.hits

    def _search(self, light, config=None):
        sky = np.full(light.shape, self.level, dtype=np.float32)
        noise = np.full(light.shape, self.noise, dtype=np.float32)
        free = np.zeros(light.shape, dtype=bool)
        with contextlib.redirect_stdout(io.StringIO()):
            return detect_cosmic_rays(
                light + sky, free, 60000.0, self.gain, 5.0, config or {}, bkg_rms_map=noise, sky_map=sky
            )

    def _lay(self, places, hits):
        light = self.light.copy()
        for (row, col), hit in zip(places, hits):
            top, left = np.array([row, col]) - np.unravel_index(np.argmax(hit), hit.shape)
            light[top : top + hit.shape[0], left : left + hit.shape[1]] += hit
        return light

    def _found_on_galaxies(self, config=None):
        """The share of the hits on galaxies that are flagged, five on each frame, each 30 times the noise there."""
        found = []
        rng = np.random.default_rng(4)
        for turn in range(24):
            places = self.galaxies[turn % 6 :: 6] + rng.integers(-2, 3, 2)
            light = np.maximum(self.light[tuple(places.T)], 0)
            limits = 30 * np.sqrt(self.noise**2 + light / self.gain)
            hits = [next(hit for hit in rng.permutation(self.bright) if hit.max() > limit) for limit in limits]
            mask = self._search(self._lay(places, hits), config)
            found += [mask[row, col] for row, col in places]
        return np.mean(found)

    def test_nothing_is_flagged_on_real_stars_and_galaxies(self):
        mask = self._search(self.light)
        for places in (self.stars, self.galaxies):
            self.assertFalse(any(mask[row - 3 : row + 4, col - 3 : col + 4].any() for row, col in places))

    def test_real_hits_on_real_galaxies_are_flagged(self):
        self.assertGreater(self._found_on_galaxies(), 0.9)

    def test_the_lower_limit_for_resolved_stars_is_what_finds_them(self):
        self.assertLess(self._found_on_galaxies({"objlim_resolved": 1.0}), self._found_on_galaxies() - 0.05)

    def test_the_width_of_real_stars_is_measured_among_more_hits_than_stars(self):
        rng = np.random.default_rng(3)
        corners = np.array([(row, col) for row in range(48, 384, 48) for col in range(48, 384, 48)])
        frame = self._lay(rng.permutation(corners), self.hits)
        sky, noise = np.zeros_like(frame), np.full_like(frame, self.noise)
        measured = [
            _fwhm_from_stars(*_bright_peaks(light, sky, noise, np.zeros(frame.shape, dtype=bool)))[0]
            for light in (self.light, frame)
        ]
        self.assertAlmostEqual(measured[1], measured[0], delta=0.05 * measured[0])


if __name__ == "__main__":
    unittest.main()
