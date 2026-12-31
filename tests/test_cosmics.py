import contextlib
import io
import re
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from astroscrappy import detect_cosmics as orig_detect
from astroscrappy.astroscrappy import dilate5, laplaceconvolve, sepmedfilt7
from scipy.ndimage import convolve, maximum_filter

from weightmask.config import configuration_errors, default_config
from weightmask.cosmics import (
    _apply_psf_protection,
    _bright_peaks,
    _fast_lacosmic_faint,
    _fast_lacosmic_primary,
    _fast_sepmedfilt7,
    _filter_components,
    _fwhm_from_stars,
    _get_psf_peakiness,
    _openmp_of_astroscrappy,
    _sparse_dilsat,
    detect_cosmic_rays,
)
from weightmask.errors import StageFailure


class TestCosmics(unittest.TestCase):
    def test_shipped_config_uses_only_fixed_dimensionless_sigclip(self):
        config = default_config()

        self.assertNotIn("dynamic_sigclip", config["cosmic_ray"])

    def test_retired_adu_rms_sigclip_config_is_rejected(self):
        self.assertTrue(configuration_errors({"cosmic_ray": {"dynamic_sigclip": False}}))

    def test_sigclip_does_not_change_when_adu_scale_changes(self):
        normalized = np.zeros((16, 16), dtype=np.float32)
        normalized[8, 8] = 9.0
        empty = np.zeros_like(normalized, dtype=bool)
        config = {"sigclip": 8.5, "niter": 1, "dilate_cr": False, "psf_aware": False, "faint_cr": {"enable": False}}

        with patch("weightmask.cosmics.detect_cosmics", return_value=(empty, normalized)) as detector:
            for rms_adu in (1.0, 100.0):
                detect_cosmic_rays(
                    normalized * rms_adu,
                    empty,
                    65000.0 * rms_adu,
                    1.0,
                    0.0,
                    config,
                    bkg_rms_map=np.full_like(normalized, rms_adu),
                )

        self.assertEqual([call.kwargs["sigclip"] for call in detector.call_args_list], [8.5, 8.5])

    def test_get_psf_peakiness(self):
        """Test the calculation of PSF peakiness."""

        # Test a standard FWHM value (e.g., FWHM=3.0)
        peakiness = _get_psf_peakiness(3.0)
        self.assertAlmostEqual(peakiness, 0.1639546, places=5)

        # Test a very small FWHM (approaches 1.0)
        peakiness_small = _get_psf_peakiness(0.1)
        self.assertAlmostEqual(peakiness_small, 1.0, places=5)

        # Test a very large FWHM (approaches 1/9 for 3x3 kernel)
        peakiness_large = _get_psf_peakiness(1000.0)
        self.assertAlmostEqual(peakiness_large, 1.0 / 9.0, places=5)

    def test_detect_cosmic_rays(self):
        """Test cosmic ray detection."""
        # Create test science data
        rng = np.random.default_rng(0)
        sci_data = rng.poisson(100, (100, 100)).astype(np.float32)

        # Add a cosmic ray-like feature
        sci_data[50, 50] = 1000.0
        sci_data[50, 51] = 800.0
        sci_data[51, 50] = 700.0

        # Create an existing mask (no masked pixels)
        existing_mask = np.zeros((100, 100), dtype=bool)

        # Parameters
        saturation_level = 65000.0
        gain = 1.5
        read_noise = 5.0

        config = {"sigclip": 4.5, "objlim": 5.0}

        mask = detect_cosmic_rays(sci_data, existing_mask, saturation_level, gain, read_noise, config)

        # Check that we got a result
        self.assertIsNotNone(mask)

        # Check that mask is boolean
        self.assertEqual(mask.dtype, bool)
        self.assertTrue(mask[50, 50])

    def _noise_frame(self, seed=3, size=128):
        rng = np.random.default_rng(seed)
        sky = np.full((size, size), 1000.0, dtype=np.float32)
        rms = np.full_like(sky, 25.0)
        return sky + rng.normal(0.0, 25.0, sky.shape).astype(np.float32), sky, rms

    def _detect(self, frame, sky, rms, existing=None, config=None):
        existing = np.zeros(frame.shape, dtype=bool) if existing is None else existing
        return detect_cosmic_rays(frame, existing, 60000.0, 1.6, 5.0, config or {}, bkg_rms_map=rms, sky_map=sky)

    def test_the_diffused_charge_around_a_hit_is_flagged_with_it(self):
        frame, sky, rms = self._noise_frame()
        hit = np.array([[60, 250, 60], [250, 2000, 250], [60, 250, 60]], dtype=np.float32) + 75.0
        frame[60:63, 40:43] = sky[60:63, 40:43] + hit

        mask = self._detect(frame, sky, rms)

        self.assertTrue(mask[60:63, 40:43].all())
        self.assertLessEqual(np.count_nonzero(mask), 9 + 2)
        self.assertLess(np.count_nonzero(self._detect(frame, sky, rms, config={"wing_sigma": 0})), 9)

    def test_wings_need_a_measured_rms_and_never_reach_a_star(self):
        frame, sky, rms = self._noise_frame()
        yy, xx = np.mgrid[:128, :128]
        frame += 20000.0 * np.exp(-0.5 * ((yy - 90) ** 2 + (xx - 90) ** 2) / 1.4**2).astype(np.float32)
        frame[61, 41] += 3000.0
        frame[61, 42] = sky[61, 42] + 100.0
        frame[61, 40] = sky[61, 40] + 100.0
        rms[:, 42] = np.inf

        mask = self._detect(frame, sky, rms)

        self.assertEqual(mask[61, 40:43].tolist(), [True, True, False])
        self.assertFalse(mask[80:100, 80:100].any())

    def _sharp_stars(self, fwhm=1.7, size=512, number=900):
        """A frame of stars that a pixel hardly resolves, with the photon noise of a gain of 1.6."""
        rng = np.random.default_rng(5)
        light = np.zeros((size, size))
        yy, xx = np.mgrid[-4:5, -4:5]
        for y, x, peak in zip(*rng.uniform(8, size - 8, (2, number)), 10 ** rng.uniform(2.3, 4.6, number)):
            row, col = int(round(y)), int(round(x))
            distance = (yy + row - y) ** 2 + (xx + col - x) ** 2
            star = np.exp(-0.5 * distance / (fwhm / 2.355) ** 2) + 0.03 / (1 + distance / 4)
            light[row - 4 : row + 5, col - 4 : col + 5] += peak * star
        sky = np.full((size, size), 1000.0, dtype=np.float32)
        frame = sky + light + rng.normal(0.0, np.sqrt((light + 1000.0) / 1.6))
        return frame.astype(np.float32), sky, np.full_like(sky, 25.0), light

    def test_sharp_stars_are_no_cosmic_rays(self):
        frame, sky, rms, light = self._sharp_stars()
        rows, cols = np.nonzero(light < 1.0)
        chosen = np.random.default_rng(6).permutation(rows.size)[:60]
        rows, cols = rows[chosen], cols[chosen]
        frame[rows, cols] += 1000.0

        mask = self._detect(frame, sky, rms)

        self.assertGreater(np.mean(mask[rows, cols]), 0.9)
        self.assertLess(np.count_nonzero(mask & (light > 100.0)), 10)

    def _measure(self, frame, sky, rms):
        return _fwhm_from_stars(*_bright_peaks(frame, sky, rms, np.zeros(frame.shape, dtype=bool)))

    def test_the_sharpness_of_the_stars_is_measured_unless_cosmic_rays_outnumber_undersampled_ones(self):
        for fwhm, resolved in ((1.7, False), (3.5, True)):
            frame, sky, rms, light = self._sharp_stars(fwhm=fwhm)
            measured = self._measure(frame, sky, rms)
            self.assertAlmostEqual(measured[0], fwhm, delta=0.1 * fwhm)
            self.assertEqual(measured[1], resolved)
            self.assertIsNone(self._measure(sky, sky, rms))
            rows, cols = np.nonzero(light < 1.0)
            chosen = np.random.default_rng(6).permutation(rows.size)[:1500]
            frame[rows[chosen], cols[chosen]] += 5000.0
            measured = self._measure(frame, sky, rms)
            if resolved:
                self.assertAlmostEqual(measured[0], fwhm, delta=0.15 * fwhm)
            else:
                self.assertIsNone(measured)

    def test_sharp_stars_among_more_galaxies_are_not_taken_for_resolved_ones(self):
        # The sharpest tenth of the peaks are the stars there, and the sharpest quarter is as wide as the galaxies.
        frame, sky, rms, light = self._sharp_stars(fwhm=1.7, number=100)
        galaxies = self._sharp_stars(fwhm=4.0, number=300)[3]
        rng = np.random.default_rng(9)
        frame = (sky + light + galaxies + rng.normal(0.0, np.sqrt((light + galaxies + 1000.0) / 1.6))).astype(
            np.float32
        )

        width, resolved = self._measure(frame, sky, rms)

        self.assertFalse(resolved)
        self.assertLess(width, 2.355)
        stars = (light == maximum_filter(light, 3)) & (light > 2000.0) & (galaxies < 100.0)
        self.assertGreater(np.count_nonzero(stars), 10)
        self.assertLess(np.mean(self._detect(frame, sky, rms)[stars]), 0.1)

    def test_a_cosmic_ray_on_a_galaxy_is_flagged_where_cosmic_rays_outnumber_the_stars(self):
        frame, sky, rms, light = self._sharp_stars(fwhm=3.5, number=100)
        rng = np.random.default_rng(6)
        rows, cols = np.nonzero(light < 1.0)
        chosen = rng.permutation(rows.size)[:300]
        frame[rows[chosen], cols[chosen]] += 5000.0
        yy, xx = np.mgrid[-15:16, -15:16]
        galaxy = 1500.0 * np.exp(-0.5 * (yy**2 + xx**2) / 3.0**2).astype(np.float32)
        centers = [(row, col) for row in (100, 250, 400) for col in (100, 250, 400)]
        for row, col in centers:
            frame[row - 15 : row + 16, col - 15 : col + 16] += galaxy
            frame[row, col] += 4000.0
            frame[row, col + 1] += 2000.0

        mask = self._detect(frame, sky, rms)

        self.assertGreater(np.mean([mask[center] for center in centers]), 0.9)
        self.assertLess(np.mean(mask[(light == maximum_filter(light, 3)) & (light > 1000.0)]), 0.1)

    def test_the_width_measured_on_the_image_replaces_the_guess_but_not_a_sharper_header(self):
        frame, sky, rms, _light = self._sharp_stars(fwhm=4.5, number=300)
        free = np.zeros(frame.shape, dtype=bool)

        def gates(config, header=None):
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                detect_cosmic_rays(frame, free, 6e4, 1.6, 5.0, config, bkg_rms_map=rms, sky_map=sky, header=header)
            return {float(width) for width in re.findall(r"FWHM: ([\d.]+) pix", log.getvalue())}

        measured = gates({})
        self.assertAlmostEqual(max(measured), 4.5, delta=0.5)
        self.assertEqual(gates({"psf_fwhm_guess": 2.0}), measured)
        self.assertEqual(gates({}, {"SEEING": 0.5, "PIXSCAL1": 0.2}), {2.5})
        self.assertEqual(gates({}, {"SEEING": 2.0, "PIXSCAL1": 0.2}), measured)

    def test_fainter_stars_give_the_width_where_bright_ones_are_few(self):
        frame, sky, rms, _light = self._sharp_stars(fwhm=3.5, number=500)
        free = np.zeros(frame.shape, dtype=bool)
        dim = sky + (frame - sky) * 0.043 + np.random.default_rng(7).normal(0.0, 25.0, frame.shape).astype(np.float32)
        _where, snr, _stamps, lit = peaks = _bright_peaks(dim, sky, rms, free)
        self.assertLess(np.count_nonzero(lit & (snr > 100)), 20)
        self.assertGreater(np.count_nonzero(lit & (snr > 50)), 20)
        self.assertAlmostEqual(_fwhm_from_stars(*peaks)[0], 3.5, delta=0.35)

    def test_the_lower_limit_for_resolved_stars_leaves_undersampled_ones_alone(self):
        for fwhm, same in ((1.7, True), (3.5, False)):
            frame, sky, rms, light = self._sharp_stars(fwhm=fwhm, number=300)
            rows, cols = np.nonzero((light > 300.0) & (light < 900.0))
            chosen = np.random.default_rng(8).permutation(rows.size)[:40]
            frame[rows[chosen], cols[chosen]] += 1500.0
            low, high = (self._detect(frame, sky, rms, config={"objlim_resolved": factor}) for factor in (0.5, 1.0))
            self.assertEqual(np.array_equal(low, high), same)
            self.assertFalse(np.any(high & ~low))

    def test_most_sharp_stars_are_kept_among_more_cosmic_rays(self):
        frame, sky, rms, light = self._sharp_stars(number=40)
        galaxy = 2500.0 * np.exp(-0.5 * (np.hypot(*(np.indices(frame.shape) - 250.0)) / 25.0) ** 2)
        frame += galaxy.astype(np.float32)
        rows, cols = np.nonzero(light < 1.0)
        chosen = np.random.default_rng(6).permutation(rows.size)[:200]
        rows, cols = np.append(rows[chosen], 250), np.append(cols[chosen], 250)
        frame[rows, cols] += 6000.0
        frame[rows, cols + 1] += 3000.0

        mask = self._detect(frame, sky, rms)

        self.assertTrue(mask[250, 250])
        self.assertGreater(np.mean(mask[rows, cols]), 0.95)
        bright = (light == maximum_filter(light, 3)) & (light > 1000.0)
        self.assertGreater(np.count_nonzero(bright), 20)
        self.assertLess(np.mean(mask[bright]), 0.5)  # 0.96 when only the width guess protects them

    def test_a_subtracted_sky_changes_nothing(self):
        frame, sky, rms, _light = self._sharp_stars(fwhm=3.5)
        frame[100, 40:46] += 400.0
        frame[300, 300] += 3000.0
        mask = self._detect(frame, sky, rms)
        self.assertTrue(mask[300, 300])
        np.testing.assert_array_equal(self._detect(frame - 1000.0, sky - 1000.0, rms), mask)

    def test_an_image_in_electrons_per_second_has_no_negative_photon_noise(self):
        # The sky noise is far below one electron, so a pixel below the sky took the whole variance away.
        rms = 0.05
        data = np.random.default_rng(4).normal(0.0, rms, (300, 300)).astype(np.float32)
        data[150, 150] += 100 * rms
        empty = np.zeros(data.shape, dtype=bool)
        maps = {"bkg_rms_map": np.full(data.shape, rms, np.float32), "sky_map": np.zeros(data.shape, np.float32)}
        for level in (0.05, 0.02):
            scale = level / rms
            found = detect_cosmic_rays(
                data * scale, empty, 1e9, 1.0, 5.0, {}, **{name: plane * scale for name, plane in maps.items()}
            )
            self.assertEqual(np.argwhere(found).tolist(), [[150, 150]])

    def test_a_long_track_is_kept_unless_it_touches_the_upstream_mask(self):
        frame, sky, rms = self._noise_frame()
        steps = np.arange(40)
        rows, cols = 30 + steps // 3, 40 + steps
        frame[rows, cols] += 1500.0
        upstream = np.zeros(frame.shape, dtype=bool)
        upstream[33:40, 36:40] = True
        upstream[25:32, 39] = True

        self.assertGreater(np.mean(self._detect(frame, sky, rms)[rows, cols]), 0.95)
        self.assertFalse(self._detect(frame, sky, rms, existing=upstream)[rows, cols].any())

    def test_the_good_pixels_beside_a_dead_column_are_no_track(self):
        frame, sky, rms = self._noise_frame(size=256)
        dead = np.zeros(frame.shape, dtype=bool)
        dead[:, 60] = dead[40:, 120:124] = True
        frame[dead] = 0.0
        frame[:, 180] *= 0.6
        frame[:, 200] = np.nan
        frame[100, 59] += 3000.0
        alone = self._detect(self._noise_frame(size=256)[0], sky, rms)

        mask = self._detect(frame, sky, rms)

        self.assertTrue(mask[100, 59])
        self.assertLess(np.count_nonzero(mask & ~alone), 12)

    def test_one_bright_pixel_does_not_carry_a_long_faint_line(self):
        frame, sky, rms = self._noise_frame()
        line = np.zeros(frame.shape, dtype=bool)
        line[20:100, 64] = True
        frame[50, 64] += 3000.0
        config = {"psf_aware": False, "wing_sigma": 0, "faint_cr": {"enable": False}}

        with patch("weightmask.cosmics.detect_cosmics", return_value=(line, frame)):
            self.assertFalse(self._detect(frame, sky, rms, config=config).any())
            self.assertTrue(self._detect(frame + 200.0 * line, sky, rms, config=config)[line].all())

    def test_a_solid_island_above_the_area_cut_is_dropped(self):
        frame, sky, rms = self._noise_frame()
        island = np.zeros(frame.shape, dtype=bool)
        island[50:54, 50:54] = True
        frame[island] += 5000.0

        with patch("weightmask.cosmics.detect_cosmics", return_value=(island, frame)):
            mask = self._detect(frame, sky, rms, config={"psf_aware": False, "faint_cr": {"enable": False}})

        self.assertFalse(mask.any())

    def test_astroscrappy_gets_the_saturation_level_in_electrons(self):
        frame, sky, rms = self._noise_frame()
        empty = np.zeros(frame.shape, dtype=bool)

        with patch("weightmask.cosmics.detect_cosmics", return_value=(empty, frame)) as detector:
            self._detect(frame, sky, rms)

        self.assertEqual({call.kwargs["satlevel"] for call in detector.call_args_list}, {60000.0 * 1.6})

    def test_detect_cosmic_rays_with_existing_mask(self):
        """Test cosmic ray detection with existing masked pixels."""
        # Create test science data
        rng = np.random.default_rng(1)
        sci_data = rng.poisson(100, (100, 100)).astype(np.float32)

        # Create an existing mask with some pixels masked
        existing_mask = np.zeros((100, 100), dtype=bool)
        existing_mask[10, 10] = True

        # Parameters
        saturation_level = 65000.0
        gain = 1.5
        read_noise = 5.0

        config = {"sigclip": 4.5, "objlim": 5.0}

        mask = detect_cosmic_rays(sci_data, existing_mask, saturation_level, gain, read_noise, config)

        # Check that existing masked pixels are not in the result
        self.assertFalse(mask[10, 10])

    def test_detect_cosmic_rays_astroscrappy_failure(self):
        rng = np.random.default_rng(2)
        sci_data = rng.poisson(100, (100, 100)).astype(np.float32)
        existing_mask = np.zeros((100, 100), dtype=bool)
        saturation_level = 65000.0
        gain = 1.5
        read_noise = 5.0
        config = {"sigclip": 4.5, "objlim": 5.0}

        with patch("weightmask.cosmics.detect_cosmics", side_effect=OSError("injected failure")) as detector:
            with self.assertRaisesRegex(StageFailure, "cosmic_ray.primary") as raised:
                detect_cosmic_rays(sci_data, existing_mask, saturation_level, gain, read_noise, config)
        detector.assert_called_once()
        self.assertEqual(raised.exception.stage, "cosmic_ray.primary")
        self.assertIsInstance(raised.exception.__cause__, OSError)

    def test_zero_primary_and_faint_iterations_are_successfully_disabled(self):
        data = np.ones((16, 16), dtype=np.float32)
        config = {"niter": 0, "faint_cr": {"enable": True, "niter": 0}}
        detector = MagicMock()

        with patch("weightmask.cosmics.detect_cosmics", detector):
            mask = detect_cosmic_rays(data, np.zeros_like(data, bool), 65000.0, 1.0, 0.0, config)

        self.assertFalse(mask.any())
        detector.assert_not_called()

    def test_genuine_zero_cosmic_detections_are_successful(self):
        data = np.ones((16, 16), dtype=np.float32)
        empty = np.zeros_like(data, dtype=bool)

        with patch("weightmask.cosmics.detect_cosmics", return_value=(empty, data)):
            mask = detect_cosmic_rays(
                data,
                empty,
                65000.0,
                1.0,
                0.0,
                {"niter": 1, "dilate_cr": False, "psf_aware": False},
            )

        self.assertFalse(mask.any())

    def test_enabled_faint_cosmic_failure_is_not_an_empty_detection(self):
        data = np.ones((16, 16), dtype=np.float32)
        empty = np.zeros_like(data, dtype=bool)
        config = {
            "niter": 1,
            "dilate_cr": False,
            "psf_aware": False,
            "faint_cr": {"enable": True, "enhancement": "lacosmic", "niter": 1},
        }

        with patch("weightmask.cosmics.detect_cosmics", side_effect=[(empty, data), OSError("faint failure")]):
            with self.assertRaisesRegex(StageFailure, "cosmic_ray.faint") as raised:
                detect_cosmic_rays(data, empty, 65000.0, 1.0, 0.0, config)

        self.assertEqual(raised.exception.stage, "cosmic_ray.faint")
        self.assertIsInstance(raised.exception.__cause__, OSError)

    def test_fast_sepmedfilt7_matches_astroscrappy_bit_for_bit(self):
        rng = np.random.default_rng(17)
        arr = rng.normal(1000.0, 25.0, (140, 110)).astype(np.float32)
        arr[20, 20] = 50000.0
        arr[0, :] = -10.0
        arr[-1, :] = 12345.0
        np.testing.assert_array_equal(_fast_sepmedfilt7(arr, strip=32), sepmedfilt7(arr))

    def test_fast_lacosmic_matches_astroscrappy_bit_for_bit_with_and_without_invar(self):
        frame, sky, rms = self._noise_frame(seed=11, size=192)
        # Inject compact cosmic rays, a grazing track, a bright star, and saturated cores (interior + border)
        frame[40, 50] += 4000.0
        frame[40, 51] += 1800.0
        frame[90:96, 120] += 900.0
        yy, xx = np.mgrid[:192, :192]
        frame += 25000.0 * np.exp(-0.5 * ((yy - 140) ** 2 + (xx - 60) ** 2) / 1.5**2).astype(np.float32)
        frame[25:30, 150:155] = 65000.0
        frame[0:3, 0:3] = 65000.0
        existing = np.zeros(frame.shape, dtype=bool)
        existing[10:15, 10:15] = True

        gain, rn, sat_e = 1.6, 5.0, 60000.0 * 1.6
        invar = (rms**2 + np.maximum(frame - sky, 0.0) / gain).astype(np.float32)

        for var in (None, invar):
            ref1, _ = orig_detect(
                frame,
                inmask=existing,
                invar=var,
                satlevel=sat_e,
                gain=gain,
                readnoise=rn,
                sigclip=8.5,
                objlim=5.0,
                niter=2,
                sepmed=True,
                cleantype="meanmask",
                fsmode="median",
                verbose=False,
            )
            fast1, state = _fast_lacosmic_primary(frame, existing, sat_e, gain, rn, 8.5, 5.0, niter=2, invar=var)
            np.testing.assert_array_equal(fast1, ref1)

            ref2, _ = orig_detect(
                frame,
                inmask=existing | ref1,
                invar=var,
                satlevel=sat_e,
                gain=gain,
                readnoise=rn,
                sigclip=5.0,
                objlim=7.5,
                niter=1,
                sepmed=True,
                cleantype="meanmask",
                fsmode="median",
                verbose=False,
            )
            fast2 = _fast_lacosmic_faint(state, existing | fast1, 5.0, 7.5)
            np.testing.assert_array_equal(fast2, ref2)

    def test_the_search_keeps_astroscrappy_to_one_thread_and_gives_the_others_back(self):
        """Its boxes are too small to share: processes that run side by side took a hundred times longer."""
        openmp = _openmp_of_astroscrappy()
        if openmp is None:
            self.skipTest("astroscrappy was built without OpenMP")
        get_threads, set_threads = openmp
        frame, sky, rms = self._noise_frame(seed=3, size=128)
        frame[40:44, 50] += 4000.0
        seen = []

        def spy(image):
            seen.append(get_threads())
            return laplaceconvolve(image)

        before = get_threads()
        try:
            set_threads(3)
            with patch("weightmask.cosmics.laplaceconvolve", spy):
                detect_cosmic_rays(frame, np.zeros(frame.shape, bool), 60000.0, 1.6, 5.0, {}, rms, sky)
            self.assertEqual(get_threads(), 3)
        finally:
            set_threads(before)
        self.assertGreater(len(seen), 1)
        self.assertEqual(set(seen), {1})

    def test_sparse_dilsat_matches_full_sepmedfilt7_at_borders(self):
        rng = np.random.default_rng(29)
        arr = rng.normal(1000.0, 20.0, (64, 64)).astype(np.float32)
        arr[0:2, 0:2] = 70000.0
        arr[3, 4] = 70000.0
        arr[62:64, 61:64] = 70000.0
        arr[30:35, 30:35] = 70000.0
        sat_f = np.float32(60000.0)

        ref_sat = (arr >= sat_f) & (sepmedfilt7(arr) > sat_f / np.float32(10.0))
        ref = dilate5(ref_sat.astype(np.uint8), 2).astype(np.bool_)
        np.testing.assert_array_equal(_sparse_dilsat(arr, sat_f), ref)

    def test_filter_components_overlapping_coarse_boxes_never_clip_neighbors(self):
        ny, nx = 128, 128
        sky = np.full((ny, nx), 100.0, dtype=np.float32)
        rms = np.full((ny, nx), 10.0, dtype=np.float32)
        sci = sky.copy()
        crmask = np.zeros((ny, nx), dtype=bool)
        crmask[10:22, 10:12] = True
        crmask[20:22, 10:42] = True
        crmask[4:7, 36] = True
        sci[crmask] = 1000.0

        got = _filter_components(crmask, sci, rms, sky, max_area=12, min_contrast=4.0)
        expected = np.zeros_like(crmask)
        expected[4:7, 36] = True
        np.testing.assert_array_equal(got, expected)

    def test_detect_cosmic_rays_nonfinite_without_sky_falls_back_cleanly(self):
        frame, _, _ = self._noise_frame(seed=23, size=64)
        frame[15, 20] = np.nan
        frame[30, 30] += 4000.0
        existing = np.zeros(frame.shape, dtype=bool)
        cfg = {"niter": 2, "psf_aware": False, "faint_cr": {"enable": True, "niter": 1}}

        got = detect_cosmic_rays(frame, existing, 65000.0, 1.5, 5.0, cfg)
        with patch("weightmask.cosmics._ORIG_DETECT_COSMICS", object()):
            ref = detect_cosmic_rays(frame, existing, 65000.0, 1.5, 5.0, cfg)
        np.testing.assert_array_equal(got, ref)

    def test_fast_path_matches_stock_on_sharp_stars_and_subtracted_sky(self):
        frame, sky, rms, _light = self._sharp_stars(fwhm=1.7, size=256, number=200)
        frame[50, 50] += 3000.0
        frame[80:86, 120] += 900.0
        existing = np.zeros(frame.shape, dtype=bool)
        for offset in (0.0, -1000.0):
            got = detect_cosmic_rays(
                frame + offset, existing, 60000.0, 1.6, 5.0, {}, bkg_rms_map=rms, sky_map=sky + offset
            )
            with patch("weightmask.cosmics._ORIG_DETECT_COSMICS", object()):
                ref = detect_cosmic_rays(
                    frame + offset, existing, 60000.0, 1.6, 5.0, {}, bkg_rms_map=rms, sky_map=sky + offset
                )
            np.testing.assert_array_equal(got, ref)

    def test_psf_protection_matches_convolve_float64_rounding(self):
        rng = np.random.default_rng(71)
        sky = np.full((64, 64), 100.0, dtype=np.float32)
        rms = np.full((64, 64), 5.0, dtype=np.float32)
        sci = sky + rng.uniform(50.0, 500.0, (64, 64)).astype(np.float32)
        crmask = np.ones((64, 64), dtype=bool)

        sci_sub = np.maximum(sci - sky, 0.0)
        ref_sum = convolve(sci_sub, np.ones((3, 3), dtype=np.float32), mode="constant", cval=0.0)
        ref_peak = sci_sub / ref_sum
        for fwhm in (1.8, 3.0):
            thresh = _get_psf_peakiness(fwhm) * 1.1
            snr = sci_sub / rms
            if fwhm < 2.355:
                noise = 2.0 * np.sqrt((1 - thresh) ** 2 + 8 * thresh**2)
                thresh = thresh * (1.0 + noise / np.maximum(snr, 5.0))
            expected = crmask & ~((ref_peak < thresh) & (snr > 5.0))
            got = _apply_psf_protection(crmask, sci, fwhm, 1.6, 5.0, rms, sky_map=sky)
            np.testing.assert_array_equal(got, expected)

        # Without a sky map on a float64 frame, keep float64 precision.
        sci64 = sci.astype(np.float64)
        sky_est = np.median(sci64[::10, ::10])
        sci_sub64 = np.maximum(sci64 - sky_est, 0.0)
        ref_sum64 = convolve(sci_sub64, np.ones((3, 3), dtype=np.float32), mode="constant", cval=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ref_peak64 = sci_sub64 / ref_sum64
        thresh = _get_psf_peakiness(3.0) * 1.1
        expected64 = crmask & ~((ref_peak64 < thresh) & ((sci_sub64 / rms) > 5.0))
        got64 = _apply_psf_protection(crmask, sci64, 3.0, 1.6, 5.0, rms, sky_map=None)
        np.testing.assert_array_equal(got64, expected64)

    def test_filter_components_float32_threshold_and_inf_snr(self):
        sky = np.zeros((16, 16), dtype=np.float32)
        rms = np.ones((16, 16), dtype=np.float32)
        sci = np.zeros((16, 16), dtype=np.float32)
        crmask = np.zeros((16, 16), dtype=bool)
        # float32(4.1) rounds slightly below float64(4.1); float32 comparison keeps it while float64 drops it.
        crmask[4, 4] = True
        sci[4, 4] = np.float32(4.1)
        # Component containing +inf SNR is rejected as non-finite.
        crmask[10, 10:12] = True
        sci[10, 10] = np.float32(10.0)
        sci[10, 11] = np.float32(np.inf)

        got = _filter_components(crmask, sci, rms, sky, max_area=12, min_contrast=4.1)
        expected = np.zeros_like(crmask)
        expected[4, 4] = True
        np.testing.assert_array_equal(got, expected)


if __name__ == "__main__":
    unittest.main()
