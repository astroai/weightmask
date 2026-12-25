"""Regression tests for gap-tolerant streak-mask support selection."""

import unittest
from unittest.mock import patch

import numpy as np
from skimage.measure import find_contours

from weightmask.config import section_config
from weightmask.streaks import (
    _contour_candidates,
    _largest_contiguous_run,
    _long_contours,
    _refine_trail_mask,
    _too_bright,
)


def _mask_cfg(**overrides):
    return section_config("streak_masking", {"mask_params": overrides})["mask_params"]


class TestCandidatesAndComponents(unittest.TestCase):
    def test_dropping_short_groups_first_leaves_the_long_contours_as_they_were(self):
        rng = np.random.default_rng(5)
        img = np.clip(rng.normal(0.0, 1.0, (300, 260)), 0.0, None).astype(np.float32)
        rows, cols = np.mgrid[:300, :260]
        img[np.abs(rows - cols - 20) < 3] += 6.0  # a trail
        img[np.abs(np.hypot(rows - 150, cols - 100) - 60) < 2] += 6.0  # a ring: two contours, one inside
        img[40:44, 100:200], img[41, 150] = 6.0, np.nan
        img[299, 100:220] = 6.0
        for level in (1.5, 2.5):
            everything = find_contours(img, level, fully_connected="high")
            for span in (30.0, 100.0, 1000.0):

                def long(contours, span=span):
                    return [c for c in contours if np.hypot(*np.ptp(c, axis=0)) >= span]

                found = _long_contours(img, level, span)
                self.assertLess(len(found), len(everything) / 2)
                expected = long(everything)
                self.assertEqual(len(long(found)), len(expected))
                for ours, theirs in zip(long(found), expected):
                    np.testing.assert_array_equal(ours, theirs)
        self.assertGreater(len(long(everything, 100.0)), 2)

    def test_a_contour_candidate_lies_along_its_bar(self):
        yy, xx = np.mgrid[:300, :400] - np.array([150.0, 200.0])[:, None, None]
        config = section_config("streak_masking")
        for angle in (0, 25, 90, 150):
            with self.subTest(angle=angle):
                along = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
                bar = (np.abs(xx * along[1] - yy * along[0]) < 3) & (np.abs(xx * along[0] + yy * along[1]) < 100)
                (found,) = _contour_candidates(20.0 * bar, None, np.ones(bar.shape), config)
                (x0, y0), (x1, y1) = found["clipped_endpoints"]
                self.assertLess(abs((x1 - x0) * along[1] - (y1 - y0) * along[0]), 6)
                self.assertGreater(abs((x1 - x0) * along[0] + (y1 - y0) * along[1]), 199)
                self.assertLess(np.sin(np.radians(abs(found["angle_deg"] - angle))), 0.02)

    def test_masked_stars_do_not_make_a_component_too_bright(self):
        labeled = np.zeros((40, 60), dtype=int)
        labeled[20:23, 5:55] = 1
        image = np.where(labeled, 5.0, 0.0)
        star = np.zeros(labeled.shape, dtype=bool)
        star[15:28, 20:30] = True
        image[star] = 500.0
        arguments = (labeled, 1, image, np.ones(labeled.shape), 50.0)
        self.assertTrue(_too_bright(*arguments, None)[1])
        self.assertFalse(_too_bright(*arguments, star)[1])


class TestGapTolerantStreakSupport(unittest.TestCase):
    def test_fan_candidate_uses_its_own_spatially_varying_noise(self):
        yy, xx = np.indices((120, 40))
        sideband = (xx < 10) | (xx >= 30)
        alternating = np.where((yy + xx) % 2, -1.0, 1.0).astype(np.float32)
        low_noise = np.zeros(yy.shape, dtype=np.float32)
        low_noise[sideband] = 0.1 * alternating[sideband]
        low_noise[:, 16:25] += 2.0
        high_noise = np.zeros(yy.shape, dtype=np.float32)
        high_noise[sideband] = 10.0 * alternating[sideband]
        high_noise[:, 20] += 5.0

        def strip(sampled):
            return {
                "sampled": sampled,
                "inside": np.ones(sampled.shape, dtype=bool),
                "y_coords": yy,
                "x_coords": xx,
            }

        strips = [strip(low_noise), strip(low_noise)] + [strip(high_noise) for _ in range(10)]
        candidate = {"source": "houghpeaks", "clipped_endpoints": ((20, 0), (20, 119))}
        config = _mask_cfg(
            padding=0,
            profile_percentile=50,
            profile_sigma_threshold=3.0,
            min_col_hit_fraction=0.2,
            min_row_hit_fraction=0.2,
            max_support_width=4,
        )
        with (
            patch("weightmask.streaks._sample_trail_strip", side_effect=strips),
            patch("weightmask.streaks._refit_endpoints_from_strip", return_value=candidate["clipped_endpoints"]),
        ):
            mask, info = _refine_trail_mask(np.zeros_like(low_noise), np.ones_like(low_noise), candidate, config)

        self.assertFalse(mask.any())
        self.assertEqual(info["reject_reason"], "width_over_max")

    def test_winning_fan_retains_its_recomputed_scatter_for_acceptance(self):
        yy, xx = np.indices((120, 40))
        sideband = (xx < 10) | (xx >= 30)
        alternating = np.where((yy + xx) % 2, -1.0, 1.0).astype(np.float32)
        high_noise = np.zeros(yy.shape, dtype=np.float32)
        high_noise[sideband] = 10.0 * alternating[sideband]
        high_noise[:, 16:25] += 50.0
        low_noise = np.zeros(yy.shape, dtype=np.float32)
        low_noise[sideband] = 0.1 * alternating[sideband]
        low_noise[:, 19:22] += 1.0

        def strip(sampled):
            return {
                "sampled": sampled,
                "inside": np.ones(sampled.shape, dtype=bool),
                "y_coords": yy,
                "x_coords": xx,
            }

        strips = [strip(high_noise), strip(high_noise)] + [strip(low_noise) for _ in range(10)]
        candidate = {"source": "houghpeaks", "clipped_endpoints": ((20, 0), (20, 119))}
        config = _mask_cfg(
            padding=0,
            profile_percentile=50,
            profile_sigma_threshold=3.0,
            min_col_hit_fraction=0.2,
            min_row_hit_fraction=0.2,
            max_support_width=4,
        )
        with (
            patch("weightmask.streaks._sample_trail_strip", side_effect=strips),
            patch("weightmask.streaks._refit_endpoints_from_strip", return_value=candidate["clipped_endpoints"]),
        ):
            mask, info = _refine_trail_mask(np.zeros_like(low_noise), np.ones_like(low_noise), candidate, config)

        self.assertGreater(mask.sum(), 300)
        self.assertEqual(info["support_width"], 3)

    def test_narrow_refit_cannot_replace_a_coherent_trail_with_a_short_fragment(self):
        rng = np.random.default_rng(0)
        yy, xx = np.indices((200, 40))
        strips = []
        for rows, columns in ((slice(5, 195), slice(18, 23)), (slice(60, 100), slice(20, 21))):
            sampled = rng.normal(0, 0.1, yy.shape).astype(np.float32)
            sampled[rows, columns] += 20
            strips.append({"sampled": sampled, "inside": np.ones(yy.shape, bool), "y_coords": yy, "x_coords": xx})
        candidate = {"source": "houghpeaks", "clipped_endpoints": ((20, 0), (20, 199))}
        config = _mask_cfg(
            padding=0,
            profile_percentile=85,
            min_col_hit_fraction=0.1,
            min_row_hit_fraction=0.5,
            max_support_width=8,
        )
        data = np.zeros(yy.shape, np.float32)
        with (
            patch("weightmask.streaks._sample_trail_strip", side_effect=strips),
            patch("weightmask.streaks._refit_endpoints_from_strip", return_value=candidate["clipped_endpoints"]),
        ):
            mask, info = _refine_trail_mask(data, np.ones_like(data), candidate, config)
        self.assertGreater(info["row_hit_fraction"], 0.9)
        self.assertGreater(mask.sum(), 900)

    def test_a_narrower_line_does_not_win_with_half_of_the_trail(self):
        """The other line bridges the gap at a bright star (2785842p, ccd26)."""
        rng = np.random.default_rng(0)
        yy, xx = np.indices((400, 40))
        candidate = {"source": "houghpeaks", "clipped_endpoints": ((20, 0), (20, 399))}
        narrow, whole = (rng.normal(0, 0.1, yy.shape).astype(np.float32) for _ in range(2))
        narrow[np.r_[5:200, 260:395], 18:23] += 20
        whole[np.r_[5:220, 240:395], 17:23] += 20
        for order in ((narrow, whole), (whole, narrow)):
            strips = [
                {"sampled": sampled, "inside": np.ones(yy.shape, bool), "y_coords": yy, "x_coords": xx}
                for sampled in order
            ]
            data = np.zeros(yy.shape, np.float32)
            with (
                patch("weightmask.streaks._sample_trail_strip", side_effect=strips),
                patch("weightmask.streaks._refit_endpoints_from_strip", return_value=candidate["clipped_endpoints"]),
            ):
                mask, info = _refine_trail_mask(data, np.ones_like(data), candidate, _mask_cfg(padding=0))
            self.assertGreater(info["row_hit_fraction"], 0.9)
            self.assertTrue(mask[20:200, 20].all() and mask[260:380, 20].all())

    def test_short_gaps_do_not_truncate_one_validated_trail(self):
        support = np.zeros(2200, dtype=bool)
        support[100:1100] = True
        support[1120:1380] = True  # 19 missing samples
        support[1400:1660] = True  # 19 missing samples
        support[2100:2140] = True  # a distant, unrelated run

        selected = _largest_contiguous_run(support, max_gap=24)

        self.assertTrue(selected[100:1100].all())
        self.assertTrue(selected[1120:1380].all())
        self.assertTrue(selected[1400:1660].all())
        self.assertFalse(selected[1100:1120].any())
        self.assertFalse(selected[2100:2140].any())

    def test_short_isolated_runs_are_not_used_as_gap_bridges(self):
        support = np.zeros(160, dtype=bool)
        support[10:50] = True
        support[58:62] = True
        support[70:110] = True

        selected = _largest_contiguous_run(support, max_gap=24, min_run_length=8)

        self.assertTrue(selected[10:50].all())
        self.assertTrue(selected[70:110].all())
        self.assertFalse(selected[58:62].any())

    def test_minimum_run_length_also_rejects_a_single_short_run(self):
        support = np.zeros(100, dtype=bool)
        support[10:14] = True
        self.assertFalse(_largest_contiguous_run(support, max_gap=24, min_run_length=8).any())

    def test_masked_samples_do_not_split_support_or_become_detection(self):
        support = np.zeros(160, dtype=bool)
        support[10:50] = support[90:130] = True
        valid = np.ones_like(support)
        valid[50:90] = False
        selected = _largest_contiguous_run(support, min_run_length=8, valid=valid)
        self.assertTrue(selected[10:50].all())
        self.assertTrue(selected[90:130].all())
        self.assertFalse(selected[50:90].any())

    def test_zero_gap_retains_the_longest_run_only(self):
        support = np.zeros(100, dtype=bool)
        support[10:30] = True
        support[40:55] = True

        selected = _largest_contiguous_run(support, max_gap=0)

        self.assertTrue(selected[10:30].all())
        self.assertFalse(selected[40:55].any())

    def test_only_full_span_hough_candidates_may_bridge_gaps(self):
        data = np.zeros((120, 260), dtype=np.float32)
        for start, stop in ((20, 70), (90, 140), (160, 220)):
            data[59:62, start:stop] = 20.0
        candidate = {
            "clipped_endpoints": ((10.0, 60.0), (240.0, 60.0)),
            "span": 230.0,
            "edge_touches": 2,
        }
        mask_cfg = _mask_cfg(
            strip_length=256,
            strip_width=80,
            profile_sigma_threshold=1.0,
            profile_percentile=50.0,
            padding=1,
            min_mask_pixels=10,
            min_row_hits=3,
            min_row_hit_fraction=0.1,
            min_col_hit_fraction=0.1,
            max_support_width=30,
            max_row_gap=20,
        )
        rms = np.ones_like(data)

        contour_candidate = dict(candidate, source="contours")
        contour_mask, _ = _refine_trail_mask(data, rms, contour_candidate, mask_cfg)
        self.assertEqual(int(np.count_nonzero(contour_mask[59:62, 20:70])), 0)
        self.assertGreater(int(np.count_nonzero(contour_mask[59:62, 160:220])), 0)

        hough_candidate = dict(candidate, source="houghpeaks")
        hough_mask, _ = _refine_trail_mask(data, rms, hough_candidate, mask_cfg)
        for start, stop in ((20, 70), (90, 140), (160, 220)):
            self.assertGreater(int(np.count_nonzero(hough_mask[59:62, start:stop])), 0)


if __name__ == "__main__":
    unittest.main()
