"""Regression tests for the weightmask defect-review fix list (2026-09-05).

Each test pins one fix behaviorally (observable result, not source text):
- process_all_hdus computes each flat HDU mask exactly once, in its worker
  (the on-disk reuse added later keys on the flat's identity; this pins the
  per-HDU compute count, which a missing flat path keeps uncached)
- unknown streak mode raises instead of silently returning zeros
- non-finite inverse variance sets INVALID_VARIANCE and zeroes weight end to end
- CR niter config is forwarded to astroscrappy (yml pins niter: 2)
"""

import contextlib
import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import fitsio
import numpy as np

from weightmask import bad as bad_mod
from weightmask import cosmics as cosmics_mod
from weightmask import mef as cli_mod
from weightmask.bad import detect_blanked_pixels, detect_non_illuminated
from weightmask.config import configuration_errors, default_config, resolve_config, section_config
from weightmask.contract import QualityBit, build_weight_product
from weightmask.cosmics import _filter_faint_components
from weightmask.mef import _veto_dead_ccd_hdus, process_all_hdus
from weightmask.objects import ObjectDetection
from weightmask.process import process_image
from weightmask.products import _StreamingMapWriter, rescale_confidence_to_global
from weightmask.satur import grow_bleed_trails
from weightmask.streaks import StreakDetection
from weightmask.variance import _calculate_inverse_variance_theoretical as f


def _tiny_flat_config():
    return {
        "flat_masking": {
            "local_filter_size": 3,
            "local_low_thresh": 0.5,
            "local_high_thresh": 2.0,
            "col_enable": False,
        }
    }


class TestRetiredConfig(unittest.TestCase):
    def test_retired_keys_are_rejected_even_when_disabled(self):
        for section, key in (
            ("saturation", "method"),
            ("variance", "unbias_variance"),
            ("variance", "flat_fielded_poisson"),
            ("variance", "readnoise_keyword"),
            ("streak_masking", "method"),
            ("dark_masking", "local_high_thresh"),
            ("dark_masking", "col_enable"),
            ("dark_masking", "unknown_key"),
        ):
            with self.subTest(section=section, key=key):
                self.assertTrue(configuration_errors({section: {key: False}}))

    def test_canonical_config_uses_current_options(self):
        config = default_config()
        self.assertEqual(configuration_errors(config), [])
        self.assertNotIn("method", config["saturation"])
        self.assertNotIn("flat_fielded_poisson", config["variance"])

    def test_retired_saturation_plateau_percentile_is_rejected(self):
        self.assertTrue(configuration_errors({"saturation": {"histogram_params": {"plateau_percentile": 99.8}}}))

    def test_process_rejects_retired_keys_before_running_stages(self):
        for section, key in (
            ("variance", "unbias_variance"),
            ("variance", "flat_fielded_poisson"),
            ("variance", "readnoise_keyword"),
            ("streak_masking", "method"),
            ("streak_masking", "dilation_radius"),
        ):
            config = {section: {key: False}}
            config.setdefault("streak_masking", {})["enable"] = False
            with self.subTest(section=section, key=key):
                with patch("weightmask.process.estimate_background", side_effect=AssertionError("stage ran")):
                    with self.assertRaises(ValueError):
                        process_image(np.ones((16, 16), dtype=np.float32), {}, None, config)


class TestSingleFlatPrecompute(unittest.TestCase):
    def test_each_flat_hdu_computed_once(self):
        config = _tiny_flat_config()
        flat_data = np.ones((32, 32), dtype=np.float32)
        hdu = MagicMock()
        hdu.read.return_value = flat_data
        hdu.read_header.return_value = fitsio.FITSHDR()
        hdul_flat = [None, hdu]
        hdul_input = MagicMock()
        hdul_input.__len__.return_value = 2
        hdul_input.__getitem__.side_effect = lambda i: hdu

        calls = []

        def counting_compute(data, cfg, tile):
            calls.append(tile)
            return np.zeros((32, 32), dtype=bool)

        # Tactic D: the sequential pre-loop reads medians only; the worker
        # computes each HDU's mask exactly once via the miss path, so run
        # the real process_hdu and count real compute calls end to end. The
        # compute seam lives in weightmask.bad, behind the cache wrapper.
        with (
            patch.object(bad_mod, "compute_flat_bad_mask", side_effect=counting_compute),
            patch.object(cli_mod, "make_output_writers", return_value={}),
            patch.object(cli_mod, "store_output_maps"),
            patch.object(cli_mod, "flush_hdu_output"),
        ):
            n = process_all_hdus([1], hdul_input, hdul_flat, config, {}, flat_path="flat.fits")

        self.assertEqual(n, 1)
        self.assertEqual(len(calls), 1)  # one HDU -> exactly one mask compute, in its worker
        # Worker miss path uses effective_tile_size (32x32 → 16), matching process_image.
        self.assertEqual(calls[0], 16)


class TestInvalidVarianceEndToEnd(unittest.TestCase):
    def test_nan_ivar_sets_bit_and_zeroes_weight(self):
        invar = np.ones((16, 16), dtype=np.float32)
        invar[3, 3] = np.nan
        invar[4, 4] = -1.0
        mask = np.zeros((16, 16), dtype=np.uint32)
        product = build_weight_product(invar, mask)
        qmask = product.quality_mask
        self.assertTrue(bool(qmask[3, 3] & int(QualityBit.INVALID_VARIANCE)))
        self.assertTrue(bool(qmask[4, 4] & int(QualityBit.INVALID_VARIANCE)))
        self.assertEqual(product.weight[3, 3], 0.0)
        self.assertEqual(product.weight[4, 4], 0.0)
        self.assertGreater(product.weight[0, 0], 0.0)


class TestInvalidVarianceWritten(unittest.TestCase):
    def test_nan_ivar_sets_bit_on_disk(self):
        shape = (32, 32)

        def fake_ivar(_cfg, sky_map, *_args, **_kwargs):
            out = np.full(sky_map.shape, 0.01, dtype=np.float32)
            out[3, 3] = np.nan
            out[4, 4] = -1.0
            return out

        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "sci.fits")
            fp = os.path.join(tmp, "flat.fits")
            rng = np.random.default_rng(0)
            fitsio.write(sp, (1000 + 10 * rng.standard_normal(shape)).astype(np.float32), clobber=True)
            fitsio.write(fp, np.ones(shape, dtype=np.float32), clobber=True)
            paths = {
                "out_map_path": os.path.join(tmp, "o.weight.fits"),
                "out_mask_path": os.path.join(tmp, "o.mask.fits"),
                "out_invvar_path": os.path.join(tmp, "o.ivar.fits"),
                "out_sky_path": None,
                "out_weight_raw_path": None,
                "individual_mask_paths": {},
            }
            cfg = default_config()
            cfg["streak_masking"]["enable"] = False
            with patch("weightmask.process.calculate_inverse_variance", side_effect=fake_ivar):
                with fitsio.FITS(sp) as hi, fitsio.FITS(fp) as hf:
                    n = process_all_hdus([0], hi, hf, cfg, paths, flat_path=fp, input_path=sp, max_workers=1)
            self.assertEqual(n, 1)
            with fitsio.FITS(paths["out_mask_path"]) as f:
                mask = f[0].read()
            with fitsio.FITS(paths["out_invvar_path"]) as f:
                ivar = f[0].read()
            with fitsio.FITS(paths["out_map_path"]) as f:
                weight = f[0].read()
            invalid_bit = int(QualityBit.INVALID_VARIANCE)
            self.assertTrue(bool(mask[3, 3] & invalid_bit))
            self.assertTrue(bool(mask[4, 4] & invalid_bit))
            self.assertEqual(float(ivar[3, 3]), 0.0)
            self.assertEqual(float(ivar[4, 4]), 0.0)
            self.assertTrue(np.isfinite(ivar).all())
            self.assertEqual(float(weight[3, 3]), 0.0)
            self.assertEqual(float(weight[4, 4]), 0.0)


class TestProcessImageConfigIsolation(unittest.TestCase):
    def test_process_image_does_not_mutate_variance_config(self):
        cfg = default_config()
        cfg["streak_masking"]["enable"] = False
        self.assertNotIn("gain", cfg["variance"])
        rng = np.random.default_rng(1)
        data = (1000 + 10 * rng.standard_normal((48, 48))).astype(np.float32)
        process_image(data, {"GAIN": 2.5, "RDNOISE": 5.0}, np.ones_like(data), cfg, tile_size=32)
        self.assertNotIn("gain", cfg["variance"])
        self.assertNotIn("read_noise", cfg["variance"])


def _detector_prior_config():
    return {"saturation": {"mask_bleed_trails": False}, "streak_masking": {"enable": True}}


def _run_with_detector_prior(detector_result, detector_prior, bad_mask=None):
    shape = (8, 8)
    seen = {}

    def capture(_data_sub, _bkg_rms_map, existing_mask, _streak_cfg):
        seen["exclude"] = np.array(existing_mask, copy=True)
        return StreakDetection(np.array(detector_result, copy=True), {})

    zero_mask = np.zeros(shape, dtype=bool)
    background = (np.zeros(shape, dtype=np.float32), np.ones(shape, dtype=np.float32))
    with (
        patch("weightmask.process.detect_saturated_pixels", return_value=(100.0, "test", zero_mask.copy())),
        patch("weightmask.process.estimate_background", return_value=background),
        patch("weightmask.process.detect_cosmic_rays", return_value=zero_mask.copy()),
        patch("weightmask.process.detect_objects", return_value=ObjectDetection(zero_mask.copy(), zero_mask.copy())),
        patch("weightmask.process.calculate_inverse_variance", return_value=np.ones(shape, dtype=np.float32)),
        patch("weightmask.process.detect_streaks", side_effect=capture),
    ):
        result = process_image(
            np.zeros(shape, dtype=np.float32),
            {},
            np.ones(shape, dtype=np.float32),
            _detector_prior_config(),
            detector_prior=detector_prior,
            bad_mask=bad_mask,
        )
    return result, seen


class TestDetectorPriorContract(unittest.TestCase):
    def test_shape_mismatch_is_rejected_explicitly(self):
        with self.assertRaisesRegex(ValueError, "detector prior shape"):
            process_image(
                np.zeros((8, 8), dtype=np.float32),
                {},
                np.ones((8, 8), dtype=np.float32),
                _detector_prior_config(),
                detector_prior=np.zeros((7, 8), dtype=bool),
            )

    def test_non_contiguous_prior_is_accepted_and_propagated(self):
        base = np.zeros((8, 16), dtype=bool)
        base[2, 6] = True
        prior = base[:, ::2]

        _result, seen = _run_with_detector_prior(np.zeros((8, 8), dtype=bool), prior)

        self.assertFalse(prior.flags.c_contiguous)
        np.testing.assert_array_equal(seen["exclude"], prior)

    def test_prior_is_not_mutated(self):
        storage = np.zeros((8, 16), dtype=bool)
        prior = storage[:, ::2]
        prior[2, 3] = 1
        before = storage.copy()

        _run_with_detector_prior(np.zeros((8, 8), dtype=bool), prior)

        self.assertFalse(prior.flags.c_contiguous)
        np.testing.assert_array_equal(storage, before)

    def test_prior_is_added_to_existing_streak_exclusion(self):
        prior = np.zeros((8, 8), dtype=bool)
        prior[2, 3] = True
        bad_mask = np.zeros((8, 8), dtype=bool)
        bad_mask[5, 6] = True

        _result, seen = _run_with_detector_prior(np.zeros((8, 8), dtype=bool), prior, bad_mask=bad_mask)

        self.assertTrue(seen["exclude"][2, 3])
        self.assertTrue(seen["exclude"][5, 6])

    def test_prior_only_pixels_do_not_receive_streak_bits(self):
        prior = np.zeros((8, 8), dtype=bool)
        prior[2, 3] = True

        mask, _ivar, weight, _confidence, _sky, _header = _run_with_detector_prior(np.zeros((8, 8), dtype=bool), prior)[
            0
        ]

        self.assertEqual(int(mask[2, 3] & int(QualityBit.STREAK)), 0)
        self.assertGreater(weight[2, 3], 0.0)

    def test_detector_overlap_with_prior_is_not_reported_as_a_streak(self):
        prior = np.zeros((8, 8), dtype=bool)
        prior[2, 3] = True
        confirmed = prior.copy()
        confirmed[5, 6] = True

        mask, *_rest = _run_with_detector_prior(confirmed, prior)[0]

        self.assertEqual(int(mask[2, 3] & int(QualityBit.STREAK)), 0)
        self.assertNotEqual(int(mask[5, 6] & int(QualityBit.STREAK)), 0)


class TestElixirKeepMap(unittest.TestCase):
    def test_keep_map_zero_sets_bad_bit(self):
        shape = (48, 48)
        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "sci.fits")
            fp = os.path.join(tmp, "flat.fits")
            bp = os.path.join(tmp, "keep.fits")
            rng = np.random.default_rng(2)
            fitsio.write(sp, (1000 + 30 * rng.standard_normal(shape)).astype(np.float32), clobber=True)
            fitsio.write(fp, np.ones(shape, dtype=np.float32), clobber=True)
            keep = np.ones(shape, dtype=np.uint8)
            keep[7, 11] = 0
            fitsio.write(bp, keep, clobber=True)
            paths = {
                "out_map_path": os.path.join(tmp, "o.weight.fits"),
                "out_mask_path": os.path.join(tmp, "o.mask.fits"),
                "out_invvar_path": None,
                "out_sky_path": None,
                "out_weight_raw_path": None,
                "individual_mask_paths": {},
            }
            cfg = default_config()
            cfg["streak_masking"]["enable"] = False
            with fitsio.FITS(sp) as hi, fitsio.FITS(fp) as hf, fitsio.FITS(bp) as hb:
                n = process_all_hdus(
                    [0], hi, hf, cfg, paths, flat_path=fp, input_path=sp, hdul_badpix=hb, badpix_path=bp, max_workers=1
                )
            self.assertEqual(n, 1)
            with fitsio.FITS(paths["out_mask_path"]) as f:
                mask = f[0].read()
            self.assertTrue(bool((mask[7, 11] & int(QualityBit.BAD_PIXEL)) != 0))


class TestDeadCcdVeto(unittest.TestCase):
    def test_outlier_hdu_goes_fully_bad(self):
        masks = {i: np.zeros((8, 8), dtype=bool) for i in range(1, 9)}
        meds = {i: 0.94 for i in range(1, 9)}
        meds[4] = 1.53
        _veto_dead_ccd_hdus(masks, meds, section_config("flat_masking"))
        self.assertTrue(bool(masks[4].all()))
        for i in range(1, 9):
            if i != 4:
                self.assertFalse(bool(masks[i].any()))

    def test_agreeing_ccds_untouched(self):
        masks = {i: np.zeros((8, 8), dtype=bool) for i in range(1, 9)}
        meds = {i: 0.94 + 0.001 * i for i in range(1, 9)}
        _veto_dead_ccd_hdus(masks, meds, section_config("flat_masking"))
        for i in range(1, 9):
            self.assertFalse(bool(masks[i].any()))

    def test_small_run_skipped(self):
        masks = {0: np.zeros((8, 8), dtype=bool)}
        _veto_dead_ccd_hdus(masks, {0: 99.0}, section_config("flat_masking"))
        self.assertFalse(bool(masks[0].any()))


class TestConfidenceGlobalHookup(unittest.TestCase):
    def test_confidence_mode_uses_global_p99(self):
        cfg = default_config()
        cfg["streak_masking"]["enable"] = False
        cfg["output_params"]["output_map_format"] = "confidence"
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "s.fits")
            fp = os.path.join(tmp, "f.fits")
            s1 = (1000 + 30 * rng.standard_normal((64, 64))).astype(np.float32)
            s2 = (4000 + 60 * rng.standard_normal((64, 64))).astype(np.float32)
            fitsio.write(sp, None, clobber=True)
            with fitsio.FITS(sp, "rw") as f:
                f.write(s1)
                f.write(s2)
            # The flat must mirror the science layout (empty primary, then one
            # image HDU per science HDU). A flat written as a single image sits
            # at index 0 and is off by one against science HDUs 1 and 2, which
            # used to fall through to a silent unit flat.
            fitsio.write(fp, None, clobber=True)
            with fitsio.FITS(fp, "rw") as f:
                f.write(np.ones((64, 64), dtype=np.float32))
                f.write(np.ones((64, 64), dtype=np.float32))
            paths = {
                "out_map_path": os.path.join(tmp, "o.conf.fits"),
                "out_mask_path": None,
                "out_invvar_path": None,
                "out_sky_path": None,
                "out_weight_raw_path": None,
                "individual_mask_paths": {},
            }
            with fitsio.FITS(sp) as hi, fitsio.FITS(fp) as hf:
                n = process_all_hdus([1, 2], hi, hf, cfg, paths, flat_path=fp)
            self.assertEqual(n, 2)
            with fitsio.FITS(os.path.join(tmp, "o.conf.fits")) as f:
                c1, c2 = f[1].read(), f[2].read()
            # low-sky HDU pins 1.0; high-sky HDU scales down -> comparable
            self.assertAlmostEqual(float(np.percentile(c1[c1 > 0], 99)), 1.0, places=2)
            self.assertLess(float(np.percentile(c2[c2 > 0], 99)), 0.5)


class TestDarkLeg(unittest.TestCase):
    def test_dark_hot_pixels_join_bad(self):
        cfg = default_config()
        cfg["streak_masking"]["enable"] = False
        rng = np.random.default_rng(0)
        with tempfile.TemporaryDirectory() as tmp:
            sci = (1000 + 30 * rng.standard_normal((64, 64))).astype(np.float32)
            sp = os.path.join(tmp, "s.fits")
            fp = os.path.join(tmp, "f.fits")
            dp = os.path.join(tmp, "d.fits")
            fitsio.write(sp, sci, clobber=True)
            fitsio.write(fp, np.ones((64, 64), dtype=np.float32), clobber=True)
            dark = np.full((64, 64), 5.0, dtype=np.float32)
            dark[10, 10] = 500.0
            fitsio.write(dp, dark, clobber=True)
            paths = {
                "out_map_path": os.path.join(tmp, "o.weight.fits"),
                "out_mask_path": os.path.join(tmp, "o.mask.fits"),
                "out_invvar_path": None,
                "out_sky_path": None,
                "out_weight_raw_path": None,
                "individual_mask_paths": {},
            }
            with fitsio.FITS(sp) as hi, fitsio.FITS(fp) as hf, fitsio.FITS(dp) as hd:
                n = process_all_hdus([0], hi, hf, cfg, paths, flat_path=fp, hdul_dark=hd)
            self.assertEqual(n, 1)
            with fitsio.FITS(os.path.join(tmp, "o.mask.fits")) as f:
                m = f[0].read()
            self.assertTrue(bool(m[10, 10] & 1))


class TestGlobalConfidenceRescale(unittest.TestCase):
    def test_rescale_matches_global_p99(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "conf.fits")
            hdul = [None, None, None]
            w = _StreamingMapWriter(path, hdul, None)
            hdr = {}
            # Global normalization runs once on raw weights, before any clipping.
            w.write(1, np.ones((8, 8), dtype=np.float32), hdr, "C1")
            w.write(2, np.full((8, 8), 10.0, dtype=np.float32), hdr, "C2")
            cfg = resolve_config({"output_params": {"output_map_format": "confidence"}})
            rescale_confidence_to_global({"out_map_path": path}, {"map": w}, cfg)

            with fitsio.FITS(path) as f:
                # global p99 ~10: HDU1 -> 0.1, HDU2 stays 1.0
                self.assertAlmostEqual(float(f[1].read().mean()), 0.1, places=5)
                self.assertAlmostEqual(float(f[2].read().mean()), 1.0, places=5)

    def test_skip_when_weight_format(self):
        # Must not touch anything when the map product holds weight.
        rescale_confidence_to_global(
            {"out_map_path": "/nonexistent.fits"},
            {},
            resolve_config({"output_params": {"output_map_format": "weight"}}),
        )


class TestFlatNoiseVariance(unittest.TestCase):
    def test_term_raises_calibrated_variance_more_below_median(self):
        sky = np.full((32, 32), 2700.0, dtype=np.float64)
        flat = np.ones((32, 32))
        flat[:, :8] = 0.7
        base = f(sky, flat, 1.5, 5.0, 1e-9)
        with_term = f(sky, flat, 1.5, 5.0, 1e-9, 0.003)
        added_variance = np.reciprocal(with_term) - np.reciprocal(base)
        np.testing.assert_allclose(added_variance[16, [16, 2]], [65.61, 93.72857142857143], rtol=1e-5)
        same = f(sky, flat, 1.5, 5.0, 1e-9, 0.0)
        np.testing.assert_array_equal(same, base)


class TestBleedAdaptiveCap(unittest.TestCase):
    def _setup(self):
        sci = np.full((200, 20), 100.0, dtype=np.float32)
        sci[:, 10] = 5000.0  # bright column well above sky+5σ everywhere
        sci[100, 10] = 60000.0
        sat = np.zeros((200, 20), dtype=bool)
        sat[100, 10] = True
        sky = np.full((200, 20), 100.0, dtype=np.float32)
        rms = np.full((200, 20), 10.0, dtype=np.float32)
        return sci, sat, sky, rms

    def test_adaptive_shrinks_single_pixel_core(self):
        sci, sat, sky, rms = self._setup()
        base = {
            "mask_bleed_trails": True,
            "bleed_thresh_sigma": 5.0,
            "bleed_grow_vertical": 50,
            "bleed_grow_horizontal": 0,
        }
        fixed = grow_bleed_trails(sci, sat, sky, rms, dict(base))
        adap = grow_bleed_trails(
            sci,
            sat,
            sky,
            rms,
            {
                **base,
                "bleed_adaptive_cap": True,
                "bleed_cap_core_factor": 3.0,
                "bleed_cap_min": 20,
                "bleed_cap_max": 200,
            },
        )
        # core_rows=1 -> cap=clip(3,20,200)=20: stops at ±20 while fixed runs to ±50
        self.assertTrue(bool(adap[80:121, 10].all()))
        self.assertFalse(bool(adap[79, 10]))
        self.assertTrue(bool(fixed[50:151, 10].all()))
        self.assertLessEqual(int(adap.sum()), int(fixed.sum()))


class TestFaintCrGate(unittest.TestCase):
    def test_worm_kept_single_dropped(self):
        sci = np.full((32, 32), 100.0, dtype=np.float32)
        rms = np.full((32, 32), 10.0, dtype=np.float32)
        raw = np.zeros((32, 32), dtype=bool)
        raw[5, 5:10] = True  # 5px worm
        sci[5, 5:10] = 500.0
        raw[20, 20] = True  # single-pixel hit
        sci[20, 20] = 500.0
        kept = _filter_faint_components(
            raw,
            sci,
            rms,
            {"min_component_area": 3, "max_component_area": 12, "min_elongation": 2.0, "min_contrast_sigma": 4.0},
        )
        self.assertTrue(bool(kept[5, 5:10].all()))
        self.assertFalse(bool(kept[20, 20]))

    def test_empty_in_empty_out(self):
        sci = np.full((16, 16), 100.0, dtype=np.float32)
        out = _filter_faint_components(
            np.zeros((16, 16), dtype=bool), sci, None, default_config()["cosmic_ray"]["faint_cr"]
        )
        self.assertEqual(int(out.sum()), 0)


class TestCosmicNiterForwarding(unittest.TestCase):
    def test_niter_reaches_astroscrappy(self):
        data = np.full((32, 32), 100.0, dtype=np.float32)
        existing = np.zeros((32, 32), dtype=bool)
        rms = np.full((32, 32), 10.0, dtype=np.float32)
        seen = {}

        def fake_detect(sci, **kwargs):
            seen.update(kwargs)
            return np.zeros(sci.shape, dtype=bool), None

        with patch.object(cosmics_mod, "detect_cosmics", side_effect=fake_detect):
            out = cosmics_mod.detect_cosmic_rays(
                data,
                existing,
                60000.0,
                1.5,
                5.0,
                {"sigclip": 8.5, "objlim": 15.0, "niter": 2, "psf_aware": False, "faint_cr": {"enable": False}},
                bkg_rms_map=rms,
            )
        self.assertEqual(seen.get("niter"), 2)
        self.assertEqual(out.shape, (32, 32))


class TestNonIlluminatedNoData(unittest.TestCase):
    def test_datasec_parses_to_exact_complement(self):
        hdr = {"DATASEC": "[33:2080,1:4612]", "CCDSIZE": "[1:2048,1:4612]"}
        m = detect_non_illuminated((4644, 2112), hdr)
        self.assertEqual(m.shape, (4644, 2112))
        self.assertFalse(bool(m[0, 32]))
        self.assertFalse(bool(m[4611, 2079]))
        self.assertTrue(bool(m[0, 0]))
        self.assertTrue(bool(m[0, 31]))
        self.assertTrue(bool(m[0, 2080]))
        self.assertTrue(bool(m[0, 2111]))
        self.assertTrue(bool(m[4612, 1000]))
        self.assertTrue(bool(m[4643, 1000]))
        self.assertEqual(int(m.sum()), 4644 * 2112 - 4612 * 2048)

    def test_a_datasec_that_does_not_fit_the_image_describes_another_array(self):
        # What a trimmed MegaCam image keeps from its raw header.
        for section in ("[33:2080,1:4612]", "[0033:2048,1:4613]", "[-3:100,1:4612]"):
            with self.subTest(section=section):
                self.assertFalse(detect_non_illuminated((4612, 2048), {"DATASEC": section}).any())
        # A mosaic of two or more CCDs with the header of the first.
        for shape in ((4644, 4224), (9288, 8448)):
            with self.subTest(shape=shape):
                self.assertFalse(detect_non_illuminated(shape, {"DATASEC": "[33:2080,1:4612]"}).any())

    def test_missing_or_malformed_falls_back_to_empty(self):
        for hdr in ({}, {"DATASEC": None}, {"DATASEC": "nonsense"}, {"DATASEC": "[0:0,0:0]"}):
            m = detect_non_illuminated((64, 64), hdr)
            self.assertFalse(bool(m.any()))

    @staticmethod
    def _frame(level, noise, shape=(64, 64)):
        data = np.random.default_rng(3).normal(level, noise, shape).astype(np.float32)
        data[:, 20:23] = 0.0
        return data

    def test_blanked_pixels_are_found_only_under_a_bright_sky(self):
        config = {"zero_sky_sigma": 5.0}
        expected = np.zeros((64, 64), dtype=bool)
        expected[:, 20:23] = True
        frame = self._frame(300.0, 15.0)
        np.testing.assert_array_equal(detect_blanked_pixels(frame, config), expected)
        # BZERO + BSCALE * value leaves a rounding error, as in MegaCam exposure 1651279p.
        frame[:, 20:23] = 7.275958e-12
        np.testing.assert_array_equal(detect_blanked_pixels(frame, config), expected)
        # A subtracted or very faint sky makes 0 an ordinary value.
        for level, noise in ((0.0, 15.0), (40.0, 10.0)):
            with self.subTest(level=level, noise=noise):
                self.assertFalse(detect_blanked_pixels(self._frame(level, noise), config).any())
        counts = np.random.default_rng(4).poisson(2.0, (64, 64)).astype(np.float32)
        self.assertFalse(detect_blanked_pixels(counts, config).any())
        self.assertFalse(detect_blanked_pixels(self._frame(300.0, 15.0), {"zero_sky_sigma": 0}).any())

    def test_blanked_pixels_ignore_masked_and_degenerate_frames(self):
        config = {"zero_sky_sigma": 5.0}
        exclude = np.zeros((64, 64), dtype=bool)
        exclude[:, 21] = True
        blanked = detect_blanked_pixels(self._frame(300.0, 15.0), config, exclude)
        self.assertTrue(blanked[:, 20].all())
        self.assertFalse(blanked[:, 21].any())
        for data in (np.zeros((8, 8), np.float32), np.full((8, 8), np.nan, np.float32)):
            self.assertFalse(detect_blanked_pixels(data, config).any())

    def test_a_blanked_block_leaves_the_sky_and_weight_beside_it_alone(self):
        rng = np.random.default_rng(5)
        data = rng.normal(340.0, 16.0, (512, 512)).astype(np.float32)
        data[440:, 150:400] = 0.0
        header = {"GAIN": 1.6, "RDNOISE": 5.0, "SATURATE": 65535.0}
        with contextlib.redirect_stdout(io.StringIO()):
            mask, ivar, weight, _confidence, sky, _info = process_image(data, header, None, default_config())
        block = np.zeros(data.shape, dtype=bool)
        block[440:, 150:400] = True
        self.assertTrue(np.all(mask[block] & int(QualityBit.NO_DATA)))
        self.assertTrue(np.all(weight[block] == 0))
        self.assertFalse(np.any(mask[~block] & int(QualityBit.INVALID_VARIANCE)))
        self.assertTrue(np.all(ivar[~block] > 0))
        self.assertLess(float(np.max(np.abs(sky[~block] - 340.0))), 4.0)

    def test_no_data_bit_forces_exact_zero_weight(self):
        ivar = np.full((8, 8), 3.0, dtype=np.float32)
        mask = np.zeros((8, 8), dtype=np.uint32)
        mask[0, :] |= int(QualityBit.NO_DATA)
        product = build_weight_product(ivar, mask)
        self.assertTrue(bool((product.weight[0] == 0.0).all()))
        self.assertTrue(bool((product.weight[1:] > 0).all()))
        self.assertIn(int(QualityBit.NO_DATA), {int(b) for b in QualityBit})


if __name__ == "__main__":
    unittest.main()
