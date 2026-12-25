"""Arrays and pixel scales that are unusual but legal as input of ``process_image``."""

import contextlib
import io
import unittest

import numpy as np

from weightmask.background import estimate_background
from weightmask.contract import QUALITY_BITS
from weightmask.objects import detect_objects
from weightmask.process import process_image
from weightmask.satur import detect_saturated_pixels

HEADER = {"GAIN": 1.6, "RDNOISE": 5.0}


def _image(shape=(200, 220), level=1500.0):
    """A sloping sky with a few stars."""
    rng = np.random.default_rng(5)
    y, x = np.mgrid[: shape[0], : shape[1]]
    image = rng.normal(level, 30.0, shape) + 0.5 * x
    for _ in range(12):
        star = np.exp(-((y - rng.uniform(0, shape[0])) ** 2 + (x - rng.uniform(0, shape[1])) ** 2) / 6)
        image += 10 ** rng.uniform(2.5, 4.3) * star
    return image.astype(np.float32)


def _process(image, flat=None, **masks):
    with contextlib.redirect_stdout(io.StringIO()):
        return process_image(image, HEADER, flat, {}, **masks)


class TestReadOnlyArrays(unittest.TestCase):
    """Memory maps and the arrays of other libraries are often read-only, which SEP refuses."""

    def test_the_result_is_that_of_a_writable_array(self):
        image, flat = _image(), np.random.default_rng(1).normal(1.0, 0.01, (200, 220)).astype(np.float32)
        expected = _process(image, flat)
        for array in (image, flat):
            array.flags.writeable = False
        for got, want in zip(_process(image, flat)[:5], expected[:5]):
            np.testing.assert_array_equal(got, want)

    def test_the_stages_take_them_too(self):
        image, mask = _image(), np.zeros((200, 220), bool)
        with contextlib.redirect_stdout(io.StringIO()):
            sky, rms = estimate_background(image, mask, {})
            objects = detect_objects(image - sky, rms, mask, {})
            residual = image - sky
            for array in (image, mask, residual, rms):
                array.flags.writeable = False
            diagnostics = {}
            np.testing.assert_array_equal(estimate_background(image, mask, {}, diagnostics)[0], sky)
            self.assertEqual(diagnostics["effective_method"], "sep")
            for got, want in zip(detect_objects(residual, rms, mask, {}), objects):
                np.testing.assert_array_equal(got, want)


class TestMaskedArrays(unittest.TestCase):
    def test_the_masked_pixels_of_the_image_and_the_flat_become_bad(self):
        image, flat = _image(), np.ones((200, 220), np.float32)
        in_image, in_flat, keep_map = (np.zeros(image.shape, bool) for _ in range(3))
        in_image[40:50, 60:70] = True
        in_flat[100:104, 10:30] = True
        keep_map[150, 150] = True
        everything = in_image | in_flat | keep_map
        expected = _process(image, flat, badpix_mask=everything)
        got = _process(np.ma.array(image, mask=in_image), np.ma.array(flat, mask=in_flat), badpix_mask=keep_map)
        self.assertTrue(np.all(got[0][everything] & QUALITY_BITS["BAD"]))
        for plane, want in zip(got[:5], expected[:5]):
            self.assertNotIsInstance(plane, np.ma.MaskedArray)
            np.testing.assert_array_equal(plane, want)

    def test_a_masked_array_without_masked_pixels_is_an_ordinary_one(self):
        image = _image()
        np.testing.assert_array_equal(_process(np.ma.array(image))[0], _process(image)[0])


class TestSkyAboveFullScale(unittest.TestCase):
    """The sum of many exposures, or an image in other units, is not a saturated one."""

    def test_nothing_is_saturated_without_a_level_in_the_header(self):
        image = _image(level=1.5e6)
        with contextlib.redirect_stdout(io.StringIO()):
            level, method, mask = detect_saturated_pixels(image, HEADER, {})
        self.assertEqual((level, method), (np.inf, "none (sky above full scale)"))
        self.assertFalse(np.any(mask))
        mask, _ivar, weight, *_rest = _process(image)
        self.assertFalse(np.any(mask & QUALITY_BITS["SAT"]))
        self.assertGreater(np.mean(weight > 0), 0.95)

    def test_a_level_in_the_header_and_a_saturated_frame_still_count(self):
        for image, header in (
            (_image(level=1.5e6), {**HEADER, "SATURATE": 1.0e6}),
            (np.full((200, 220), 65535, np.uint16), HEADER),
            (np.full((200, 220), 65535.0, np.float32), HEADER),
        ):
            with self.subTest(header=header, dtype=image.dtype), contextlib.redirect_stdout(io.StringIO()):
                self.assertTrue(np.all(detect_saturated_pixels(image, header, {})[2]))


if __name__ == "__main__":
    unittest.main()
