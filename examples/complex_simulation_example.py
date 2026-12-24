"""Simulate a CCD with known defects, run weightmask on it, and compare the mask with the truth.

python examples/complex_simulation_example.py [--stars 1500]
"""

import argparse
import contextlib
import io
import os

import numpy as np
from astropy.io import fits

from weightmask import QUALITY_BITS
from weightmask.config import default_config
from weightmask.process import process_image

SIZE = 1024
SKY, GAIN, READ_NOISE, FULL_WELL = 1000.0, 1.6, 5.0, 60000.0  # ADU, electrons per ADU, electrons, ADU
SEEING = 4.0  # FWHM in pixels


def simulate(stars, seed=42):
    """A flat-fielded frame, its header, its flat, and where each defect is."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:SIZE, :SIZE]
    truth = {name: np.zeros((SIZE, SIZE), dtype=bool) for name in ("BAD", "SAT", "CR", "STREAK")}

    flat = 1.0 - 0.1 * np.hypot(yy - SIZE / 2, xx - SIZE / 2) / SIZE + rng.normal(0.0, 0.005, (SIZE, SIZE))
    truth["BAD"][200:, 700] = True  # a dead column
    truth["BAD"][rng.integers(0, SIZE, 30), rng.integers(0, SIZE, 30)] = True
    flat[truth["BAD"]] = 0.05

    light = SKY * (1.0 + 0.05 * np.sin(xx / 400.0) * np.cos(yy / 500.0))
    peaks = 30.0 * rng.pareto(1.2, stars) + 30.0
    for x, y, peak in zip(*rng.uniform(0, SIZE, (2, stars)), np.minimum(peaks, 40000.0)):
        rows, cols = slice(max(0, int(y) - 40), int(y) + 41), slice(max(0, int(x) - 40), int(x) + 41)
        r2 = (yy[rows, cols] - y) ** 2 + (xx[rows, cols] - x) ** 2
        light[rows, cols] += peak * (1.0 + r2 / (SEEING**2 / 1.3)) ** -3.0
    # A saturated star whose charge runs along its column.
    light += 400000.0 * (1.0 + ((yy - 700) ** 2 + (xx - 300) ** 2) / (SEEING**2 / 1.3)) ** -3.0
    light[620:780, 299:302] = 2.0 * FULL_WELL
    # A satellite, out of focus: 7 pixels wide and 3 times the noise of the sky.
    off_line = (yy - 150 - 0.6 * xx) / np.hypot(1.0, 0.6)
    light += 3.0 * np.sqrt(SKY / GAIN) * np.exp(-0.5 * (off_line / (7.0 / 2.355)) ** 2)
    truth["STREAK"] = np.abs(off_line) <= 3.5

    counts = rng.poisson(light * flat * GAIN) / GAIN + rng.normal(0.0, READ_NOISE / GAIN, (SIZE, SIZE))
    for y, x, length in zip(*rng.integers(20, SIZE - 20, (2, 60)), rng.integers(1, 9, 60)):
        steps = np.arange(length)
        rows, cols = y + steps // 2, x + steps
        counts[rows, cols] += rng.uniform(500.0, 5000.0)
        truth["CR"][rows, cols] = True
    truth["SAT"] = counts >= FULL_WELL
    science = np.minimum(counts, FULL_WELL) / flat
    header = {"GAIN": GAIN, "RDNOISE": READ_NOISE, "SATURATE": FULL_WELL}
    return science.astype(np.float32), header, flat.astype(np.float32), truth


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stars", type=int, default=150, help="1500 makes a crowded field")
    parser.add_argument("--outdir", default="test_outputs")
    args = parser.parse_args(argv)

    science, header, flat, truth = simulate(args.stars)
    with contextlib.redirect_stdout(io.StringIO()):  # the log of each stage
        mask, _ivar, weight, _confidence, sky, _info = process_image(science, header, flat, default_config())

    unusable = (mask & ~np.uint32(QUALITY_BITS["DETECTED"])) > 0
    recovered = {}
    print("bit      in the frame   without weight   flagged with this bit")
    for name, pixels in truth.items():
        recovered[name] = float(np.mean(unusable[pixels]))
        flagged = np.count_nonzero(mask & QUALITY_BITS[name])
        print(f"{name:8} {np.count_nonzero(pixels):9} px {recovered[name]:15.1%} {flagged:20} px")
    good = weight[~unusable]
    print(f"pixels without weight: {np.mean(unusable):.1%}; weight of the others: {good.min():.3g} to {good.max():.3g}")

    os.makedirs(args.outdir, exist_ok=True)
    for name, plane in (("science", science), ("mask", mask.astype(np.uint16)), ("weight", weight), ("sky", sky)):
        fits.writeto(os.path.join(args.outdir, f"simulated_{name}.fits"), plane, overwrite=True)
    print(f"Wrote simulated_science, _mask, _weight and _sky .fits to {args.outdir}/")
    return recovered


if __name__ == "__main__":
    main()
