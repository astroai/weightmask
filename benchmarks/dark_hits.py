"""Score the cosmic-ray search on real hits that no finder chose, laid on real galaxies and sky.

The hits are cut from dark frames of CFHT MegaCam, where every bright group of pixels is a cosmic ray. They are laid
on public r-band exposures of the same camera, at most ten galaxies at a time, because a frame holds no more by nature.
The stars that must stay unflagged come from Gaia DR3. Everything is downloaded once, without a login, into
``--data`` (about 0.4 GB).

    pixi run python benchmarks/dark_hits.py --data /path/to/data
    pixi run python benchmarks/dark_hits.py --data /path/to/data --set cosmic_ray.objlim_resolved=1

``--fixture FILE`` writes the small sample that ``tests/test_real_cosmic_rays.py`` uses.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fitsio
import numpy as np
import sep
import yaml
from astropy.wcs import WCS
from scipy.ndimage import binary_dilation, find_objects, label
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from weightmask import process  # noqa: E402
from weightmask.config import default_config  # noqa: E402

CADC = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/raven/files/cadc:CFHT/{}.fits.fz?SUB=%5B{}%5D"
GAIA = "https://gea.esac.esa.int/tap-server/tap/sync"
# (exposure, CCD): drawn at random among the exposures of 95 to 195 s far from the Milky Way.
SKY = [
    *(("2100897p", c) for c in (1, 16)),
    *(("2104539p", c) for c in (10, 25)),
    *(("2104900p", c) for c in (31, 33)),
    *(("2105599p", c) for c in (12, 15)),
    *(("2105831p", c) for c in (10, 16)),
    *(("2255188p", c) for c in (5, 32)),
    *(("2489796p", c) for c in (13, 29)),
    *(("2490621p", c) for c in (4, 22)),
    *(("2610474p", c) for c in (25, 33)),
    *(("2869297p", c) for c in (30, 34)),
    *(("2870288p", c) for c in (2, 34)),
    *(("2870637p", c) for c in (25, 32)),
]
# The sharpest of 110 more: stars of 2.1 to 2.4 pixels FWHM.
SHARP = [(e, c) for e in ("2489186p", "2489187p", "2489189p") for c in (5, 14, 31)]
DARKS = [("1778221d", 18), ("1778221d", 8), ("1778222d", 27), ("1778222d", 13)]
ROUNDS, ON_GALAXIES, ON_SKY = 3, 10, 40


def fetch(url: str, path: Path, data: bytes | None = None, begins: bytes = b"") -> Path:
    """Download once. The archives refuse a request now and then, so try four times."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        for wait in (5, 15, 30, 0):
            with contextlib.suppress(urllib.error.URLError, TimeoutError, ConnectionError):
                content = urllib.request.urlopen(url, data, timeout=120).read()
                if content.startswith(begins):
                    path.write_bytes(content)
                    break
            time.sleep(wait)
        else:
            raise RuntimeError(f"cannot download {url}")
    return path


def read_ccd(data: Path, exposure: str, ccd: int):
    path = fetch(CADC.format(exposure, ccd), data / f"{exposure}_{ccd:02d}.fits.fz", begins=b"SIMPLE")
    image, header = fitsio.read(path, ext=1, header=True)
    return image.astype(np.float32), {key: header[key] for key in header.keys() if key}


def hits_of_dark(data: Path, exposure: str, ccd: int) -> list[np.ndarray]:
    """The electrons of every hit: the groups above 2.5 times the noise that reach 6 times."""
    image, header = read_ccd(data, exposure, ccd)
    hits = []
    for start, gain in ((32, header.get("GAINA", 1.6)), (1056, header.get("GAINB", 1.6))):
        half = image[:4612, start : start + 1024]
        half = half - np.median(half, axis=0)
        half = (half - np.median(half, axis=1, keepdims=True)) * float(gain)
        noise = 1.4826 * np.median(np.abs(half))
        core = half > 6 * noise
        hot_columns = binary_dilation(core.sum(axis=0) > 12)
        groups, _ = label(half > 2.5 * noise, np.ones((3, 3)))
        boxes = find_objects(groups)
        for number in np.unique(groups[core]):
            rows, cols = boxes[number - 1]
            shape = (rows.stop - rows.start + 4, cols.stop - cols.start + 4)
            if max(shape) > 16 or hot_columns[cols].any() or rows.start < 2 or cols.start < 2:
                continue
            box = np.s_[rows.start - 2 : rows.stop + 2, cols.start - 2 : cols.stop + 2]
            if half[box].shape != shape:
                continue
            hit = np.where(binary_dilation(groups[box] == number, np.ones((3, 3))), half[box], 0)
            if hit.max() > 400:
                hits.append(np.maximum(hit, 0).astype(np.float32))
    return hits


def gaia_stars(data: Path, name: str, header: dict, shape) -> tuple[np.ndarray, np.ndarray]:
    """Pixels and G magnitudes of the Gaia sources that Gaia itself calls stars."""
    keys = [f"{a}{b}" for a in ("CTYPE", "CRVAL", "CRPIX") for b in (1, 2)] + ["CD1_1", "CD1_2", "CD2_1", "CD2_2"]
    wcs = WCS({key: header[key] for key in keys})
    ra, dec = wcs.all_pix2world([[shape[1] / 2, shape[0] / 2]], 0)[0]
    query = (
        "SELECT ra, dec, phot_g_mean_mag FROM gaiadr3.gaia_source WHERE classprob_dsc_combmod_star > 0.9 AND "
        f"1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {ra:.5f}, {dec:.5f}, 0.14))"
    )
    form = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}).encode()
    rows = list(csv.DictReader(fetch(GAIA, data / f"gaia_{name}.csv", form, b"ra").open()))
    table = np.array([[float(row[key] or "nan") for key in ("ra", "dec", "phot_g_mean_mag")] for row in rows])
    return wcs.all_world2pix(table[:, :2], 0), table[:, 2]


def search_inputs(image, header, config):
    """What the pipeline hands to the cosmic-ray search."""

    class Stop(Exception):
        pass

    seen = {}

    def grab(*args, **kwargs):
        seen.update(args=args, kwargs=kwargs)
        raise Stop

    original, process.detect_cosmic_rays = process.detect_cosmic_rays, grab
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.suppress(Stop):
            process.process_image(image, header, None, config)
    finally:
        process.detect_cosmic_rays = original
    return seen["args"], seen["kwargs"]


def search(image, args, kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return process.detect_cosmic_rays(image, *args[1:], **kwargs)


def catalogue(data: Path, name: str, header: dict, image, masked, sky, rms):
    """Rows and columns of the Gaia stars (G 17 to 21), and of the galaxies: 1.25 to 3.5 times as wide as those."""
    light = np.ascontiguousarray(image - sky)
    noise = float(np.median(rms[~masked]))
    found = sep.extract(light, 5 * noise, mask=masked, minarea=9)
    places = np.c_[found["x"], found["y"]]
    width = sep.flux_radius(light, *places.T, np.full(len(found), 15.0), 0.5, normflux=found["flux"], subpix=5)[0]
    stars, magnitude = gaia_stars(data, name, header, image.shape)
    tree = cKDTree(places)
    distance, nearest = tree.query(stars[(magnitude > 17) & (magnitude < 20)], distance_upper_bound=15)
    near = np.isfinite(distance)
    shift = np.median(places[nearest[near]] - stars[(magnitude > 17) & (magnitude < 20)][near], axis=0)
    distance, nearest = tree.query(stars + shift, distance_upper_bound=3)
    is_star = np.zeros(len(found), dtype=bool)
    is_star[nearest[np.isfinite(distance)]] = True
    chosen = nearest[np.isfinite(distance) & (magnitude > 17) & (magnitude < 21)]
    star_width = np.median(width[chosen])
    peak = light[found["ypeak"], found["xpeak"]] / noise
    clear = (places > 40).all(axis=1) & (places[:, 0] < image.shape[1] - 40) & (places[:, 1] < image.shape[0] - 40)
    galaxies = clear & ~is_star & (width > 1.25 * star_width) & (width < 3.5 * star_width)
    galaxies &= (peak > 8) & (peak < 400) & (found["flag"] == 0) & (found["npix"] > 25)
    return places[np.unique(chosen)][:, ::-1], places[galaxies][:, ::-1], width[galaxies], light, noise


def score_ccd(job):
    data, exposure, ccd, config, hits = job
    name = f"{exposure}_{ccd:02d}"
    rng = np.random.default_rng(int(exposure[:-1]) * 100 + ccd)
    raw, header = read_ccd(data, exposure, ccd)
    args, kwargs = search_inputs(raw, header, config)
    image, masked, gain = args[0], args[1], args[3]
    stars, galaxies, width, light, noise = catalogue(
        data, name, header, image, masked, kwargs["sky_map"], kwargs["bkg_rms_map"]
    )
    natural = search(image, args, kwargs)
    order = rng.permutation(len(galaxies))[: ROUNDS * ON_GALAXIES]
    laid = []
    for turn in range(ROUNDS):
        frame, taken, places = image.copy(), masked | natural, []

        def lay(row, col, kind):
            hit = hits[rng.integers(len(hits))]
            top, left = np.array([row, col]) - np.unravel_index(np.argmax(hit), hit.shape)
            box = np.s_[top : top + hit.shape[0], left : left + hit.shape[1]]
            if not taken[box].any():
                contrast = hit.max() / gain / max(light[row, col], noise)
                sigma = hit.max() / gain / np.hypot(noise, np.sqrt(max(light[row, col], 0) / gain))
                frame[box] += hit / gain
                taken[box] = True
                places.append((kind, row, col, contrast, sigma))

        for index in order[turn::ROUNDS]:
            radius, angle = width[index] * np.sqrt(rng.random()), rng.uniform(0, 2 * np.pi)
            row, col = np.rint(galaxies[index] + radius * np.array([np.sin(angle), np.cos(angle)])).astype(int)
            lay(row, col, "galaxy")
        for row, col in rng.integers(50, np.array(image.shape) - 50, (ON_SKY, 2)):
            if light[row - 3 : row + 4, col - 3 : col + 4].max() < 5 * noise:
                lay(row, col, "sky")
        found = search(frame, args, kwargs)
        laid += [(kind, contrast, sigma, bool(found[row, col])) for kind, row, col, contrast, sigma in places]
    cores = np.rint(stars).astype(int)
    lost = sum(natural[row - 1 : row + 2, col - 1 : col + 2].any() for row, col in cores)
    return name, laid, len(cores), int(lost), int(natural.sum())


def write_fixture(path: Path, data: Path, hits, config):
    """Stamps of real stars and galaxies side by side, small enough for the repository, and some hits."""
    exposure, ccd, side = "2105599p", 12, 48
    raw, header = read_ccd(data, exposure, ccd)
    args, kwargs = search_inputs(raw, header, config)
    image, masked = args[0], args[1]
    natural = search(image, args, kwargs)
    stars, galaxies, _, light, noise = catalogue(
        data, f"{exposure}_{ccd:02d}", header, image, masked, kwargs["sky_map"], kwargs["bkg_rms_map"]
    )

    def stamps(places, least):
        for row, col in np.rint(places).astype(int):
            box = np.s_[row - side // 2 : row + side // 2, col - side // 2 : col + side // 2]
            clean = light[box].shape == (side, side) and not (masked | natural)[box].any()
            if clean and light[row, col] > least * noise and light[box].max() < 30000:
                yield light[box]

    stars, galaxies = list(stamps(stars, 60))[:36], list(stamps(galaxies, 12))[:28]
    tiles = stars + galaxies
    rows = [np.hstack(tiles[start : start + 8]) for start in range(0, 64, 8)]
    middles = np.array([(side * (k // 8) + side // 2, side * (k % 8) + side // 2) for k in range(64)])
    sample = [hits[k] for k in np.random.default_rng(1).permutation(len(hits))[:300]]
    np.savez_compressed(
        path,
        light=np.rint(np.vstack(rows)).astype(np.int16),
        noise=noise,
        gain=args[3],
        sky=float(np.median(kwargs["sky_map"])),
        stars=middles[: len(stars)],
        galaxies=middles[len(stars) : 64],
        shapes=np.array([hit.shape for hit in sample]),
        electrons=np.concatenate([np.rint(hit).astype(np.int32).ravel() for hit in sample]),
        source=f"CFHT MegaCam, public: {exposure} CCD {ccd}, hits of {', '.join(sorted({d for d, _ in DARKS}))}",
    )
    print(f"{path}: {len(stars)} stars, {len(galaxies)} galaxies, {len(sample)} hits, {path.stat().st_size} bytes")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="folder for the downloads")
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value", help="change the config")
    parser.add_argument("--nproc", type=int, default=2)
    parser.add_argument("--fixture", type=Path, help="write the sample for the tests and stop")
    options = parser.parse_args(argv)
    config = default_config()
    for change in options.set:
        name, value = change.split("=", 1)
        section, key = name.split(".")
        config[section][key] = yaml.safe_load(value)
    hits = [hit for dark in DARKS for hit in hits_of_dark(options.data, *dark)]
    if options.fixture:
        write_fixture(options.fixture, options.data, hits, config)
        return
    print(f"{len(hits)} hits of {len(DARKS)} dark CCDs")
    for title, ccds in (("Random exposures", SKY), ("The sharpest exposures", SHARP)):
        with ProcessPoolExecutor(options.nproc) as pool:
            results = list(pool.map(score_ccd, [(options.data, *ccd, config, hits) for ccd in ccds]))
        laid = [hit for result in results for hit in result[1]]
        print(f"\n{title}: {len(ccds)} CCDs\n{'':44}hits  flagged at their peak")

        def line(text, chosen):
            if chosen:
                print(f"{text:42}{len(chosen):6}  {np.mean([hit[3] for hit in chosen]):7.1%}")

        galaxy = [hit for hit in laid if hit[0] == "galaxy"]
        line("on the sky", [hit for hit in laid if hit[0] == "sky"])
        line("on galaxies", galaxy)
        for low, high in ((0, 1), (1, 3), (3, 10), (10, np.inf)):
            line(f"  {low} to {high} times the galaxy's light", [hit for hit in galaxy if low <= hit[1] < high])
        line("  above 30 sigma", [hit for hit in galaxy if hit[2] > 30])
        print(f"Gaia stars with a flagged core: {sum(r[3] for r in results)} of {sum(r[2] for r in results)}")
        print(f"Pixels flagged as cosmic rays without these hits: {sum(r[4] for r in results)}")


if __name__ == "__main__":
    main()
