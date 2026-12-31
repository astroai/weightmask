import contextlib
import ctypes
import sys
from functools import cache

import numpy as np
from astroscrappy import detect_cosmics
from astroscrappy.astroscrappy import (
    dilate3,
    dilate5,
    laplaceconvolve,
    rebin,
    sepmedfilt5,
    sepmedfilt7,
    sepmedfilt9,
    subsample,
)
from astroscrappy.astroscrappy import (
    median as _as_median,
)
from scipy.ndimage import binary_dilation, binary_erosion, find_objects, maximum_filter
from scipy.ndimage import label as ndi_label
from skimage.measure import label, regionprops
from skimage.morphology import dilation, disk

from .config import section_config
from .errors import StageFailure
from .utils import rms_or_robust, rms_valid_mask

_ORIG_DETECT_COSMICS = detect_cosmics
_TOUCHING = np.ones((3, 3), dtype=bool)
_CLEAN_DY, _CLEAN_DX = np.mgrid[-2:3, -2:3]
_CLEAN_DY = _CLEAN_DY.ravel()
_CLEAN_DX = _CLEAN_DX.ravel()


@cache
def _openmp_of_astroscrappy():
    """``omp_get_max_threads`` and ``omp_set_num_threads`` of the OpenMP library astroscrappy uses, or None."""
    try:
        library = ctypes.CDLL(sys.modules[sepmedfilt7.__module__].__file__)
        return library.omp_get_max_threads, library.omp_set_num_threads
    except (OSError, AttributeError):  # built without OpenMP, as on macOS
        return None


@contextlib.contextmanager
def _one_openmp_thread():
    """Keep astroscrappy to the calling thread, and give it its threads back afterwards.

    The search below calls it thousands of times on small boxes. More threads gain nothing there, and each
    call waits for all of them: with four processes on four cores a CCD took 190 s instead of 2 s.
    The number belongs to the calling thread, so that HDUs in other threads do not see the change.
    """
    openmp = _openmp_of_astroscrappy()
    if openmp is None:
        yield
        return
    get_threads, set_threads = openmp
    before = get_threads()
    set_threads(1)
    try:
        yield
    finally:
        set_threads(before)


def _get_psf_peakiness(fwhm):
    """Central-pixel fraction of the 3x3 flux of a 2D Gaussian PSF."""
    sigma = max(float(fwhm), 0.1) / 2.355
    x, y = np.mgrid[-1:2, -1:2]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return (kernel / kernel.sum())[1, 1]


# The bright peaks that show how sharp the stars are: their least SNR, how many of them must have light on all four
# sides, and, where stars are undersampled, the least share of them that must. Cosmic rays rarely have that light.
# Fainter peaks are used only where the brighter ones are too few.
_BRIGHT_PEAK_SIGMA, _MIN_STARS, _MIN_STAR_SHARE = (100.0, 50.0), 20, 0.5
# Below this FWHM in pixels (sigma 1) a star can be as sharp as a cosmic ray, and noise tips the balance. Where the
# sharpest tenth and the sharpest quarter of the peaks give the same FWHM within this share, they are all stars, and
# stars are safe down to the smaller limit.
_UNDERSAMPLED_FWHM, _UNDERSAMPLED_FWHM_OF_STARS_ALONE, _SAME_WIDTH = 2.355, 2.0, 0.93
# A peak above this SNR is a star when all of its 3x3 pixels have this share of its light or more.
_STAR_CORE_SIGMA, _STAR_CORE_SHARE = 30.0, 0.05


def _bright_peaks(sci_data, sky_map, bkg_rms_map, existing_mask):
    """The peaks above ``_STAR_CORE_SIGMA``: their rows and columns, their SNR, their 5x5 pixels, and which may be stars.

    A star has light on all four sides of its 5x5 pixels. Few cosmic rays do.
    """
    sci_sub = sci_data - sky_map
    inner_sub = sci_sub[2:-2, 2:-2]
    inner_rms = bkg_rms_map[2:-2, 2:-2]
    cand = rms_valid_mask(inner_rms) & (inner_sub > _STAR_CORE_SIGMA * inner_rms)
    rows, cols = (index + 2 for index in np.nonzero(cand))
    step = np.arange(-2, 3)
    if rows.size < 0.05 * sci_sub.size:
        rr = rows[:, None, None] + step[:, None]
        cc = cols[:, None, None] + step
        stamps = sci_sub[rr, cc]
        mask_stamps = existing_mask[rr, cc]
        # Two 8-connected dilations exclude any pixel with a masked neighbor inside its 5x5 stamp.
        keep = (stamps[:, 2, 2] == np.nanmax(stamps, axis=(1, 2))) & ~np.any(mask_stamps, axis=(1, 2))
        rows, cols, stamps = rows[keep], cols[keep], stamps[keep]
    else:
        bright = np.zeros(sci_sub.shape, dtype=bool)
        bright[2:-2, 2:-2] = cand
        bright &= (sci_sub == maximum_filter(sci_sub, 5)) & ~binary_dilation(existing_mask, _TOUCHING, iterations=2)
        rows, cols = (index + 2 for index in np.nonzero(bright[2:-2, 2:-2]))
        stamps = sci_sub[rows[:, None, None] + step[:, None], cols[:, None, None] + step]
    rms = bkg_rms_map[rows, cols]
    sides = (stamps[:, 0], stamps[:, 4], stamps[:, :, 0], stamps[:, :, 4])
    lit = np.all([side.sum(axis=1) > 3.0 * np.sqrt(5) * rms for side in sides], axis=0)
    return (rows, cols), stamps[:, 2, 2] / rms, stamps, lit


def _fwhm_from_stars(_where, snr, stamps, lit):
    """FWHM in pixels of a Gaussian as sharp as the image's bright stars and whether they are resolved, or None.

    The bright peaks with light on all four sides are stars, galaxies, and cosmic rays on galaxies, which are sharper
    than any star. Where the sharpest are all alike they are stars, and the 75th percentile of the sharpness counts.
    Otherwise the sharpest are stars among wider galaxies where such peaks outnumber cosmic rays, and the 90th
    percentile counts, or they are cosmic rays, and the 75th leaves those out. An undersampled star is as sharp as a
    cosmic ray, so nothing can be said then.
    """
    for least_snr in _BRIGHT_PEAK_SIGMA:
        bright = snr > least_snr
        stars = stamps[bright & lit]
        if len(stars) >= _MIN_STARS:
            break
    else:
        return None
    peakiness = np.percentile(stars[:, 2, 2] / stars[:, 1:4, 1:4].sum(axis=(1, 2)), (75, 90))
    # The inverse of _get_psf_peakiness.
    neighbour = np.clip((peakiness**-0.5 - 1) / 2, 1e-9, 0.999)
    quarter, tenth = (float(width) for width in 2.355 * np.sqrt(-0.5 / np.log(neighbour)))
    if tenth > _SAME_WIDTH * quarter and quarter >= _UNDERSAMPLED_FWHM_OF_STARS_ALONE:
        return quarter, True
    if len(stars) >= _MIN_STAR_SHARE * np.count_nonzero(bright):
        return tenth, tenth >= _UNDERSAMPLED_FWHM
    return (quarter, True) if quarter >= _UNDERSAMPLED_FWHM else None


def _star_like(where, _snr, stamps, lit):
    """Rows and columns of the peaks whose light falls on all of their 3x3 pixels, above what lies around them."""
    around = stamps.min(axis=(1, 2))
    spread = stamps[:, 1:4, 1:4].min(axis=(1, 2)) - around > _STAR_CORE_SHARE * (stamps[:, 2, 2] - around)
    return tuple(index[lit & spread] for index in where)


# How far below the sky, in units of its RMS, a pixel is dead rather than noisy.
_HOLE_SIGMA = 5.0


def _coarse_boxes(mask, bin_size=16):
    """Return tight ``(y0, y1, x0, x1)`` boxes covering every ``True`` pixel in ``mask``.

    Connected components on a ``bin_size``-binned grid (8-connected) guarantee that no
    8-connected component of ``mask`` is split across boxes.
    """
    ny, nx = mask.shape
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return []
    gy = (ny + bin_size - 1) // bin_size
    gx = (nx + bin_size - 1) // bin_size
    coarse = np.zeros((gy, gx), dtype=np.bool_)
    coarse[ys // bin_size, xs // bin_size] = True
    lab, _ = ndi_label(coarse, structure=_TOUCHING)
    boxes = []
    for sl_y, sl_x in find_objects(lab):
        by0 = sl_y.start * bin_size
        by1 = min(sl_y.stop * bin_size, ny)
        bx0 = sl_x.start * bin_size
        bx1 = min(sl_x.stop * bin_size, nx)
        ry, rx = np.nonzero(mask[by0:by1, bx0:bx1])
        if ry.size == 0:
            continue
        boxes.append((by0 + int(ry.min()), by0 + int(ry.max()) + 1, bx0 + int(rx.min()), bx0 + int(rx.max()) + 1))
    return boxes


def _box_sums(image, size):
    """Sums of ``image`` over the ``size`` by ``size`` pixels around each pixel, mirrored at the borders."""
    padded = np.pad(image, size // 2, mode="symmetric")
    height, width = image.shape
    rows = padded[:height].copy()
    for k in range(1, size):
        rows += padded[k : k + height]
    sums = rows[:, :width].copy()
    for k in range(1, size):
        sums += rows[:, k : k + width]
    return sums


def _fill_holes(sci_data, sky_map, bkg_rms_map):
    """``sci_data`` with the mean of the nearest good pixels where it is not finite or far below the sky.

    L.A.Cosmic does not leave masked pixels out of its Laplacian. A dead column is
    an edge to it, and the good pixels on both sides pass for one long cosmic ray.
    """
    if sky_map is None or bkg_rms_map is None:
        return sci_data
    rms = np.where(rms_valid_mask(bkg_rms_map), bkg_rms_map, np.inf)
    good = np.isfinite(sci_data) & (sci_data >= sky_map - _HOLE_SIGMA * rms)
    if np.all(good):
        return sci_data

    left = ~good
    ny, nx = sci_data.shape
    filled = np.where(good, sci_data, sky_map).astype(np.float32)

    # Take the means only in padded boxes around the holes
    # (clamped to the image, whose borders are mirrored).
    pad = 2
    for by0, by1, bx0, bx1 in _coarse_boxes(left, bin_size=32):
        y0, y1 = max(0, by0 - pad), min(ny, by1 + pad)
        x0, x1 = max(0, bx0 - pad), min(nx, bx1 + pad)
        sub_good = good[y0:y1, x0:x1]
        sub_left = np.zeros((y1 - y0, x1 - x0), dtype=np.bool_)
        sub_left[by0 - y0 : by1 - y0, bx0 - x0 : bx1 - x0] = left[by0:by1, bx0:bx1]
        sub_vals = np.where(sub_good, sci_data[y0:y1, x0:x1], 0.0).astype(np.float32)
        sub_fill = filled[y0:y1, x0:x1]
        for size in (3, 5):
            if not np.any(sub_left):
                break
            count = _box_sums(sub_good.astype(np.float32), size)
            near = sub_left & (count > 0.5)
            if np.any(near):
                sub_fill[near] = _box_sums(sub_vals, size)[near] / count[near]
                sub_left &= ~near
    return filled


def _adjust_dynamic_objlim(enabled, existing_mask, objlim):
    """Increase object protection in crowded scenes with many masked pixels."""
    objlim = float(objlim)
    if not enabled or existing_mask is None:
        return objlim
    coverage = float(np.mean(existing_mask))
    if coverage <= 0:
        return objlim
    objlim *= 1.0 + min(coverage * 4.0, 1.5)
    print(f"    Dynamically adjusted objlim to {objlim:.2f} based on pre-mask coverage {coverage:.2%}")
    return objlim


def _fwhm_from_header(header, default):
    """Pixels from SEEING (arcsec) and a pixel scale, else ``default``."""
    if header is None:
        return default
    seeing = header.get("SEEING")
    pix = next((header.get(k) for k in ("PIXSCAL1", "PIXSCALE", "PIXSIZE") if header.get(k) is not None), None)
    try:
        seeing_f, pix_f = float(seeing), float(pix)
    except (TypeError, ValueError):
        return default
    if not np.isfinite(seeing_f) or not np.isfinite(pix_f) or pix_f <= 0 or seeing_f <= 0:
        return default
    return seeing_f / pix_f


def _apply_psf_protection(
    crmask, sci_data, fwhm_guess, gain, read_noise, bkg_rms_map, sky_map=None, header=None, undersampled=None
):
    """Unflag pixels whose 3x3 peakiness looks like a star core rather than a CR."""
    psf_fwhm = _fwhm_from_header(header, fwhm_guess)
    print(f"    Applying PSF-aware protection (FWHM: {psf_fwhm:.1f} pix)")

    crmask = crmask.astype(bool, copy=True)
    ys, xs = np.nonzero(crmask)
    if ys.size == 0:
        return crmask

    cr_thresh = _get_psf_peakiness(psf_fwhm) * 1.1
    ny, nx = sci_data.shape
    has_sky = sky_map is not None and np.shape(sky_map) == np.shape(sci_data)
    if not has_sky:
        sampled = sci_data[::10, ::10]
        finite_sampled = sampled[np.isfinite(sampled)]
        sky_est = np.median(finite_sampled) if finite_sampled.size > 0 else 0.0

    # Evaluate the 3x3 flux sum only at candidate CR pixels, accumulating in float64
    # to match scipy.ndimage.convolve's single rounding to the output dtype.
    dt = np.float32 if has_sky else np.maximum(sci_data[:1, :1] - sky_est, 0.0).dtype
    local_flux_sum = np.zeros(ys.size, dtype=np.float64)
    center_val = np.zeros(ys.size, dtype=dt)
    for dy in (-1, 0, 1):
        yy = ys + dy
        vy = (yy >= 0) & (yy < ny)
        for dx in (-1, 0, 1):
            xx = xs + dx
            v = vy & (xx >= 0) & (xx < nx)
            if not np.any(v):
                continue
            iy, ix = yy[v], xx[v]
            if has_sky:
                sval = np.maximum(
                    np.asarray(sci_data[iy, ix], dtype=np.float32) - np.asarray(sky_map[iy, ix], dtype=np.float32),
                    np.float32(0.0),
                )
            else:
                sval = np.maximum(sci_data[iy, ix] - sky_est, 0.0)
            local_flux_sum[v] += sval
            if dy == 0 and dx == 0:
                center_val[v] = sval

    with np.errstate(divide="ignore", invalid="ignore"):
        peakiness = center_val / local_flux_sum.astype(dt)

    if bkg_rms_map is not None:
        rms_at = bkg_rms_map[ys, xs]
        valid_rms = rms_valid_mask(rms_at)
        usable_rms = np.maximum(np.where(valid_rms, rms_at, 1.0), 1e-6)
        snr = np.where(valid_rms, center_val / usable_rms, 0.0)
        if psf_fwhm < _UNDERSAMPLED_FWHM if undersampled is None else undersampled:
            # Two standard deviations of the peakiness of a star at the limit.
            noise = 2.0 * np.sqrt((1 - cr_thresh) ** 2 + 8 * cr_thresh**2)
            cr_thresh = cr_thresh * (1.0 + noise / np.maximum(snr, 5.0))
        protected = (peakiness < cr_thresh) & (snr > 5.0)
    else:
        protected = (peakiness < cr_thresh) & (center_val > 5.0 * read_noise / max(float(gain), 1e-6))

    protected_count = int(np.count_nonzero(protected))
    if protected_count > 0:
        print(f"    PSF protection: Saved {protected_count} pixels (likely star cores) from CR flagging.")
        crmask[ys[protected], xs[protected]] = False
    return crmask


def _axis_lengths(region):
    """Major/minor axis lengths of a region (skimage >= 0.26 spelling)."""
    return float(region.axis_major_length), float(region.axis_minor_length)


def _filter_components(
    crmask, sci_data, bkg_rms_map, sky_map, *, max_area, min_contrast, min_area=1, min_elongation=0.0, tracks_off=None
):
    """Keep connected components within the area range, elongation and peak-SNR gates.

    ``max_area`` is there for star cores and bleed edges. A grazing particle
    leaves a track of any length, so with ``tracks_off`` (the upstream mask) a
    larger component is kept when it is a thin line, with no solid 3x3 block, that
    comes no closer than 3 pixels to that mask, and its median pixel, not only its
    peak, passes the gate.
    """
    filtered = np.zeros(crmask.shape, dtype=bool)
    ys_all, xs_all = np.nonzero(crmask)
    if ys_all.size == 0:
        return filtered

    sky_scalar = None
    if sky_map is None:
        finite = sci_data[np.isfinite(sci_data)]
        sky_scalar = float(np.median(finite)) if finite.size else 0.0

    # Resolve RMS fallback lazily so normal frames with finite RMS on all CR pixels
    # avoid scanning the whole frame.
    if bkg_rms_map is not None:
        rms_at = bkg_rms_map[ys_all, xs_all]
        if not np.all(rms_valid_mask(rms_at)):
            safe_rms_full = rms_or_robust(bkg_rms_map)
        else:
            safe_rms_full = bkg_rms_map
    else:
        safe_rms_full = None

    ny, nx = crmask.shape

    def _eval_snr(rows, cols):
        c = sci_data[rows, cols] - (sky_scalar if sky_map is None else sky_map[rows, cols])
        if safe_rms_full is None:
            return c
        return c / np.maximum(safe_rms_full[rows, cols], 1e-6)

    def _touches_upstream(rows, cols):
        # 2 iterations of 8-connected dilation on tracks_off corresponds to any True
        # pixel in tracks_off within Chebyshev distance <= 2 of (rows, cols).
        y0 = max(0, int(rows.min()) - 2)
        y1 = min(ny, int(rows.max()) + 3)
        x0 = max(0, int(cols.min()) - 2)
        x1 = min(nx, int(cols.max()) + 3)
        sub_up = binary_dilation(tracks_off[y0:y1, x0:x1], _TOUCHING, iterations=2)
        return bool(np.any(sub_up[rows - y0, cols - x0]))

    labeled = label(np.ascontiguousarray(crmask, dtype=np.uint8), connectivity=2)
    lids = labeled[ys_all, xs_all]
    areas = np.bincount(lids)
    snrs = _eval_snr(ys_all, xs_all)
    peak = np.full(areas.size, -np.inf, dtype=snrs.dtype)
    np.fmax.at(peak, lids, snrs)
    keep = (areas >= min_area) & (areas <= max_area) & np.isfinite(peak) & (peak >= min_contrast)
    large = (areas >= min_area) & (areas > max_area) & (tracks_off is not None)
    if min_elongation > 0 or np.any(large):
        look = large | (keep & (min_elongation > 0))
        if np.any(look):
            for region in regionprops(np.where(look[labeled], labeled, 0)):
                rows, cols = region.coords.T
                ok = True
                if large[region.label]:
                    ok = not (np.any(binary_erosion(region.image, _TOUCHING)) or _touches_upstream(rows, cols))
                    if ok:
                        snr = np.nanmedian(_eval_snr(rows, cols))
                        ok = np.isfinite(snr) and snr >= min_contrast
                if ok and min_elongation > 0:
                    major, minor = _axis_lengths(region)
                    ok = major / max(minor, 1e-9) >= min_elongation
                keep[region.label] = ok
    filtered[ys_all, xs_all] = keep[lids]
    return filtered


def _grow_into_wings(crmask, sci_data, sky_map, bkg_rms_map, wing_sigma):
    """Add the pixels touching a cosmic ray that stand ``wing_sigma`` above the sky.

    The charge that diffuses out of a hit has no sharp edge, so neither the
    Laplacian nor the PSF gate calls it a cosmic ray, and it can carry a fifth
    of the hit. Pixels without a measured RMS are left alone.
    """
    if not wing_sigma or sky_map is None or bkg_rms_map is None or not np.any(crmask):
        return crmask
    ys, xs = np.nonzero(crmask)
    ny, nx = crmask.shape
    cand_y = []
    cand_x = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy = ys + dy
            xx = xs + dx
            ok = (yy >= 0) & (yy < ny) & (xx >= 0) & (xx < nx)
            yy, xx = yy[ok], xx[ok]
            not_cr = ~crmask[yy, xx]
            if np.any(not_cr):
                cand_y.append(yy[not_cr])
                cand_x.append(xx[not_cr])
    if not cand_y:
        return crmask
    ry = np.concatenate(cand_y)
    rx = np.concatenate(cand_x)
    rms_v = np.asarray(bkg_rms_map)[ry, rx]
    valid = rms_valid_mask(rms_v)
    ry, rx, rms_v = ry[valid], rx[valid], rms_v[valid]
    if ry.size == 0:
        return crmask
    excess = np.asarray(sci_data)[ry, rx] - np.asarray(sky_map)[ry, rx]
    keep = excess >= wing_sigma * rms_v
    out = crmask.copy()
    if np.any(keep):
        out[ry[keep], rx[keep]] = True
    added = int(np.count_nonzero(out) - ys.size)
    print(f"    Added {added} cosmic-ray wing pixels above {wing_sigma:.1f} sigma.")
    return out


def _optmed7_vec(p0, p1, p2, p3, p4, p5, p6, tmp):
    """Exact 13-comparator median-of-7 network on 2D float32 arrays (matching astroscrappy PyOptMed7)."""
    for a, b in (
        (p0, p5),
        (p0, p3),
        (p1, p6),
        (p2, p4),
        (p0, p1),
        (p3, p5),
        (p2, p6),
        (p2, p3),
        (p3, p6),
        (p4, p5),
        (p1, p4),
        (p1, p3),
    ):
        np.minimum(a, b, out=tmp)
        np.maximum(a, b, out=b)
        a[...] = tmp
    np.minimum(p3, p4, out=p3)
    return p3


def _fast_sepmedfilt7(data, strip=64):
    """Cache-tiled SIMD replica of ``astroscrappy.sepmedfilt7`` with identical borders and output."""
    ny, nx = data.shape
    out = data.copy()
    if ny <= 6 or nx <= 6:
        return out
    rowmed = np.empty((ny, nx - 6), dtype=np.float32)
    bufs = [np.empty((strip, nx - 6), dtype=np.float32) for _ in range(8)]

    for y0 in range(0, ny, strip):
        y1 = min(y0 + strip, ny)
        h = y1 - y0
        p0, p1, p2, p3, p4, p5, p6, tmp = (b[:h] for b in bufs)
        sub = data[y0:y1]
        p0[...] = sub[:, 0 : nx - 6]
        p1[...] = sub[:, 1 : nx - 5]
        p2[...] = sub[:, 2 : nx - 4]
        p3[...] = sub[:, 3 : nx - 3]
        p4[...] = sub[:, 4 : nx - 2]
        p5[...] = sub[:, 5 : nx - 1]
        p6[...] = sub[:, 6:nx]
        rowmed[y0:y1] = _optmed7_vec(p0, p1, p2, p3, p4, p5, p6, tmp)

    ny_in = ny - 6
    for y0 in range(0, ny_in, strip):
        y1 = min(y0 + strip, ny_in)
        h = y1 - y0
        p0, p1, p2, p3, p4, p5, p6, tmp = (b[:h] for b in bufs)
        p0[...] = rowmed[y0:y1]
        p1[...] = rowmed[y0 + 1 : y1 + 1]
        p2[...] = rowmed[y0 + 2 : y1 + 2]
        p3[...] = rowmed[y0 + 3 : y1 + 3]
        p4[...] = rowmed[y0 + 4 : y1 + 4]
        p5[...] = rowmed[y0 + 5 : y1 + 5]
        p6[...] = rowmed[y0 + 6 : y1 + 6]
        out[y0 + 3 : y1 + 3, 3 : nx - 3] = _optmed7_vec(p0, p1, p2, p3, p4, p5, p6, tmp)

    return out


def _sparse_dilsat(cleanarr0, sat_f):
    """Exact replica of astroscrappy ``update_mask`` (``sepmed=True``) evaluated only around ``cleanarr0 >= sat_f``."""
    sat_cand = cleanarr0 >= sat_f
    if not np.any(sat_cand):
        return np.zeros(cleanarr0.shape, dtype=np.bool_)
    ny, nx = cleanarr0.shape
    thresh = sat_f / np.float32(10.0)
    satpixels = np.zeros((ny, nx), dtype=np.bool_)
    pad = 3
    for ty0, ty1, tx0, tx1 in _coarse_boxes(sat_cand, bin_size=16):
        y0, y1 = max(0, ty0 - pad), min(ny, ty1 + pad)
        x0, x1 = max(0, tx0 - pad), min(nx, tx1 + pad)
        sub_m5 = sepmedfilt7(np.ascontiguousarray(cleanarr0[y0:y1, x0:x1]))
        ly0, ly1 = ty0 - y0, ty1 - y0
        lx0, lx1 = tx0 - x0, tx1 - x0
        satpixels[ty0:ty1, tx0:tx1] |= sat_cand[ty0:ty1, tx0:tx1] & (sub_m5[ly0:ly1, lx0:lx1] > thresh)
    return dilate5(satpixels.astype(np.uint8), 2).astype(np.bool_)


def _laplacian_rebin(arr):
    sub = subsample(arr)
    conv = laplaceconvolve(sub)
    conv[conv < 0] = 0.0
    return rebin(conv)


def _grow_and_filter(cosmics, sp, goodpix, sigclip_f, sigcliplow_f):
    c = dilate3(cosmics.astype(np.uint8))
    c &= goodpix
    c &= sp > sigclip_f
    c = dilate3(c.astype(np.uint8))
    c &= goodpix
    c &= sp > sigcliplow_f
    return c.astype(np.bool_)


def _sparse_objlim(cleanarr, noise, sp, cand, objlim):
    """Evaluate ``cand & ((sp / f) > objlim)`` with fine-structure medians computed only around ``cand``."""
    ny, nx = cand.shape
    out = np.zeros((ny, nx), dtype=np.bool_)
    objlim_f = np.float32(objlim)
    # sepmedfilt5 has radius 2 and sepmedfilt9 has radius 4 -> pad by 6.
    pad = 6
    for ty0, ty1, tx0, tx1 in _coarse_boxes(cand, bin_size=16):
        y0, y1 = max(0, ty0 - pad), min(ny, ty1 + pad)
        x0, x1 = max(0, tx0 - pad), min(nx, tx1 + pad)
        sub_c = np.ascontiguousarray(cleanarr[y0:y1, x0:x1])
        f_sub = sepmedfilt5(sub_c)
        m7_sub = sepmedfilt9(f_sub)
        ly0, ly1 = ty0 - y0, ty1 - y0
        lx0, lx1 = tx0 - x0, tx1 - x0
        f_in = (f_sub[ly0:ly1, lx0:lx1] - m7_sub[ly0:ly1, lx0:lx1]) / noise[ty0:ty1, tx0:tx1]
        np.maximum(f_in, np.float32(0.01), out=f_in)
        c_in = cand[ty0:ty1, tx0:tx1]
        out[ty0:ty1, tx0:tx1] |= c_in & ((sp[ty0:ty1, tx0:tx1] / f_in) > objlim_f)
    return out


def _clean_meanmask_sparse(cleanarr, clean_var, crmask, mask, bg_cache):
    """Masked 5x5 mean cleaning matching ``astroscrappy`` ``clean_meanmask`` on interior ``crmask`` pixels."""
    ny, nx = cleanarr.shape
    ys, xs = np.nonzero(crmask[2 : ny - 2, 2 : nx - 2])
    if ys.size == 0:
        return
    ys = ys + 2
    xs = xs + 2
    good = ~(crmask | mask)
    ny_idx = ys[:, None] + _CLEAN_DY[None, :]
    nx_idx = xs[:, None] + _CLEAN_DX[None, :]
    g = good[ny_idx, nx_idx]
    numpix = g.sum(axis=1)
    vals_a = np.where(g, cleanarr[ny_idx, nx_idx], np.float32(0.0))
    vals_v = np.where(g, clean_var[ny_idx, nx_idx], np.float32(0.0))
    # Sequential float32 accumulation matches astroscrappy's row-major C loop rounding.
    sa = np.zeros(ys.size, dtype=np.float32)
    sv = np.zeros(ys.size, dtype=np.float32)
    for k in range(25):
        sa += vals_a[:, k]
        sv += vals_v[:, k]
    has_good = numpix > 0
    if not np.all(has_good):
        if "bg" not in bg_cache:
            valid = ~mask
            n_val = int(np.count_nonzero(valid))
            bg_cache["bg"] = np.float32(_as_median(np.ascontiguousarray(cleanarr[valid], dtype=np.float32), n_val))
            bg_cache["bgv"] = np.float32(_as_median(np.ascontiguousarray(clean_var[valid], dtype=np.float32), n_val))
        safe_n = np.where(has_good, numpix, 1).astype(np.float32)
        sa = np.where(has_good, sa / safe_n, bg_cache["bg"])
        sv = np.where(has_good, sv / safe_n, bg_cache["bgv"])
    else:
        sa /= numpix.astype(np.float32)
        sv /= numpix.astype(np.float32)
    cleanarr[ys, xs] = sa
    clean_var[ys, xs] = sv


@_one_openmp_thread()
def _fast_lacosmic_primary(sci_data, existing_mask, satlevel, gain, readnoise, sigclip, objlim, niter, invar=None):
    """Exact replica of ``astroscrappy.detect_cosmics`` for ``sepmed=True, fsmode='median', cleantype='meanmask'``.

    Computes the full-frame Laplacian significance and noise once, evaluates fine-structure
    medians only around above-threshold candidates, restricts iteration 2 to the spatial
    influence boxes of iteration 1 detections, and returns reusable iteration-0 state for
    the faint pass.
    """
    gain_f = np.float32(gain)
    rn_f = np.float32(readnoise)
    sat_f = np.float32(satlevel)
    sigclip_f = np.float32(sigclip)
    sigcliplow_f = np.float32(0.3) * sigclip_f

    cleanarr0 = np.empty(sci_data.shape, dtype=np.float32, order="C")
    cleanarr0[:, :] = sci_data * float(gain_f)
    rn2 = np.float32(float(rn_f) * float(rn_f))

    clean_var0 = (
        np.ascontiguousarray(invar * float(gain_f * gain_f), dtype=np.float32) if invar is not None else cleanarr0 + rn2
    )
    dilsatpixels = _sparse_dilsat(cleanarr0, sat_f)
    m5 = _fast_sepmedfilt7(clean_var0)

    np.maximum(m5, np.float32(0.00001), out=m5)
    noise0 = np.sqrt(m5)
    del m5

    s0 = _laplacian_rebin(cleanarr0)
    s0 /= np.float32(2.0) * noise0
    sp0 = s0 - _fast_sepmedfilt7(s0)
    del s0

    mask1 = dilsatpixels | dilate3(np.asarray(existing_mask, dtype=np.uint8)).astype(np.bool_)
    goodpix1 = ~mask1
    cand1 = (sp0 > sigclip_f) & goodpix1
    cosmics0 = _sparse_objlim(cleanarr0, noise0, sp0, cand1, objlim)
    crmask1 = _grow_and_filter(cosmics0, sp0, goodpix1, sigclip_f, sigcliplow_f)

    if niter == 2 and np.any(crmask1):
        ny, nx = cleanarr0.shape
        cleanarr1 = cleanarr0.copy()
        clean_var1 = clean_var0.copy()
        bg_cache = {}
        _clean_meanmask_sparse(cleanarr1, clean_var1, crmask1, mask1, bg_cache)

        # Influence radius of a cleaned pixel is 6 px (sepmed7 of sepmed7 / sepmed9 of sepmed5)
        # plus 2 px from two dilate3 grows -> 8 px inner update zone, 8 px outer filter halo.
        inner_pad = 8
        total_pad = 16
        crmask_iter1 = np.zeros_like(crmask1)
        for by0, by1, bx0, bx1 in _coarse_boxes(crmask1, bin_size=16):
            iy0, iy1 = max(0, by0 - inner_pad), min(ny, by1 + inner_pad)
            ix0, ix1 = max(0, bx0 - inner_pad), min(nx, bx1 + inner_pad)
            y0, y1 = max(0, by0 - total_pad), min(ny, by1 + total_pad)
            x0, x1 = max(0, bx0 - total_pad), min(nx, bx1 + total_pad)
            sub_ca = np.ascontiguousarray(cleanarr1[y0:y1, x0:x1])
            sub_cv = np.ascontiguousarray(clean_var1[y0:y1, x0:x1])
            sub_gp = np.ascontiguousarray(goodpix1[y0:y1, x0:x1])
            s_p = _laplacian_rebin(sub_ca)
            m5_p = sepmedfilt7(sub_cv)
            np.maximum(m5_p, np.float32(0.00001), out=m5_p)
            noise_p = np.sqrt(m5_p)
            s_p /= np.float32(2.0) * noise_p
            sp_p = s_p - sepmedfilt7(s_p)
            cand_p = (sp_p > sigclip_f) & sub_gp
            if np.any(cand_p):
                f_p = sepmedfilt5(sub_ca)
                m7_p = sepmedfilt9(f_p)
                f_p = (f_p - m7_p) / noise_p
                np.maximum(f_p, np.float32(0.01), out=f_p)
                c_p = cand_p & ((sp_p / f_p) > np.float32(objlim))
                c_p = _grow_and_filter(c_p, sp_p, sub_gp, sigclip_f, sigcliplow_f)
                ly0, ly1 = iy0 - y0, iy1 - y0
                lx0, lx1 = ix0 - x0, ix1 - x0
                crmask_iter1[iy0:iy1, ix0:ix1] |= c_p[ly0:ly1, lx0:lx1]
        crmask1 |= crmask_iter1

    return crmask1, (cleanarr0, noise0, sp0, dilsatpixels)


@_one_openmp_thread()
def _fast_lacosmic_faint(state, existing_mask, sigclip, objlim):
    """Run a single-iteration faint L.A.Cosmic pass reusing iteration-0 Laplacian and noise maps."""
    cleanarr0, noise0, sp0, dilsatpixels = state
    sigclip_f = np.float32(sigclip)
    sigcliplow_f = np.float32(0.3) * sigclip_f
    mask2 = dilsatpixels | dilate3(np.asarray(existing_mask, dtype=np.uint8)).astype(np.bool_)
    goodpix2 = ~mask2
    cand2 = (sp0 > sigclip_f) & goodpix2
    cosmics2 = _sparse_objlim(cleanarr0, noise0, sp0, cand2, objlim)
    return _grow_and_filter(cosmics2, sp0, goodpix2, sigclip_f, sigcliplow_f)


def _filter_faint_components(crmask, sci_data, bkg_rms_map, faint_cfg, sky_map=None):
    """Keep only elongated, high-contrast components from a low-threshold CR pass.

    Single/double-pixel hits at low sigclip are indistinguishable from noise
    and star shot noise, so they are dropped; multi-pixel worms (elongated,
    bright vs local rms) are almost never stars.
    """
    return _filter_components(
        crmask,
        sci_data,
        bkg_rms_map,
        sky_map,
        min_area=faint_cfg["min_component_area"],
        max_area=faint_cfg["max_component_area"],
        min_elongation=faint_cfg["min_elongation"],
        min_contrast=faint_cfg["min_contrast_sigma"],
    )


def _detect_residual_faint_components(sci_data, existing_mask, sky_map, bkg_rms_map, cfg, *, gain, read_noise, header):
    """Find faint multi-pixel CR candidates from a cheap residual map.

    The full L.A.Cosmic pass remains responsible for compact and single-pixel
    detections. This opt-in path targets elongated residuals and applies the
    PSF and component gates before returning candidates.
    """
    if sky_map is None:
        return np.zeros(sci_data.shape, dtype=bool)
    residual_cfg = cfg["faint_cr"]["residual"]
    residual = np.maximum(np.asarray(sci_data, dtype=np.float32) - np.asarray(sky_map, dtype=np.float32), 0.0)
    if bkg_rms_map is None:
        safe_rms = np.ones(sci_data.shape, dtype=np.float32)
    else:
        # Detection requires a measured RMS; unknown pixels cannot seed a CR.
        safe_rms = rms_or_robust(bkg_rms_map, fallback=np.inf)
    candidate = residual >= residual_cfg["threshold_sig"] * safe_rms
    candidate &= ~np.asarray(existing_mask, dtype=bool)
    candidate &= np.isfinite(residual)
    if cfg["psf_aware"]:
        candidate = _apply_psf_protection(
            candidate, sci_data, cfg["psf_fwhm_guess"], gain, read_noise, bkg_rms_map, sky_map=sky_map, header=header
        )
    return _filter_faint_components(candidate, sci_data, bkg_rms_map, residual_cfg, sky_map=sky_map)


def detect_cosmic_rays(
    sci_data,
    existing_mask,
    saturation_level,
    gain,
    read_noise,
    config,
    bkg_rms_map=None,
    sky_map=None,
    header=None,
):
    """
    Detect cosmic rays in the science data.

    Args:
        sci_data (ndarray): Science image data array
        existing_mask (ndarray): Boolean mask of already masked pixels
        saturation_level (float): Saturation level for the detector, in ADU
        gain (float): Gain value in e-/ADU
        read_noise (float): Read noise in electrons
        config (dict): ``cosmic_ray`` section overrides (merged over the packaged defaults)
        bkg_rms_map (ndarray, optional): Background RMS map for post-detection gates.
        sky_map (ndarray, optional): Sky map used by the residual faint-CR path.
        header (dict, optional): FITS header forwarded to PSF protection.

    Returns:
        ndarray: Boolean mask of newly detected cosmic ray pixels
    """
    cfg = section_config("cosmic_ray", config)
    faint_cfg = cfg["faint_cr"]
    sci_data = _fill_holes(sci_data, sky_map, bkg_rms_map)
    sigclip = cfg["sigclip"]
    objlim = _adjust_dynamic_objlim(cfg["dynamic_objlim"], existing_mask, cfg["objlim"])
    primary_niter = cfg["niter"]
    faint_active = faint_cfg["enable"] and faint_cfg["niter"] > 0
    # One-pass mode: the loose thresholds that used to justify a second full
    # L.A.Cosmic run are applied to the primary pass, and the morphology gate
    # (elongated, high-contrast components only) does the discrimination the
    # second pass used to do.
    single_pass = primary_niter > 0 and cfg["single_pass"] and faint_active
    if single_pass:
        sigclip = faint_cfg["sigclip"]
        objlim = objlim * faint_cfg["objlim_boost"]
        print("    Single-pass CR mode: loose thresholds with the morphology gate.")

    variance = None
    if sky_map is not None and bkg_rms_map is not None:
        # The measured noise of the sky and the photon noise of the sources. L.A.Cosmic would take both
        # from the pixel values, which is wrong once the sky is subtracted.
        variance = rms_or_robust(bkg_rms_map) ** 2 + np.maximum(sci_data - sky_map, 0) / gain

    use_fast = (
        detect_cosmics is _ORIG_DETECT_COSMICS
        and cfg["sepmed"]
        and cfg["fsmode"] == "median"
        and cfg["cleantype"] == "meanmask"
        and primary_niter in (1, 2)
        and sci_data.ndim == 2
        and min(sci_data.shape) >= 32
        and bool(np.isfinite(sci_data).all())
        and (variance is None or (variance.dtype == np.float32 and bool(np.isfinite(variance).all())))
    )
    fast_state = None

    def lacosmic(inmask, sigclip_v, objlim_v, niter_v):
        crmask_out, _ = detect_cosmics(
            sci_data,
            inmask=inmask,
            invar=variance,
            satlevel=saturation_level * gain,  # astroscrappy compares it with electrons
            gain=gain,
            readnoise=read_noise,
            sigclip=sigclip_v,
            objlim=objlim_v,
            niter=niter_v,
            sepmed=cfg["sepmed"],
            cleantype=cfg["cleantype"],
            fsmode=cfg["fsmode"],
            psffwhm=cfg["psffwhm"],
            psfsize=cfg["psfsize"],
            verbose=False,
        )
        return np.ascontiguousarray(crmask_out, dtype=bool) & ~star_cores

    psf_fwhm, resolved = _fwhm_from_header(header, None), False
    star_cores = np.zeros(sci_data.shape, dtype=bool)
    if cfg["psf_aware"] and sky_map is not None and bkg_rms_map is not None:
        peaks = _bright_peaks(sci_data, sky_map, bkg_rms_map, existing_mask)
        measured = _fwhm_from_stars(*peaks)
        if measured is None:
            star_cores[_star_like(*peaks)] = True
            star_cores = binary_dilation(star_cores, _TOUCHING)
        else:
            width, resolved = measured
            psf_fwhm = width if psf_fwhm is None else min(psf_fwhm, width)
    if psf_fwhm is None:
        psf_fwhm = float(cfg["psf_fwhm_guess"])
    if resolved:
        objlim *= cfg["objlim_resolved"]
    undersampled = not resolved and psf_fwhm < _UNDERSAMPLED_FWHM

    def without_stars(mask):
        return _apply_psf_protection(
            mask, sci_data, psf_fwhm, gain, read_noise, bkg_rms_map, sky_map, undersampled=undersampled
        )

    crmask = np.zeros(sci_data.shape, dtype=bool)
    if primary_niter > 0:
        try:
            if use_fast:
                crmask_raw, fast_state = _fast_lacosmic_primary(
                    sci_data,
                    existing_mask,
                    saturation_level * gain,
                    gain,
                    read_noise,
                    sigclip,
                    objlim,
                    primary_niter,
                    invar=variance,
                )
                crmask = crmask_raw & ~star_cores
            else:
                crmask = lacosmic(existing_mask, sigclip, objlim, primary_niter)
        except Exception as exc:
            raise StageFailure("cosmic_ray.primary", exc) from exc
        try:
            if single_pass:
                crmask = _filter_faint_components(crmask, sci_data, bkg_rms_map, faint_cfg, sky_map=sky_map)
            else:
                if cfg["psf_aware"]:
                    crmask = without_stars(crmask)
                crmask = _filter_components(
                    crmask,
                    sci_data,
                    bkg_rms_map,
                    sky_map,
                    max_area=cfg["max_component_area"],
                    min_contrast=cfg["min_component_contrast_sigma"],
                    tracks_off=existing_mask,
                )
            if cfg["dilate_cr"]:
                print("    Applying morphological dilation to cosmic ray mask...")
                crmask = dilation(crmask, footprint=disk(cfg["dilation_radius"]))
        except Exception as exc:
            raise StageFailure("cosmic_ray.postprocess", exc) from exc

    if faint_active and not single_pass:
        try:
            if faint_cfg["enhancement"] == "residual":
                print("    Running residual faint-CR enhancement...")
                faint_kept = _detect_residual_faint_components(
                    sci_data,
                    existing_mask | crmask,
                    sky_map,
                    bkg_rms_map,
                    cfg,
                    gain=gain,
                    read_noise=read_noise,
                    header=header,
                )
            else:
                print("    Running faint-CR pass (configured sigclip + morphology gate)...")
                if fast_state is not None and faint_cfg["niter"] == 1:
                    faint_raw = (
                        _fast_lacosmic_faint(
                            fast_state,
                            existing_mask | crmask,
                            faint_cfg["sigclip"],
                            objlim * faint_cfg["objlim_boost"],
                        )
                        & ~star_cores
                    )
                else:
                    faint_raw = lacosmic(
                        existing_mask | crmask,
                        faint_cfg["sigclip"],
                        objlim * faint_cfg["objlim_boost"],
                        faint_cfg["niter"],
                    )
                if cfg["psf_aware"] and undersampled:
                    faint_raw = without_stars(faint_raw)
                faint_kept = _filter_faint_components(faint_raw, sci_data, bkg_rms_map, faint_cfg, sky_map=sky_map)
        except Exception as exc:
            raise StageFailure("cosmic_ray.faint", exc) from exc
        n_faint = int(np.count_nonzero(faint_kept))
        if n_faint:
            print(f"    Faint-CR pass kept {n_faint} pixels.")
        crmask = crmask | faint_kept

    crmask = _grow_into_wings(crmask, sci_data, sky_map, bkg_rms_map, cfg["wing_sigma"])
    cr_add_mask = crmask & ~existing_mask
    num_new_pixels = np.count_nonzero(cr_add_mask)
    if num_new_pixels > 0:
        print(f"  Detected {num_new_pixels} new cosmic ray pixels.")
    return cr_add_mask
