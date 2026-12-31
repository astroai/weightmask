import time
from functools import partial
from typing import NamedTuple

import numpy as np
import scipy.ndimage as ndi
from astropy.stats import mad_std
from skimage.draw import line
from skimage.measure import find_contours, label
from skimage.morphology import dilation, disk
from skimage.transform import hough_line, hough_line_peaks

from .config import section_config
from .utils import nan_reduce, rms_or_robust, rms_valid_mask, robust_rms


class StreakDetection(NamedTuple):
    """``mask`` of streak pixels and the per-stage ``report`` (candidates, accepted lines, vetoes)."""

    mask: np.ndarray
    report: dict


def _normalize_angle_deg(angle_deg):
    """Normalize an angle to the [0, 180) degree range."""
    return (angle_deg + 180.0) % 180.0


def _bin_array(data_sub, bin_factor):
    """Mean-bin an array by an integer factor, trimming the leftover border."""
    bh = data_sub.shape[0] // bin_factor
    bw = data_sub.shape[1] // bin_factor
    return data_sub[: bh * bin_factor, : bw * bin_factor].reshape(bh, bin_factor, bw, bin_factor).mean(axis=(1, 3))


_EDGE_BUFFER_DEFAULT = 32


def _clip_line_to_image(anchor, direction, shape):
    """Clip an infinite line to the image bounds."""
    h, w = shape
    ax, ay = anchor
    dx, dy = direction
    points = []

    if abs(dx) > 1e-6:
        for x in (0.0, float(w - 1)):
            t = (x - ax) / dx
            y = ay + t * dy
            if 0.0 <= y <= h - 1:
                points.append((x, y))

    if abs(dy) > 1e-6:
        for y in (0.0, float(h - 1)):
            t = (y - ay) / dy
            x = ax + t * dx
            if 0.0 <= x <= w - 1:
                points.append((x, y))

    unique_points = []
    for point in points:
        if not any(np.allclose(point, existing, atol=1e-6) for existing in unique_points):
            unique_points.append(point)

    if len(unique_points) < 2:
        return None

    max_pair = None
    max_dist = -1.0
    for i, p0 in enumerate(unique_points):
        for p1 in unique_points[i + 1 :]:
            dist = np.hypot(p1[0] - p0[0], p1[1] - p0[1])
            if dist > max_dist:
                max_dist = dist
                max_pair = (p0, p1)
    return max_pair


def _edges_touched(endpoints, shape, edge_buffer):
    """Return the set of image edges touched by the endpoints."""
    h, w = shape
    touched = set()
    for x, y in endpoints:
        if x <= edge_buffer:
            touched.add("left")
        if x >= (w - 1 - edge_buffer):
            touched.add("right")
        if y <= edge_buffer:
            touched.add("top")
        if y >= (h - 1 - edge_buffer):
            touched.add("bottom")
    return touched


def _adjust_confidence_for_mask(confidence_threshold, existing_mask):
    """Raise the accept threshold in proportion to the excluded-pixel fraction.

    A heavily masked image has fewer independent pixels to confirm a trail, so
    the confidence bar is raised by a capped amount.
    """
    if existing_mask is not None:
        return confidence_threshold + min(0.25, 20.0 * float(np.mean(existing_mask)))
    return confidence_threshold


def _sample_trail_strip(image, endpoints, strip_length, strip_width, interpolation_order):
    """Sample a trail-aligned strip using interpolation in local trail coordinates."""
    (x0, y0), (x1, y1) = endpoints
    dx = x1 - x0
    dy = y1 - y0
    length = np.hypot(dx, dy)
    if length <= 1.0:
        return None

    direction = np.array([dx, dy], dtype=np.float32) / length
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    center = np.array([(x0 + x1) * 0.5, (y0 + y1) * 0.5], dtype=np.float32)

    sample_length = int(max(strip_length, np.ceil(length) + 1))
    sample_width = int(max(strip_width, 5))
    t = np.linspace(-0.5 * (sample_length - 1), 0.5 * (sample_length - 1), sample_length, dtype=np.float32)
    v = np.linspace(-0.5 * (sample_width - 1), 0.5 * (sample_width - 1), sample_width, dtype=np.float32)

    x_coords = center[0] + t[:, None] * direction[0] + v[None, :] * normal[0]
    y_coords = center[1] + t[:, None] * direction[1] + v[None, :] * normal[1]
    inside = (x_coords >= 0.0) & (x_coords <= image.shape[1] - 1) & (y_coords >= 0.0) & (y_coords <= image.shape[0] - 1)

    sampled = ndi.map_coordinates(
        image,
        [y_coords.ravel(), x_coords.ravel()],
        order=int(interpolation_order),
        mode="constant",
        cval=0.0,
    ).reshape(sample_length, sample_width)
    sampled = np.where(inside, sampled, np.nan)

    return {
        "sampled": sampled,
        "inside": inside,
        "x_coords": x_coords,
        "y_coords": y_coords,
    }


def _strip_pixels(strip, flagged):
    """Rows and columns (with repeats) of the image pixels whose centres lie in ``flagged`` strip cells.

    Rounding each cell to one pixel instead leaves about one pixel in eight of a
    slanted trail unmasked, because the two unit grids are rotated.
    """
    origin, along, across = _strip_axes(strip, flagged.shape)
    rows, columns = np.nonzero(flagged)
    # Half-pixel samples reach every pixel a cell overlaps; keep the centres inside.
    cells = origin + rows[:, None] * along + columns[:, None] * across
    samples = [cells + a * along + b * across for a in (-0.25, 0.25) for b in (-0.25, 0.25)]
    pixels = np.rint(np.concatenate(samples)).astype(int)
    row, column = (np.rint((pixels - origin) @ axis).astype(int) for axis in (along, across))
    inside = (row >= 0) & (row < flagged.shape[0]) & (column >= 0) & (column < flagged.shape[1])
    inside[inside] = flagged[row[inside], column[inside]]
    return pixels[inside].T


def _strip_background(sampled, sideband):
    """Row background and robust noise of a sampled strip from its sidebands.

    Returns ``(background_pixels, bg_med, bg_std, row_bg)`` or None when the
    sidebands hold fewer than 50 finite samples.
    """
    background_pixels = sampled[:, sideband]
    bg_values = background_pixels[np.isfinite(background_pixels)]
    if bg_values.size < 50:
        return None
    bg_med = np.median(bg_values)
    bg_std = mad_std(bg_values, ignore_nan=True)
    if not np.isfinite(bg_std) or bg_std <= 1e-6:
        bg_std = np.std(bg_values)
    if not np.isfinite(bg_std) or bg_std <= 1e-6:
        bg_std = np.nanstd(sampled)
    if not np.isfinite(bg_std) or bg_std <= 1e-6:
        bg_std = 1e-3
    row_bg = nan_reduce(np.nanmedian, background_pixels, axis=1)
    row_bg = np.where(np.isfinite(row_bg), row_bg, bg_med)
    return background_pixels, bg_med, bg_std, row_bg


def _largest_near_center(mask_1d):
    """Keep the contiguous support region closest to the strip center."""
    if not np.any(mask_1d):
        return mask_1d

    labels, n = ndi.label(mask_1d.astype(np.uint8))
    if n <= 1:
        return mask_1d

    center = 0.5 * (len(mask_1d) - 1)
    best_label = None
    best_score = None
    for label_idx in range(1, n + 1):
        idx = np.where(labels == label_idx)[0]
        centroid = idx.mean()
        score = (abs(centroid - center), -len(idx))
        if best_score is None or score < best_score:
            best_score = score
            best_label = label_idx
    return labels == best_label


def _largest_contiguous_run(mask_1d, max_gap=0, min_run_length=1, valid=None):
    """Return the longest coherent group of runs in a 1D mask.

    ``max_gap`` is the largest number of false samples allowed between two
    support runs before they are treated as unrelated. ``min_run_length``
    discards isolated short runs before grouping, which keeps a few noise pixels
    from joining otherwise separate fragments. The selected runs are returned
    without filling their gaps, so this preserves the measured support while
    preventing a faint-but-real dashed trail from being truncated to its
    longest bright fragment. With ``max_gap=0`` and the default minimum run
    length, this retains the historical longest-contiguous-run behavior.
    Optional valid samples exclude occluded locations from run selection,
    without filling or detecting anything in those locations.
    """
    mask_1d = np.asarray(mask_1d, dtype=bool)
    if valid is not None:
        keep = np.zeros_like(mask_1d)
        keep[valid] = _largest_contiguous_run(mask_1d[valid], max_gap, min_run_length)
        return keep
    if not np.any(mask_1d):
        return mask_1d

    labels, n = ndi.label(mask_1d.astype(np.uint8))
    if n <= 1:
        return mask_1d if np.count_nonzero(mask_1d) >= max(1, int(min_run_length)) else np.zeros_like(mask_1d)

    runs = []
    for label_idx in range(1, n + 1):
        indices = np.flatnonzero(labels == label_idx)
        runs.append((int(indices[0]), int(indices[-1]), int(indices.size)))

    minimum = max(1, int(min_run_length))
    if minimum > 1:
        runs = [run for run in runs if run[2] >= minimum]
        if not runs:
            return np.zeros_like(mask_1d)

    gap = max(0, int(max_gap))
    groups = []
    for start, end, count in runs:
        if groups and start - groups[-1][1] - 1 <= gap:
            groups[-1] = (groups[-1][0], end, groups[-1][2] + count)
        else:
            groups.append((start, end, count))

    # Match the old primary criterion (number of true samples), with span and
    # earliest start as deterministic tie-breakers.
    best = max(groups, key=lambda group: (group[2], group[1] - group[0] + 1, -group[0]))
    keep = np.zeros_like(mask_1d)
    best_start, best_end, _best_count = best
    for start, end, count in runs:
        if count >= minimum and start >= best_start and end <= best_end:
            keep[start : end + 1] = True
    return keep


def _rows_with_flux(significance, window=33, threshold=4.0):
    """Strip rows around which the trail's own columns hold significant flux.

    One pixel above a low cut is no evidence for a row: across ten columns the
    noise alone supplies one half of the time, which runs a trail on past its end
    and drops rows of a faint one. The sum over ``window`` rows tells the two
    apart. Pixels are clipped so that a star's remnant cannot stand in for it.
    """
    known = np.isfinite(significance)
    kernel = np.ones(window)
    flux = np.convolve(np.where(known, np.clip(significance, -3.0, 3.0), 0.0).sum(axis=1), kernel, mode="same")
    count = np.convolve(known.sum(axis=1), kernel, mode="same")
    return known.any(axis=1) & (flux > threshold * np.sqrt(count))


def _strip_axes(strip, shape):
    """Image ``(y, x)`` of a strip's first cell and of one step along and across it."""
    x, y = (strip[name].astype(np.float64) for name in ("x_coords", "y_coords"))
    origin = np.array([y[0, 0], x[0, 0]])
    along = (np.array([y[-1, 0], x[-1, 0]]) - origin) / (shape[0] - 1)
    across = (np.array([y[0, -1], x[0, -1]]) - origin) / (shape[1] - 1)
    return origin, along, across


def _refit_endpoints_from_strip(strip, centered, bg_std):
    """Refit the trail's endpoints to the ridge it leaves in blocks of strip rows.

    A Hough bin is one degree wide, so over a CCD a candidate can miss either end
    of its trail by tens of pixels. One row of a faint trail says nothing about
    where the trail is, but the mean profile of a block of rows does; the line
    through the block peaks is the trail. Returns new endpoints, or ``None`` when
    the blocks do not agree on a line or the present one is already right.
    """
    h, w = centered.shape
    block = int(np.clip(h // 32, 8, 96))
    n_blocks = h // block
    if n_blocks < 3:
        return None
    # Clipped, so that a star's remnant weighs no more than the trail.
    clipped = np.clip(centered[: n_blocks * block] / bg_std, -3.0, 3.0).reshape(n_blocks, block, w)
    known = np.isfinite(clipped)
    box = np.ones((1, 5))
    flux = ndi.convolve(np.where(known, clipped, 0.0).sum(axis=1), box, mode="constant")
    significance = flux / np.sqrt(
        np.maximum(ndi.convolve(known.sum(axis=1).astype(np.float64), box, mode="constant"), 1)
    )
    peaks = np.argmax(significance, axis=1)
    found = np.flatnonzero(significance[np.arange(n_blocks), peaks] > 5.0)
    if found.size < 3:
        return None
    offsets = np.clip(peaks[found, None] + np.arange(-4, 5), 0, w - 1)
    weights = np.maximum(significance[found[:, None], offsets], 0.0)
    columns = (weights * offsets).sum(axis=1) / weights.sum(axis=1)
    rows = (found + 0.5) * block - 0.5

    first, second = np.triu_indices(rows.size, k=1)
    slope = np.median((columns[second] - columns[first]) / (rows[second] - rows[first]))
    residual = columns - slope * rows
    agree = np.abs(residual - np.median(residual)) <= 3.0
    if np.count_nonzero(agree) < 3 or 2 * np.count_nonzero(agree) < rows.size:
        return None  # star soup, not one line
    if np.ptp(rows[agree]) < 100:
        return None  # a star, not the strip
    slope, start = np.polyfit(rows[agree], columns[agree], 1)
    if abs(slope) * h < 0.25:
        return None  # sub-pixel drift over the strip; resampling buys nothing
    origin, along, across = _strip_axes(strip, centered.shape)
    ends = [origin + row * along + (start + slope * row) * across for row in (0, h - 1)]
    return tuple((float(x), float(y)) for y, x in ends)


# A star bright enough for its diffraction spikes to pass for trails: its peak,
# in units of the background RMS.
_SPIKE_STAR_SIGMA = 300.0
# The spike of a star with light L, in the same units, sinks into the noise at sqrt(0.2 L)
# pixels from it (MegaCam 931329p). It passes the star's centre by at most this many pixels.
_SPIKE_REACH = 0.2
_SPIKE_OFFSET_PX = 12.0
# A bad column or a bleed trail stays in its columns; a line that leaves them by more is neither.
_GRID_DRIFT_PX = 12.0
# A line that follows the grid is wider than this only when it is a band of bad columns or rows.
_GRID_SUPPORT_WIDTH = 12
# How far beside a line its flanks are: past the wings of a trail.
_FLANK_OFFSET_PX = 7.5


def _fades_from_a_star(brightness, flux, noise, positions, dashed=False):
    """Whether a line is a diffraction spike: bright beside a star, faint away from it.

    A trail keeps its brightness along its length, and passes a star by chance. A
    spike falls with the square of the distance from its star or faster (with the
    cube on CFHT MegaCam). The line is split in three parts by the brightness that
    the spikes of the stars in the strip would have there, and it is a spike when
    the faintest part is clearly fainter than half of the brighter of the other
    two. (The nearest need not be the brightest, as the line may miss the star.)
    A trail that runs along a spike is saved by its own light, far from the star.
    A ``dashed`` trail, whose gaps may fill most of the faintest part, is saved by
    its dashes: what is lit has the brightness of the trail in all three parts.

    A line that runs through a star and stays within the reach of its spikes has more
    to prove, as spikes can fall as slowly as the distance: unless it is steady, its
    faintest part must be three quarters as bright. If ``dashed``, it must be steady,
    because the pieces of a spike's edge miss the star and may be brightest anywhere.

    ``brightness`` is the significance of the whole strip, masked sources included;
    ``flux`` and ``noise`` are those of its measured rows (NaN elsewhere) and
    ``positions`` those rows' pixels along the line.
    """
    brightness = np.nan_to_num(brightness, nan=0.0)
    labels, n_stars = ndi.label(brightness > _SPIKE_STAR_SIGMA)
    if not n_stars:
        return False
    index = np.arange(1, n_stars + 1)
    light = ndi.sum_labels(brightness, labels, index)
    stars = ndi.mean(np.broadcast_to(positions[:, None], labels.shape), labels, index)

    measured = np.flatnonzero(np.isfinite(flux))
    if measured.size < 24:
        return False
    # The median of a block is not moved by what is left of a source beside the line.
    blocks = np.array_split(measured, max(6, measured.size // 12))
    at = np.array([np.mean(positions[rows]) for rows in blocks])
    level = np.array([np.median(flux[rows]) for rows in blocks])
    error = np.array([1.25 * np.sqrt(np.mean(noise[rows] ** 2) / rows.size) for rows in blocks])
    # What the spikes of these stars would leave there, up to a factor.
    expected = np.sum(light / np.maximum(np.abs(at[:, None] - stars), 10.0) ** 2, axis=1)
    near, middle, far = parts = np.array_split(np.argsort(-expected, kind="stable"), 3)
    bright = max((near, middle), key=lambda part: np.median(level[part]))
    errors = [1.25 * np.sqrt(np.mean(error[part] ** 2) / part.size) for part in (far, bright)]
    reference = np.median(level[bright])
    ratio = min(0.5, 10.0 * np.median(expected[far]) / np.median(expected[bright]))
    columns = np.arange(brightness.shape[1]) - 0.5 * (brightness.shape[1] - 1)
    offset = np.abs(ndi.mean(np.broadcast_to(columns, labels.shape), labels, index))
    reach = np.where(offset <= _SPIKE_OFFSET_PX, np.sqrt(_SPIKE_REACH * light), 0.0)
    within = np.any(np.abs(positions[measured, None] - stars) < reach, axis=1)
    if np.mean(within) >= 0.95 and not _is_steady(flux, 0.75):
        if dashed:
            return True
        ratio = 0.75
    if dashed:
        lit = [level[part][level[part] > 0.5 * reference] for part in parts]
        if all(dashes.size and abs(np.median(dashes) - reference) <= 0.25 * reference for dashes in lit):
            return False
    return bool(np.median(level[far]) + 3.0 * np.hypot(errors[0], ratio * errors[1]) < ratio * reference)


def _rejected(shape, reason, support_width=0, row_hit_fraction=0.0, mask_pixels=0):
    return np.zeros(shape, dtype=bool), {
        "support_width": support_width,
        "row_hit_fraction": row_hit_fraction,
        "mask_pixels": mask_pixels,
        "reject_reason": reason,
    }


def _significance_image(data_sub, bkg_rms_map, existing_mask):
    """``data_sub`` in units of its background RMS, NaN where that says nothing."""
    if bkg_rms_map is None:
        image = data_sub
    else:
        # Detection threshold: where the background RMS is unknown (the ``inf``
        # sentinel from ``estimate_background``) there is no significance to
        # assert, so those pixels are made inert exactly like existing-mask
        # pixels below -- *not* normalised by a substitute RMS, which would let
        # an unmeasurable region manufacture strip support.
        valid_rms = rms_valid_mask(bkg_rms_map)
        usable_rms = np.where(valid_rms, bkg_rms_map, 1.0)
        image = np.where(valid_rms, data_sub / np.where(usable_rms > 0, usable_rms, 1.0), np.nan)
    return image if existing_mask is None else np.where(existing_mask, np.nan, image)


def _nearest_significance(data_sub, bkg_rms_map, strip):
    """The strip's pixels in units of the background RMS, whatever the existing mask says; 0 outside."""
    yy, xx = (
        np.clip(np.rint(strip[name]).astype(int), 0, size - 1)
        for name, size in zip(("y_coords", "x_coords"), data_sub.shape)
    )
    values = np.where(strip["inside"] & np.isfinite(data_sub[yy, xx]), data_sub[yy, xx], 0.0)
    if bkg_rms_map is None:
        return values
    rms = bkg_rms_map[yy, xx]
    return np.where(rms_valid_mask(rms), values / np.where(rms > 0, rms, 1.0), 0.0)


def _strip_flux(centered, columns, span=slice(None)):
    """Mean over ``columns`` of each row of a sampled strip in ``span``, NaN where half of them are unknown."""
    known = np.count_nonzero(np.isfinite(centered[:, columns]), axis=1)
    measured = np.zeros(known.size, dtype=bool)
    measured[span] = 2 * known[span] >= max(1, np.count_nonzero(columns))
    flux = np.full(known.size, np.nan)
    flux[measured] = np.nanmean(centered[np.ix_(measured, columns)], axis=1)
    return flux, known


def _is_steady(flux, least=0.65):
    """Whether a line keeps its brightness from one end to the other, as a trail does and a spike does not.

    One fifth of it may be brighter: a star that the trail passes adds its halo there.
    """
    flux = flux[np.isfinite(flux)]
    if flux.size < 24:
        return False
    parts = sorted(np.median(part) for part in np.array_split(flux, 5))
    return parts[0] >= least * parts[-2]


def _strip_is_spike(data_sub, bkg_rms_map, strip, flux, known, noise, dashed=False):
    """``_fades_from_a_star`` for the ``_strip_flux`` of a sampled strip whose pixels have this ``noise``."""
    _origin, along, _across = _strip_axes(strip, strip["sampled"].shape)
    return _fades_from_a_star(
        _nearest_significance(data_sub, bkg_rms_map, strip),
        flux,
        noise / np.sqrt(np.maximum(known, 1)),
        np.arange(flux.size) * np.hypot(*along),
        dashed,
    )


# A line that comes closer to a side of the chip by less than this many pixels over its length is parallel to it.
_PARALLEL_DRIFT = 4.0


def _along_an_edge(rows, columns, existing_mask, shape, width):
    """True for a long line of pixels inside a band of ``width`` pixels at a side of the usable area.

    The response of a CCD ripples within some tens of pixels of its sides. On MegaCam
    2079618p HDU 23 the outer columns stand 0.6 sky RMS above the sky over the whole
    chip, which averages into a clear line. In the u band the ripples reach 60 pixels
    inwards, so that a line that keeps its distance to the side is dropped up to twice
    ``width`` from it. A trail that leaves the frame crosses the band, and is not in it.
    The band takes at most a sixteenth of a small image.
    """
    if width <= 0 or not len(rows):
        return False
    usable = np.ones(shape, dtype=bool) if existing_mask is None else ~np.asarray(existing_mask, dtype=bool)
    if not usable.any():
        return False
    for across, along, axis in ((rows, columns, 0), (columns, rows, 1)):
        lines = np.flatnonzero(usable.any(axis=1 - axis))
        length = np.ptp(along)
        if length <= 4 * width:
            continue
        for reach in (width, 2 * width):
            band = min(reach, lines.size // 16)
            in_band = across.max() < lines[0] + band or across.min() > lines[-1] - band
            if in_band and (reach == width or abs(np.polyfit(along, across, 1)[0]) * length < _PARALLEL_DRIFT):
                return True
    return False


# Two geometries cover a trail equally well when the numbers of their rows differ by less than this factor.
_SAME_ROWS = 0.9


def _refine_trail_mask(data_sub, bkg_rms_map, candidate, mask_cfg, existing_mask=None, detect_img=None):
    """Refine a Hough candidate by fitting a trail-aligned strip mask.

    ``detect_img`` is ``_significance_image`` of the first two arguments and
    ``existing_mask``; a caller with many candidates builds it once.
    """
    if detect_img is None:
        detect_img = _significance_image(data_sub, bkg_rms_map, existing_mask)

    strip_length = mask_cfg["strip_length"]
    strip_width = mask_cfg["strip_width"]
    profile_sigma = mask_cfg["profile_sigma_threshold"]
    interpolation_order = mask_cfg["rotation_interpolation_order"]
    padding = mask_cfg["padding"]
    profile_percentile = mask_cfg["profile_percentile"]
    min_mask_pixels = mask_cfg["min_mask_pixels"]
    min_row_hits = mask_cfg["min_row_hits"]
    min_row_hit_fraction = mask_cfg["min_row_hit_fraction"]
    min_col_hit_fraction = mask_cfg["min_col_hit_fraction"]
    max_support_width = mask_cfg["max_support_width"]
    is_hough = candidate["source"] == "houghpeaks"
    # Only the full-span Hough-peak candidate has independent line evidence
    # strong enough to bridge intermittent support. Contour candidates can
    # follow curved star/galaxy structure; extending those across gaps creates
    # long false-positive trails.
    max_row_gap = mask_cfg["max_row_gap"] if is_hough else 0
    min_row_run = mask_cfg["min_row_run"] if max_row_gap > 0 else 0

    def _support(centered, inside, bg_std):
        """Padded support columns, their core width, row hits and observed rows of one sampled strip.

        The support is every column above the noise cut, so it widens with the
        brightness of the trail. The core stops at half the profile's peak: it is
        what says whether the feature is narrow, and the same for a faint trail
        and a bright one.
        """
        profile = nan_reduce(partial(np.nanpercentile, q=profile_percentile), centered, axis=0)
        hot = inside & np.isfinite(centered) & (centered > profile_sigma * bg_std)
        col_hit = hot.mean(axis=0) if len(hot) else np.zeros(hot.shape[1])
        sup = np.isfinite(profile) & (profile > profile_sigma * bg_std)
        sup &= np.isfinite(col_hit) & (col_hit >= min_col_hit_fraction)
        sup = _largest_near_center(sup)
        if not np.any(sup):
            return sup, 0, np.zeros(centered.shape[0], dtype=bool), None
        core = sup & (profile >= 0.5 * np.max(profile[sup]))
        if padding > 0:
            sup, core = (ndi.binary_dilation(cols, structure=np.ones(2 * padding + 1)) for cols in (sup, core))
        width = int(np.count_nonzero(core))
        hits = np.any(hot & sup[np.newaxis, :], axis=1)
        hits = ndi.binary_closing(hits, structure=np.ones(2 * padding + 1, dtype=bool))
        lit = _rows_with_flux(centered[:, sup] / bg_std)
        if not is_hough:
            return sup, width, _largest_contiguous_run(hits & lit), None
        # A row mostly under the existing mask is no evidence that the trail stops.
        observed = 2 * np.count_nonzero(np.isfinite(centered[:, sup]), axis=1) >= np.count_nonzero(sup)
        rows = _largest_contiguous_run(lit, max_gap=max_row_gap, min_run_length=min_row_run, valid=observed)
        # The window reaches past the ends of the trail; its last hit does not.
        ends = np.flatnonzero(rows & hits)
        if not ends.size:
            return sup, width, np.zeros_like(rows), observed
        rows |= lit & ~observed
        rows[: ends[0]] = False
        rows[ends[-1] + 1 :] = False
        return sup, width, rows, observed

    def _support_count(centered, inside, bg_std):
        # Padded core width and number of rows of one sampled geometry.
        # A narrower refit is useful only if it still supports a coherent trail.
        # Otherwise a short noise fragment can replace and erase a valid line.
        _sup, width, hits, _observed = _support(centered, inside, bg_std)
        n_rows = int(np.count_nonzero(hits))
        if n_rows < min_row_hits or np.mean(hits) < min_row_hit_fraction:
            return 0, 0
        return width, n_rows

    def _better(new, current):
        # Empty support (no detection) never wins: prefer any detection, then
        # the one that covers more of the trail, then the narrowest one.
        (w_new, n_new), (w_cur, n_cur) = new, current
        if not w_new or not w_cur:
            return w_new > 0
        if max(w_new, w_cur) <= max_support_width and min(n_new, n_cur) < _SAME_ROWS * max(n_new, n_cur):
            return n_new > n_cur
        return w_new < w_cur

    endpoints = candidate["clipped_endpoints"]
    strip = centered = inside = bg_std = None
    for _pass in range(2):
        strip = _sample_trail_strip(detect_img, endpoints, strip_length, strip_width, interpolation_order)
        if strip is None:
            return _rejected(data_sub.shape, "strip_none")
        sampled = strip["sampled"]
        inside = strip["inside"]
        width_axis = np.arange(sampled.shape[1], dtype=np.float32)
        center_col = 0.5 * (sampled.shape[1] - 1)
        sideband = np.abs(width_axis - center_col) >= max(3.0, 0.25 * sampled.shape[1])
        background = _strip_background(sampled, sideband)
        if background is None:
            return _rejected(data_sub.shape, "bg_starved")
        background_pixels, bg_med, bg_std, row_bg = background
        # Check for asymmetric step discontinuity (e.g. amplifier boundary) across the strip
        left_band = sampled[:, : max(1, int(0.25 * sampled.shape[1]))]
        right_band = sampled[:, max(1, int(0.75 * sampled.shape[1])) :]
        left_finite = left_band[np.isfinite(left_band)]
        right_finite = right_band[np.isfinite(right_band)]
        left_med = np.median(left_finite) if left_finite.size > 0 else np.nan
        right_med = np.median(right_finite) if right_finite.size > 0 else np.nan
        if np.isfinite(left_med) and np.isfinite(right_med):
            step_diff = abs(left_med - right_med)
            if step_diff > 3.5 * bg_std:
                return _rejected(data_sub.shape, "step_discontinuity")
        centered = sampled - row_bg[:, np.newaxis]
        if _pass == 0:
            support0 = _support_count(centered, inside, bg_std)
            bundle0 = (strip, sampled, inside, bg_med, bg_std, row_bg, centered)
            refit = _refit_endpoints_from_strip(strip, centered, bg_std)
            if refit is None:
                break
            endpoints = refit
        else:
            support1 = _support_count(centered, inside, bg_std)
            best = support1
            if _better(support0, support1):
                best = support0
                strip, sampled, inside, bg_med, bg_std, row_bg, centered = bundle0
            # Near-miss fan: sub-degree grid errors still drift a 2000px strip
            # ~10px wide. Rotate the original endpoints around their midpoint
            # and keep the narrowest support. Bounded to near-misses only.
            fan_slack = mask_cfg["angle_fan_slack"]
            if (best[0] == 0 and is_hough) or (max_support_width < best[0] <= max_support_width + fan_slack):
                (fx0, fy0), (fx1, fy1) = candidate["clipped_endpoints"]
                fmx, fmy = 0.5 * (fx0 + fx1), 0.5 * (fy0 + fy1)
                flen = max(np.hypot(fx1 - fx0, fy1 - fy0), 1.0)
                fnx, fny = -(fy1 - fy0) / flen, (fx1 - fx0) / flen
                fan_geoms = []
                for d_ang in (0.25, -0.25, 0.5, -0.5, 1.0, -1.0):
                    ca = np.cos(np.radians(d_ang))
                    sa = np.sin(np.radians(d_ang))
                    rot = []
                    for qx, qy in ((fx0, fy0), (fx1, fy1)):
                        dx, dy = qx - fmx, qy - fmy
                        rot.append((fmx + dx * ca - dy * sa, fmy + dx * sa + dy * ca))
                    fan_geoms.append((rot[0], rot[1]))
                # Lateral offsets catch rho-blended peaks whose line runs
                # parallel to the trail but outside the strip center.
                for d_off in (8.0, -8.0, 16.0, -16.0):
                    fan_geoms.append(
                        (
                            (fx0 + fnx * d_off, fy0 + fny * d_off),
                            (fx1 + fnx * d_off, fy1 + fny * d_off),
                        )
                    )
                for rot in fan_geoms:
                    fs = _sample_trail_strip(
                        detect_img, (rot[0], rot[1]), strip_length, strip_width, interpolation_order
                    )
                    if fs is None:
                        continue
                    fsmp = fs["sampled"]
                    fins = fs["inside"]
                    fan_background = _strip_background(fsmp, sideband)
                    if fan_background is None:
                        continue
                    _, fbg_med, fbg_std, frbg = fan_background
                    fcen = fsmp - frbg[:, np.newaxis]
                    support = _support_count(fcen, fins, fbg_std)
                    if _better(support, best):
                        best = support
                        strip, sampled, inside, bg_med, bg_std, row_bg, centered = (
                            fs,
                            fsmp,
                            fins,
                            fbg_med,
                            fbg_std,
                            frbg,
                            fcen,
                        )

    support_cols, support_width, row_hits, observed = _support(centered, inside, bg_std)
    if not support_width:
        return _rejected(data_sub.shape, "no_support")
    if support_width > max_support_width:
        return _rejected(data_sub.shape, "width_over_max", support_width)
    row_hit_fraction = float(np.mean(row_hits))
    if np.count_nonzero(row_hits) < min_row_hits:
        return _rejected(data_sub.shape, "few_row_hits", support_width, row_hit_fraction)
    if row_hit_fraction < min_row_hit_fraction:
        return _rejected(data_sub.shape, "low_row_hit_fraction", support_width, row_hit_fraction)

    occluded_geometry = None
    if observed is not None and existing_mask is not None and np.any(row_hits):
        # Save interior source crossings for prediction after every evidence
        # gate; occluded pixels never contribute detection support.
        yy = np.clip(np.rint(strip["y_coords"][:, support_cols]).astype(int), 0, data_sub.shape[0] - 1)
        xx = np.clip(np.rint(strip["x_coords"][:, support_cols]).astype(int), 0, data_sub.shape[1] - 1)
        known = np.isfinite(data_sub[yy, xx]) & strip["inside"][:, support_cols]
        if bkg_rms_map is not None:
            known &= rms_valid_mask(bkg_rms_map[yy, xx])
        occluded = np.all(existing_mask[yy, xx] & known, axis=1)
        ends = np.flatnonzero(row_hits)
        occluded[: ends[0]] = False
        occluded[ends[-1] + 1 :] = False
        if np.any(occluded):
            occluded_geometry = yy, xx, occluded

    ends = np.flatnonzero(row_hits)
    span = slice(ends[0], ends[-1] + 1)
    flux, known_columns = _strip_flux(centered, support_cols, span)
    if _strip_is_spike(data_sub, bkg_rms_map, strip, flux, known_columns, bg_std):
        return _rejected(data_sub.shape, "star_spike", support_width, row_hit_fraction)

    refined_strip = np.zeros(centered.shape, dtype=bool)
    refined_strip[row_hits, :] = support_cols[np.newaxis, :]
    refined_strip &= inside

    if padding > 0:
        refined_strip = ndi.binary_dilation(refined_strip, structure=np.ones((3, 2 * padding + 1), dtype=bool))

    yy, xx = _strip_pixels(strip, refined_strip)
    valid = (yy >= 0) & (yy < data_sub.shape[0]) & (xx >= 0) & (xx < data_sub.shape[1])
    yy, xx = yy[valid], xx[valid]
    if _along_an_edge(yy, xx, existing_mask, data_sub.shape, mask_cfg["edge_band"]):
        return _rejected(data_sub.shape, "chip_edge", support_width, row_hit_fraction)
    mask = np.zeros(data_sub.shape, dtype=bool)
    mask[yy, xx] = True
    mask_pixels = int(np.count_nonzero(mask))
    if mask_pixels < min_mask_pixels:
        return _rejected(data_sub.shape, "few_mask_pixels", support_width, row_hit_fraction, mask_pixels)

    # How far the line leaves the pixel row or column that it follows best.
    drift = np.min(np.abs((ends[-1] - ends[0]) * _strip_axes(strip, centered.shape)[1]))
    steady = _is_steady(flux)
    return mask, {
        "steady": steady,
        "drift": float(drift),
        "support_width": support_width,
        "row_hit_fraction": row_hit_fraction,
        "mask_pixels": mask_pixels,
        "occluded_geometry": occluded_geometry,
        "span_fraction": float((ends[-1] + 1 - ends[0]) / row_hits.size) if steady else 1.0,
    }


# Every candidate is a single line; the score was tuned with one of six
# segment slots filled.
_SEGMENT_SCORE = 1.0 / 6.0


def _score_candidate(candidate, refined_mask, refine_info, existing_mask):
    """Score a refined candidate using support, continuity, and overlap penalties."""
    if refined_mask is None or np.count_nonzero(refined_mask) == 0:
        return 0.0

    # A trail may end inside the frame, so a steady one counts over its own length.
    # A line of uneven brightness does not: it may be a piece of a spike.
    support_density = np.count_nonzero(refined_mask) / max(candidate["span"] * refine_info["span_fraction"], 1.0)
    edge_score = min(1.0, candidate["edge_touches"] / 2.0)
    width_penalty = max(0.0, (refine_info["support_width"] - 8.0) / 24.0)
    overlap_penalty = float(np.mean(existing_mask[refined_mask])) if existing_mask is not None else 0.0
    score = (
        0.45 * min(1.0, support_density / 6.0)
        + 0.35 * _SEGMENT_SCORE
        + 0.20 * edge_score
        + 0.25 * min(1.0, refine_info["row_hit_fraction"] / 0.6)
        - 0.35 * overlap_penalty
        - 0.45 * width_penalty
    )
    return float(score)


def _candidate_from_rho_theta(rho, theta_deg, shape):
    """Build a representative candidate from Radon-space coordinates."""
    theta = np.radians(theta_deg)
    normal = np.array([np.cos(theta), np.sin(theta)], dtype=np.float32)
    direction = np.array([-np.sin(theta), np.cos(theta)], dtype=np.float32)
    center = np.array([0.5 * (shape[1] - 1), 0.5 * (shape[0] - 1)], dtype=np.float32)
    anchor = center + rho * normal
    clipped = _clip_line_to_image(anchor, direction, shape)
    if clipped is None:
        return None
    (x0, y0), (x1, y1) = clipped
    return {
        "source": "houghpeaks",
        "clipped_endpoints": clipped,
        "span": float(np.hypot(x1 - x0, y1 - y0)),
        "edge_touches": len(_edges_touched(clipped, shape, _EDGE_BUFFER_DEFAULT)),
    }


def _is_new_trail(refined, refine_info, data_sub, bkg_rms_map, existing_mask, mask_cfg):
    """Whether a refined line is neither a finding of an earlier stage nor a detector defect.

    The line is judged as a whole, because the sources on it cut it into pieces: one
    between two stars may be mostly masked already. The bright artefacts are star arms,
    which are not steady, and columns and bleed, which follow the pixel grid. A steady
    line across the grid is a trail, however bright.
    """
    along_grid = refine_info["drift"] <= _GRID_DRIFT_PX
    if along_grid and refine_info["support_width"] > _GRID_SUPPORT_WIDTH:
        return False
    label = refined.astype(np.int8)
    sizes = np.bincount(label.ravel(), minlength=2)
    if _premasked(label, 1, sizes, existing_mask, mask_cfg["max_premasked_fraction"])[1]:
        return False
    if refine_info["steady"] and not along_grid:
        return True
    return not _too_bright(label, 1, data_sub, bkg_rms_map, mask_cfg["max_component_sigma"], existing_mask)[1]


def _refine_hough_peak(H, thetas, rhos, ti, ri):
    """Parabolic sub-pixel refinement of a Hough accumulator peak.

    The 1-degree theta grid alone leaves ~0.3-degree errors, which drift a
    2200px strip ~12px across and bloat support past the width gate. A local
    parabola fit recovers ~0.05-degree precision. Returns (theta_deg, rho).
    """
    orient = H.shape == (len(rhos), len(thetas))
    n_rho, n_th = (len(rhos), len(thetas)) if orient else (H.shape[1], H.shape[0])
    # Clamp the peak before indexing the grids below: the neighbour probes are
    # clamped, so an out-of-range index here would raise on a grid edge.
    ti = min(n_th - 1, max(0, ti))
    ri = min(n_rho - 1, max(0, ri))

    def _at(r, t):
        r = min(n_rho - 1, max(0, r))
        t = min(n_th - 1, max(0, t))
        return float(H[r, t] if orient else H[t, r])

    def _parabolic(vals):
        a, b, c = vals
        denom = a - 2.0 * b + c
        if abs(denom) < 1e-9:
            return 0.0
        return max(-1.0, min(1.0, 0.5 * (a - c) / denom))

    d_theta = float(np.degrees(thetas[1] - thetas[0])) if len(thetas) > 1 else 1.0
    d_rho = float(rhos[1] - rhos[0]) if len(rhos) > 1 else 1.0
    off_t = _parabolic([_at(ri, ti - 1), _at(ri, ti), _at(ri, ti + 1)])
    off_r = _parabolic([_at(ri - 1, ti), _at(ri, ti), _at(ri + 1, ti)])
    return float(np.degrees(thetas[ti])) + off_t * d_theta, float(rhos[ri]) + off_r * d_rho


def _repeats(refined, accepted_mask):
    """True when ``refined`` is a second, poorer estimate of a line already accepted.

    A candidate a degree or two off still confirms against the same trail, and
    its mask would add a sliver of sky at either end.
    """
    return 2 * np.count_nonzero(refined & accepted_mask) > np.count_nonzero(refined)


def _detect_streaks_houghpeaks(data_sub, bkg_rms_map, existing_mask, config, predictions=None):
    """Find full-span trails as accumulator peaks of a binned standard Hough.

    Probabilistic Hough segments drown in star clutter (130k segments on a
    real HDU) and cluster into full-span phantoms. A standard Hough on a 4x
    binned SNR image integrates along whole lines instead: a real trail is
    the dominant peak (846 vs 288 votes measured), found in ~2s. Peak lines
    go through the same strip confirm + score gates as every other candidate.
    Misses dashed/intermittent trails by construction (left to RANSAC).
    """
    cfg = config["houghpeak_params"]
    mask_cfg = config["mask_params"]
    if not cfg["enable"]:
        return np.zeros(data_sub.shape, dtype=bool), [], {"peaks": 0}
    bfac = cfg["bin"]
    thresh_sig = cfg["thresh_sig"]
    min_votes = cfg["min_votes"]
    max_candidates = cfg["max_candidates"]
    min_refined_mask_pixels = mask_cfg["min_mask_pixels"]
    confidence_threshold = _adjust_confidence_for_mask(cfg["confidence_threshold"], existing_mask)

    h, w = data_sub.shape
    bh, bw = h // bfac, w // bfac
    if bh < 16 or bw < 16:
        return np.zeros(data_sub.shape, dtype=bool), [], {"peaks": 0}
    binned = _bin_array(data_sub, bfac)
    if bkg_rms_map is not None:
        brms = _bin_array(bkg_rms_map, bfac)
        snr = binned / np.maximum(brms / bfac, 1e-6)
    else:
        snr = binned
    if existing_mask is not None:
        bex = existing_mask[: bh * bfac, : bw * bfac].reshape(bh, bfac, bw, bfac).any(axis=(1, 3))
        snr = np.where(bex, 0.0, snr)
    detect_img = _significance_image(data_sub, bkg_rms_map, existing_mask)
    streak_mask = np.zeros(data_sub.shape, dtype=bool)
    accepted = []
    used = []
    n_peaks_total = 0
    # Two strata: strict restores the experiment's proven normalization
    # (binned-mean / rms-mean, where an 8-sigma trail outvotes clutter 3:1);
    # nominal uses proper binned SNR for fainter trails.
    for sname, simg in (("strict", snr / bfac), ("nominal", snr)):
        binary = np.isfinite(simg) & (simg > thresh_sig)
        H, thetas, rhos = hough_line(binary)
        peaks = hough_line_peaks(H, thetas, rhos, min_distance=1, threshold=min_votes, num_peaks=2 * max_candidates)
        n_peaks_total += len(peaks[0])
        top = ", ".join(
            "(%.1f,%.0f:%d)" % (float(np.degrees(t)), float(r), int(v)) for v, t, r in list(zip(*peaks))[:5]
        )
        print(f"    [houghpeaks:{sname}] {int(binary.sum())} px, {len(peaks[0])} peaks top=[{top}]...")
        for _, theta, rho_b in zip(*peaks):
            ti = int(np.argmin(np.abs(thetas - theta)))
            ri = int(np.argmin(np.abs(rhos - rho_b)))
            theta_deg, rho_b = _refine_hough_peak(H, thetas, rhos, ti, ri)
            theta = np.radians(theta_deg)
            # Binned index rho to full-res centered rho. Binned pixel j spans
            # full pixels [jB, jB+B-1]; skimage rhos are in binned index units
            # while _candidate_from_rho_theta wants centered full-res units.
            rho = float(
                rho_b * bfac
                - ((w - 1) / 2.0 - (bfac - 1) / 2.0) * np.cos(theta)
                - ((h - 1) / 2.0 - (bfac - 1) / 2.0) * np.sin(theta)
            )
            if any(abs(theta_deg - t0) < 2.0 and abs(rho - r0) < 40.0 for r0, t0 in used):
                continue
            candidate = _candidate_from_rho_theta(rho, theta_deg, data_sub.shape)
            if candidate is None:
                continue
            refined, refine_info = _refine_trail_mask(
                data_sub, bkg_rms_map, candidate, mask_cfg, existing_mask=existing_mask, detect_img=detect_img
            )
            conf = _score_candidate(candidate, refined, refine_info, existing_mask)
            if (
                np.count_nonzero(refined) >= min_refined_mask_pixels
                and conf >= confidence_threshold
                and not _repeats(refined, streak_mask)
                and _is_new_trail(refined, refine_info, data_sub, bkg_rms_map, existing_mask, mask_cfg)
            ):
                streak_mask |= refined
                accepted.append({"theta_deg": theta_deg, "rho": rho, "confidence": conf})
                used.append((rho, theta_deg))
                if predictions is not None and refine_info["occluded_geometry"] is not None:
                    # ponytail: one boolean image per occluded candidate; use
                    # cropped masks if crowded-field memory becomes limiting.
                    predictions.append((refine_info["occluded_geometry"], refined))
    print(f"    Hough peaks accepted {len(accepted)} trail(s).")
    return streak_mask, accepted, {"peaks": n_peaks_total, "accepted_count": len(accepted)}


def _long_contours(img, level, min_span):
    """``find_contours`` of ``img`` at ``level``, without most of those that are shorter than ``min_span``.

    On a CCD the noise alone makes tens of thousands of contours, and tracing them takes most of the time of
    this stage. A contour goes around one group of pixels above the level, or around a hole in it, so the
    groups with a smaller bounding box are taken out first.
    """
    labeled = label(img.astype(np.float64) > level, connectivity=2)
    boxes = ndi.find_objects(labeled)
    # A contour lies less than one pixel outside its group.
    sides = np.array([(rows.stop - rows.start, cols.stop - cols.start) for rows, cols in boxes]).reshape(-1, 2) + 1
    short = np.concatenate(([False], np.hypot(*sides.T) < min_span))
    if np.count_nonzero(short) == len(boxes):
        return []
    return find_contours(np.where(short[labeled], 0.0, img), level, fully_connected="high")


def _contour_candidates(data_sub, existing_mask, bkg_rms_map, config):
    """Propose trail candidates from contour morphology (ASTRiDE pattern).

    Connected-component borders above threshold, gated on circularity, area
    and radius deviation, with PCA angle + extreme-point span. Catches long
    bright trails the Hough stages splinter or miss, at ~3s/HDU. Survivors
    go through the same strip confirm + score gates as every candidate.
    """
    cfg = config["contour_params"]
    thresh_sig = cfg["thresh_sig"]
    min_span = cfg["min_span"]
    shape_cut = cfg["shape_cut"]
    area_cut = cfg["area_cut"]
    radius_dev_cut = cfg["radius_dev_cut"]
    img = np.clip(data_sub, 0.0, None).astype(np.float32)
    if existing_mask is not None:
        img = np.where(existing_mask, 0.0, img)
    if bkg_rms_map is not None:
        # Detection threshold: the contour level is set from the median of the
        # *measured* RMS values, so sentinel pixels are excluded rather than
        # counted into the scale (which ``np.nanmedian`` would not do -- it
        # ignores NaN but not ``inf``).
        scale = robust_rms(bkg_rms_map, default=1.0)
    else:
        scale = 1.0
    if not np.isfinite(scale) or scale <= 0:
        return []
    contours = _long_contours(img, thresh_sig * scale, min_span)
    h, w = data_sub.shape
    out = []
    for contour in contours:
        y, x = contour[:, 0], contour[:, 1]
        if len(x) < 10:
            continue
        # Shape factor 4*pi*A/P^2 via poly area/perimeter on the path.
        peri = float(np.sum(np.hypot(np.diff(x), np.diff(y)))) + float(np.hypot(x[0] - x[-1], y[0] - y[-1]))
        if peri <= 0:
            continue
        area = 0.5 * abs(float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])))
        if area < area_cut:
            continue
        shape = 4.0 * np.pi * area / (peri * peri)
        if shape > shape_cut:
            continue
        cx, cy = float(np.mean(x)), float(np.mean(y))
        dist = np.hypot(x - cx, y - cy)
        rad = float(np.median(dist))
        if rad <= 0 or float(np.std(dist)) / rad < radius_dev_cut:
            continue
        # PCA angle + extreme span.
        xc, yc = x - cx, y - cy
        theta = 0.5 * np.arctan2(2.0 * float(np.sum(xc * yc)), float(np.sum(xc * xc) - np.sum(yc * yc)))
        direction = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        proj = np.column_stack([xc, yc]) @ direction
        span = float(proj.max() - proj.min())
        if span < min_span:
            continue
        p0 = (cx + proj.min() * direction[0], cy + proj.min() * direction[1])
        p1 = (cx + proj.max() * direction[0], cy + proj.max() * direction[1])
        clipped = _clip_line_to_image(
            np.array([(p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0]), direction, data_sub.shape
        )
        if clipped is None:
            continue
        (ex0, ey0), (ex1, ey1) = clipped
        out.append(
            {
                "source": "contours",
                "angle_deg": float(_normalize_angle_deg(np.degrees(theta))),
                "clipped_endpoints": ((float(ex0), float(ey0)), (float(ex1), float(ey1))),
                "span": float(np.hypot(ex1 - ex0, ey1 - ey0)),
                "edge_touches": len(_edges_touched(clipped, data_sub.shape, _EDGE_BUFFER_DEFAULT)),
            }
        )
    return out


def _detect_streaks_contours(data_sub, bkg_rms_map, existing_mask, config, accepted_mask=None):
    """Confirm contour-morphology candidates with the strip profiler.

    ``accepted_mask`` holds the trails the Hough stage already accepted.
    """
    cfg = config["contour_params"]
    mask_cfg = config["mask_params"]
    if not cfg["enable"]:
        return np.zeros(data_sub.shape, dtype=bool), [], {"candidates": 0}
    min_refined_mask_pixels = mask_cfg["min_mask_pixels"]
    confidence_threshold = _adjust_confidence_for_mask(cfg["confidence_threshold"], existing_mask)
    print("--> Contour-morphology candidate search...")
    candidates = _contour_candidates(data_sub, existing_mask, bkg_rms_map, config)
    print(f"    Contour stage proposed {len(candidates)} candidate(s).")
    detect_img = _significance_image(data_sub, bkg_rms_map, existing_mask) if candidates else None
    streak_mask = np.zeros(data_sub.shape, dtype=bool)
    known = np.zeros(data_sub.shape, dtype=bool) if accepted_mask is None else accepted_mask.copy()
    accepted = []
    for candidate in candidates:
        refined, refine_info = _refine_trail_mask(
            data_sub, bkg_rms_map, candidate, mask_cfg, existing_mask=existing_mask, detect_img=detect_img
        )
        conf = _score_candidate(candidate, refined, refine_info, existing_mask)
        if (
            np.count_nonzero(refined) >= min_refined_mask_pixels
            and conf >= confidence_threshold
            and not _repeats(refined, known)
            and _is_new_trail(refined, refine_info, data_sub, bkg_rms_map, existing_mask, mask_cfg)
        ):
            streak_mask |= refined
            known |= refined
            accepted.append({"angle_deg": candidate["angle_deg"], "confidence": conf})
    print(f"    Contour stage accepted {len(accepted)} trail(s).")
    return streak_mask, accepted, {"candidates": len(candidates), "accepted_count": len(accepted)}


def _ransac_line(points, threshold, trials):
    """Boolean inliers of the best line through two of the integer ``points``, or ``None``.

    The draws and the choice (most inliers, then least scatter) are those of
    ``skimage.measure.ransac``. The distances are compared as exact integer cross
    products, so the choice does not depend on the platform's rounding, and in the
    narrowest type that holds them, which takes a crowded CCD from a minute to a second.
    """
    if trials < 1:
        return None
    # ``Generator.choice(len(points), 2, replace=False)`` for every trial, in one call: two draws, the
    # second of which stands for the last point where it repeats the first, and one for their order.
    last = len(points) - 1
    draws = np.random.default_rng(0).integers(0, np.tile([last - 1, last, 1], trials), endpoint=True)
    first, second, keep_order = draws.reshape(-1, 3).T
    second = np.where(second == first, last, second)
    first, second = np.where(keep_order, (first, second), (second, first))

    points = points - points.min(axis=0)
    height, width = (int(size) + 1 for size in points.max(axis=0))
    start = points[first]
    step = points[second] - start
    offset = step[:, 0] * start[:, 1] - step[:, 1] * start[:, 0]
    limit = threshold * np.hypot(step[:, 0], step[:, 1])

    # ``abs(cross) < limit`` for integers is ``cross + most <= 2 * most``, read as unsigned.
    most = np.minimum(np.ceil(limit) - 1, 2 * height * width).astype(np.int64)
    signed, unsigned = (np.int32, np.uint32) if height * width < 2**28 else (np.int64, np.uint64)
    y, x = points.T.astype(signed)
    by_x, by_y = step.T.astype(signed)
    shift = (most - offset).astype(signed)
    double = (2 * most).astype(unsigned)
    cross, other, near = np.empty_like(x), np.empty_like(x), np.empty(x.shape, dtype=bool)
    counts = np.empty(trials, dtype=np.intp)
    for k in range(trials):
        np.multiply(x, by_x[k], out=cross)
        np.multiply(y, by_y[k], out=other)
        cross -= other
        cross += shift[k]
        np.less_equal(cross.view(unsigned), double[k], out=near)
        counts[k] = np.count_nonzero(near)

    def distances(k):
        return (points[:, 1] * step[k, 0] - points[:, 0] * step[k, 1] - offset[k]).astype(np.float64)

    best = np.flatnonzero(counts == counts.max())
    if best.size > 1:
        scatter = [np.sum(distances(k) ** 2) / np.sum(step[k] ** 2) for k in best]
        best = best[[int(np.argmin(scatter))]]
    return np.abs(distances(best[0])) < limit[best[0]]


def _near_line_through(points, members, threshold):
    """Which ``points`` lie within ``threshold`` of the least-squares line through ``members``."""
    origin = members.mean(axis=0)
    _values, vectors = np.linalg.eigh(np.cov((members - origin).T))
    return np.abs((points - origin) @ vectors[:, 0]) <= threshold


def _denser_than_its_flanks(candidates, p0, p1, threshold):
    """Whether candidates line four times as much of a line as of a band of its width on either side.

    Any line through the halo of a bright star is dense, and so are its flanks
    (one of them, if the existing mask covers the other). What counts is the length
    they cover, so that a star beside a trail does not outweigh it.
    """
    length = np.hypot(*(p1 - p0))
    along = (p1 - p0) / length
    offset = candidates - p0
    position = offset @ along
    across = offset @ np.array([-along[1], along[0]])
    within = (position >= 0) & (position <= length)
    left, line, right = (
        np.unique(np.rint(position[within & (np.abs(across - at) <= threshold)])).size
        for at in (-_FLANK_OFFSET_PX, 0.0, _FLANK_OFFSET_PX)
    )
    return line >= 4 * max(left, right)


def _line_is_spike(data_sub, bkg_rms_map, detect_img, p0, p1, mask_cfg):
    """``_fades_from_a_star`` for the central three pixels of the line from ``p0`` to ``p1`` (y, x)."""
    strip = _sample_trail_strip(
        detect_img,
        ((float(p0[1]), float(p0[0])), (float(p1[1]), float(p1[0]))),
        mask_cfg["strip_length"],
        mask_cfg["strip_width"],
        mask_cfg["rotation_interpolation_order"],
    )
    if strip is None:
        return False
    sampled = strip["sampled"]
    columns = np.abs(np.arange(sampled.shape[1]) - 0.5 * (sampled.shape[1] - 1))
    background = _strip_background(sampled, columns >= 0.25 * sampled.shape[1])
    if background is None:
        return False
    _pixels, _level, noise, row_level = background
    flux, known = _strip_flux(sampled - row_level[:, None], columns <= 1.5)
    return _strip_is_spike(data_sub, bkg_rms_map, strip, flux, known, noise, dashed=True)


def _detect_trails_sparse_ransac(data_sub, bkg_rms_map, existing_mask, config):
    """Detect intermittent trails using iterative RANSAC on residual candidate points."""
    cfg = config["sparse_ransac_params"]
    detect_thresh_sig = cfg["detect_thresh_sig"]
    residual_threshold = cfg["residual_threshold"]
    min_inliers = cfg["min_inliers"]
    min_length = cfg["min_length"]
    min_line_density = cfg["min_line_density"]
    max_trials = cfg["max_trials"]
    max_trails = cfg["max_trails"]
    # Cost bounds for crowded fields. Both are inert on the fields this stage was
    # tuned on (2.3-4.6k candidates, tens of rejected models per HDU) and bind
    # only where the loop is unbounded otherwise. Measured 2026-10-14 on
    # non-sidereal MegaCam frames: a 6-sigma residual set of 154-236k pixels per
    # HDU, where the RANSAC cost per pass grows linearly with the candidate count
    # and the number of rejected models is bounded only by candidates/min_inliers
    # (~6,800 passes at ~3.5 s each on one core). The same HDU over the same
    # exposure took 24 passes locally and 230+ on a pod -- the cascade length is
    # chaotic, so it is bounded here rather than hoped for.
    max_candidates = cfg["max_candidates"]
    max_rejected = cfg["max_rejected"]

    if bkg_rms_map is not None:
        # Detection threshold: no measurable RMS means no detectable excess, so
        # unknown pixels get an infinite threshold (never detect).
        thresh = detect_thresh_sig * rms_or_robust(bkg_rms_map, fallback=np.inf)
    else:
        thresh = detect_thresh_sig * mad_std(data_sub, ignore_nan=True)

    residual_mask = (data_sub > thresh) & np.isfinite(data_sub)
    if existing_mask is not None:
        residual_mask &= ~existing_mask

    trail_mask = np.zeros(data_sub.shape, dtype=bool)
    trail_idx = 0
    rejected = 0
    # ponytail: each rejected model consumes at least min_inliers pixels;
    # without the bounds below a crowded field drains that budget one 1000-trial
    # fit at a time.
    coords = candidates = np.argwhere(residual_mask)
    detect_img = _significance_image(data_sub, bkg_rms_map, existing_mask)
    while trail_idx < max_trails:
        coords = coords[residual_mask[coords[:, 0], coords[:, 1]]]
        if len(coords) < min_inliers:
            break

        fit_coords = coords
        if max_candidates > 0 and len(coords) > max_candidates:
            # A uniform stride over the row-major candidate list: deterministic,
            # spatially even, and cheap. The model is re-scored against every
            # candidate below, so the cap cannot hide an inlier -- it bounds what
            # RANSAC is asked to search, not what a model is allowed to explain.
            stride = np.linspace(0, len(coords) - 1, max_candidates).astype(np.intp)
            fit_coords = coords[stride]
        print(f"--> Using sparse RANSAC trail detection ({len(coords)} candidate points, {len(fit_coords)} fitted)")
        inliers = _ransac_line(fit_coords, residual_threshold, max_trials)
        if inliers is None or np.count_nonzero(inliers) < min_inliers:
            break
        if len(fit_coords) != len(coords):
            inliers = _near_line_through(coords, fit_coords[inliers], residual_threshold)
            if np.count_nonzero(inliers) < min_inliers:
                break

        inlier_coords = coords[inliers]
        diffs = inlier_coords.max(axis=0) - inlier_coords.min(axis=0)
        sort_dim = int(np.argmax(diffs))
        p0 = inlier_coords[np.argmin(inlier_coords[:, sort_dim])]
        p1 = inlier_coords[np.argmax(inlier_coords[:, sort_dim])]
        length = np.hypot(*(p1 - p0))
        density = np.count_nonzero(inliers) / max(length, 1.0)
        if (
            length < min_length
            or density < min_line_density
            or _along_an_edge(*inlier_coords.T, existing_mask, data_sub.shape, config["mask_params"]["edge_band"])
            or not _denser_than_its_flanks(candidates, p0, p1, residual_threshold)
            or _line_is_spike(data_sub, bkg_rms_map, detect_img, p0, p1, config["mask_params"])
        ):
            residual_mask[inlier_coords[:, 0], inlier_coords[:, 1]] = False
            rejected += 1
            if max_rejected > 0 and rejected >= max_rejected:
                print(
                    f"    Sparse RANSAC stopped after {rejected} rejected models "
                    f"({len(coords)} candidates left): crowded field, bounded"
                )
                break
            continue

        rr, cc = line(int(p0[0]), int(p0[1]), int(p1[0]), int(p1[1]))
        current = np.zeros_like(trail_mask)
        current[rr, cc] = True
        dilation_r = cfg["dilation_radius"]
        current = dilation(current, footprint=disk(dilation_r)) if dilation_r > 0 else current
        trail_mask |= current
        residual_mask[inlier_coords[:, 0], inlier_coords[:, 1]] = False
        residual_mask &= ~current
        trail_idx += 1
        print(
            f"    Sparse RANSAC found trail {trail_idx}: length={length:.1f} px, "
            f"inliers={np.count_nonzero(inliers)}, density={density:.3f}"
        )

    return trail_mask


def _label_components(mask):
    """Connected components of a boolean mask plus their sizes, or ``None`` if empty."""
    labeled, n_components = label(np.asarray(mask, dtype=bool), connectivity=2, return_num=True)
    if n_components == 0:
        return None
    sizes = np.bincount(labeled.ravel(), minlength=n_components + 1)
    return labeled, n_components, sizes


def _too_bright(labeled, n_components, data_sub, bkg_rms_map, max_sigma, existing_mask):
    """Per-component flag: the p90 of ``data_sub / rms`` exceeds ``max_sigma``.

    Measured on real MegaCam amps, as a multiple of the local background RMS:

    | feature | p90 of the component |
    |---|---|
    | unconfirmed linear feature (996195p HDU 35/36) | 3.0 / 3.2 sigma |
    | bright star arm (1013721p HDU 33) | 155 sigma |
    | near-saturated column group (1013719p/1013720p HDU 5) | 1138 / 1345 sigma |

    The last case is a group of columns at 97-99.5% of the ``SATURATE`` level. The
    saturation stage tests against the keyword itself, so it misses them by a
    hair, and ``bad.py`` works from the flat, where those columns are ordinary.
    Nothing upstream owns them, and a feature over 1000 sigma above the sky is not
    a trail.

    This is a stopgap for a threshold that arguably belongs in the saturation
    stage; it lives here because it cannot mask a real trail, and because a
    satellite trail in a 560 s exposure has no headroom to spare. 6x margin
    above the two trails measured so far, 7x below the brightest false positive.
    A component with nothing measurable is never flagged.
    """
    flagged = np.zeros(n_components + 1, dtype=bool)
    if max_sigma is None or bkg_rms_map is None:
        return flagged
    pixels = np.flatnonzero(labeled)
    labels = labeled.ravel()[pixels]
    values = data_sub.ravel()[pixels].astype(np.float64)
    noise = bkg_rms_map.ravel()[pixels].astype(np.float64)
    good = np.isfinite(values) & np.isfinite(noise) & (noise > 0)
    if existing_mask is not None:
        good &= ~existing_mask.ravel()[pixels]
    labels, ratio = labels[good], values[good] / noise[good]
    order = np.argsort(labels, kind="stable")
    labels, ratio = labels[order], ratio[order]
    starts = np.flatnonzero(np.r_[True, labels[1:] != labels[:-1]]) if labels.size else labels
    for index, group in zip(labels[starts], np.split(ratio, starts[1:])):
        flagged[index] = float(np.percentile(group, 90)) > float(max_sigma)
    return flagged


def _premasked(labeled, n_components, sizes, existing_mask, max_fraction):
    """Per-component flag: more than ``max_fraction`` of it lies in the upstream mask.

    A component the upstream stages already flagged is not a new finding, and on
    real MegaCam amps the dominant false positive is a saturated star's bleed:
    45% of such a component's pixels are already masked, against 2% for a real
    satellite trail. Both the product (median ``data_sub`` 1675 e- vs 45 e-,
    i.e. 11x the sky) and the geometry (a hairline with a 1-row step where the
    bleed wing changes intensity, versus a constant-width band) separate the two
    classes, but the pre-masked fraction is free -- both masks are already in
    hand here -- and separates them by a factor of 22.
    """
    if existing_mask is None or max_fraction is None or max_fraction >= 1.0:
        return np.zeros(n_components + 1, dtype=bool)
    overlap = np.bincount(labeled.ravel(), weights=existing_mask.ravel().astype(np.float64), minlength=n_components + 1)
    return overlap / np.maximum(sizes, 1) > float(max_fraction)


def _component_geometry(labeled, n_components):
    """Per-component area, orientation, length and elongation, without a Python loop.

    One statistic serves both sides of the star-trail-family comparison -- the
    family's length and a candidate component's length -- so the estimator's own
    bias cancels in the ratio the veto compares. ``length`` is
    ``sqrt(12 * variance)`` along the major axis: the exact span of a uniform bar,
    and a stable proxy for a trail. Only the non-zero pixels are touched, because
    both callers hand it a sparse mask rather than a rectangular block, and
    reconstructing coordinates for every pixel of a MegaCam HDU would cost more
    memory than the rest of the stage.
    """
    names = ("size", "x", "y", "angle_deg", "length_px", "elongation")
    if n_components <= 0:
        return {name: np.zeros(1, dtype=np.float64) for name in names}
    labeled = np.asarray(labeled)
    flat = labeled.ravel()
    positions = np.flatnonzero(flat)
    labels_nz = flat[positions]
    width = labeled.shape[1]
    x = (positions % width).astype(np.float64)
    y = (positions // width).astype(np.float64)
    length_index = n_components + 1
    counts = np.bincount(labels_nz, minlength=length_index).astype(np.float64)
    sums = {
        "x": np.bincount(labels_nz, weights=x, minlength=length_index),
        "y": np.bincount(labels_nz, weights=y, minlength=length_index),
    }
    # One product at a time: a coordinate pair squared for every masked pixel is
    # the whole memory argument for doing this off the non-zero pixels, and an
    # eager tuple of all three products would spend it again.
    for name, first, second in (("xx", x, x), ("yy", y, y), ("xy", x, y)):
        product = first * second
        sums[name] = np.bincount(labels_nz, weights=product, minlength=length_index)
        del product
    safe = np.maximum(counts, 1.0)
    mean_x = sums["x"] / safe
    mean_y = sums["y"] / safe
    var_x = np.maximum(sums["xx"] / safe - mean_x * mean_x, 0.0)
    var_y = np.maximum(sums["yy"] / safe - mean_y * mean_y, 0.0)
    cov_xy = sums["xy"] / safe - mean_x * mean_y
    trace = var_x + var_y
    determinant = var_x * var_y - cov_xy * cov_xy
    discriminant = np.sqrt(np.maximum(0.25 * trace * trace - determinant, 0.0))
    major = 0.5 * trace + discriminant
    minor = np.maximum(0.5 * trace - discriminant, 0.0)
    return {
        "size": counts,
        "x": mean_x,
        "y": mean_y,
        "angle_deg": _normalize_angle_deg(0.5 * np.degrees(np.arctan2(2.0 * cov_xy, var_x - var_y))),
        "length_px": np.sqrt(np.maximum(12.0 * major, 0.0)),
        "elongation": np.sqrt(major / np.maximum(minor, 1e-12)),
    }


def _angular_distance_deg(angle_deg, reference_deg):
    """Signed difference between two angles in the [0, 180) degree range."""
    reference = np.asarray(reference_deg, dtype=np.float64)
    return (np.asarray(angle_deg, dtype=np.float64) - reference + 90.0) % 180.0 - 90.0


def _circular_median_and_spread_deg(angles_deg):
    """Robust centre and MAD of angles that live on a half-circle.

    Angles here are orientations, not directions: 179 and 1 degrees are two
    degrees apart. Doubling them turns the problem back into the ordinary circle,
    where the mean direction of the doubled angles locates the mode, and one
    median pass about it resists the minority of cosmic rays, bleed and galaxies
    that share no orientation with the field's trails.
    """
    angles = np.asarray(angles_deg, dtype=np.float64)
    doubled = np.radians(2.0 * angles)
    centre = 0.5 * np.degrees(np.arctan2(float(np.mean(np.sin(doubled))), float(np.mean(np.cos(doubled)))))
    centre = float(_normalize_angle_deg(centre))
    centre = float(_normalize_angle_deg(centre + float(np.median(_angular_distance_deg(angles, centre)))))
    residual = np.abs(_angular_distance_deg(angles, centre))
    return centre, 1.4826 * float(np.median(residual))


def _dominant_angle_mode(angles_deg, min_sources, window_deg=10.0):
    """The densest orientation window and the members inside it, or ``None``.

    A frame-wide MAD is not the right test: on a 1024-crop of ``1851960`` HDU 17
    the field's 26 trailing sources and six injected trails at other angles put
    the spread over 10 degrees and the whole family disappeared -- failing open,
    and failing exactly when a satellite is present. Taking the densest window of
    orientations instead keeps the family while the foreign trails stay outside
    it, and it is what keeps a sidereal frame inert: cosmic rays, bleed and
    galaxies scatter over every orientation, so no narrow window holds
    ``min_sources`` of them. The window is wide enough for the field itself --
    ``1851960`` HDU 17's own trails span 30-45 degrees -- while a satellite at
    another angle sits well outside it.
    """
    angles = np.asarray(angles_deg, dtype=np.float64)
    if angles.size < int(min_sources):
        return None
    # Overlapping windows, half a window apart. Non-overlapping bins split a
    # family that straddles a bin edge -- measured on the fixture, 12 members in
    # one 5-degree bin and 9 in the next, which read as no family at all.
    half_window = 0.5 * float(window_deg)
    step = max(half_window, 1.0)
    centres = np.arange(0.0, 180.0, step) + 0.5 * step
    inside = np.abs(_angular_distance_deg(angles[:, None], centres[None, :])) <= half_window
    counts = np.count_nonzero(inside, axis=0)
    best = int(np.argmax(counts))
    if counts[best] < int(min_sources):
        return None
    return angles[inside[:, best]]


def _axis_aligned_band(length_px, angle_deg, shape, span_fraction=0.75):
    """True for a component that spans an axis at a fixed narrow width.

    A detector band runs the whole span of one axis at 0 or 90 degrees, which no
    sky feature does, and it would otherwise enter a frame's star-trail family as
    one more elongated source -- on the flat-less path, where the bands reach the
    stage at all.
    """
    height, width = shape
    along_rows = np.abs(_angular_distance_deg(angle_deg, 0.0)) <= 5.0
    along_columns = np.abs(_angular_distance_deg(angle_deg, 90.0)) <= 5.0
    return (along_rows & (length_px >= span_fraction * width)) | (along_columns & (length_px >= span_fraction * height))


# Wider than a trail and its drift across a CCD at the family's angular precision.
_FAMILY_LINE_WIDTH_PX = 12.0


def frame_trail_family(data_sub, bkg_rms_map, existing_mask=None, config=None):
    """The frame's own star-trail angle, length and population, or ``None``.

    On a non-sidereal frame every star is trailed, so the frame carries a family
    of elongated sources that share one orientation: measured on ``1851960`` HDU
    17, 134 sources at 30-45 degrees (mean 40.2, median 55 px). A sidereal frame
    has round PSFs, and its elongated population is cosmic rays, saturated-star
    bleed and galaxies at every orientation, so both the population floor and the
    spread test below are what keep this estimator inert there -- a veto built on
    it cannot reach a sidereal result it was not measured on.

    The returned length is the median of the family's own members, which is the
    length scale a satellite trail has to be compared against: the telescope sets
    the star-trail length, a satellite's own angular rate sets its own.
    """
    cfg = section_config("streak_masking", {"star_trail_veto": config or {}})["star_trail_veto"]
    thresh_sig = cfg["thresh_sig"]
    min_sources = cfg["min_sources"]
    max_spread_deg = cfg["max_angle_spread_deg"]
    min_elongation = cfg["min_elongation"]
    min_length_px = cfg["min_length"]
    if data_sub is None:
        return None
    values = np.clip(np.asarray(data_sub, dtype=np.float64), 0.0, None)
    if existing_mask is not None:
        values = np.where(existing_mask, 0.0, values)
    scale = robust_rms(bkg_rms_map, default=1.0) if bkg_rms_map is not None else 1.0
    if not np.isfinite(scale) or scale <= 0:
        return None
    binary = np.isfinite(values) & (values > thresh_sig * scale)
    if int(np.count_nonzero(binary)) < 4 * min_sources:
        return None
    components = _label_components(binary)
    if components is None:
        return None
    labeled, n_components, _sizes = components
    geometry = _component_geometry(labeled, n_components)
    member = (
        (geometry["size"] >= 8.0)
        & (geometry["elongation"] >= min_elongation)
        & (geometry["length_px"] >= min_length_px)
        & ~_axis_aligned_band(geometry["length_px"], geometry["angle_deg"], binary.shape)
    )
    member[0] = False
    population = int(np.count_nonzero(member))
    if population < min_sources:
        return None
    mode_window_deg = cfg["mode_window_deg"]
    mode_angles = _dominant_angle_mode(geometry["angle_deg"][member], min_sources, mode_window_deg)
    if mode_angles is None:
        return None
    angle, spread = _circular_median_and_spread_deg(mode_angles)
    if spread > max_spread_deg:
        return None
    within = np.abs(_angular_distance_deg(geometry["angle_deg"][member], angle)) <= max(3.0 * spread, mode_window_deg)
    # A satellite trail that breaks into pieces supplies any number of elongated
    # sources at one angle, all on one line, and would be vetoed as its own
    # family. Trailed stars lie on as many lines as there are stars.
    theta = np.radians(angle)
    offsets = (geometry["y"] * np.cos(theta) - geometry["x"] * np.sin(theta))[member][within]
    if np.unique(np.floor(offsets / _FAMILY_LINE_WIDTH_PX)).size < min_sources:
        return None
    length = float(np.median(geometry["length_px"][member][within]))
    if not np.isfinite(length) or length <= 0:
        return None
    return {
        "angle_deg": round(float(angle), 2),
        "angle_spread_deg": round(float(spread), 2),
        "length_px": round(length, 2),
        "count": int(np.count_nonzero(within)),
        "population": population,
        "mode_window_deg": mode_window_deg,
        "thresh_sig": thresh_sig,
    }


def _star_trail_family_members(labeled, n_components, family, cfg):
    """Per-component flag: a chain of the field's own star trails, not a trail with its own rate.

    The campaign's dominant diagonal false positive is not a satellite. On
    ``1851960`` HDU 17 the flagged component runs 931 px at 40.2 degrees while the
    field's own star trails are 55 px, and its pixels are at sky level with four
    bright heads along it: two or more star trails that happen to be near
    collinear are enough for the RANSAC pass to draw a line between the segment
    endpoints. Two conditions, both measured on the frame in hand: orientation
    within ``angle_tol_deg`` of the *frame's own* trail angle, and a span no
    longer than ``length_factor`` times the family's median length.

    The length condition is the one that matters. An angle-only test would veto a
    satellite that happens to be parallel to the field's motion -- ``1774908``
    HDU 19 was 1.8 degrees off -- while a chain of star trails cannot outgrow the
    trails it is made of, and a satellite's length comes from its own angular
    rate. Returns the per-component flag.
    """
    flagged = np.zeros(n_components + 1, dtype=bool)
    if family is None:
        return flagged
    geometry = _component_geometry(labeled, n_components)
    family_length = max(float(family["length_px"]), 1.0)
    flagged = (
        np.abs(_angular_distance_deg(geometry["angle_deg"], float(family["angle_deg"]))) <= cfg["angle_tol_deg"]
    ) & (geometry["length_px"] <= cfg["length_factor"] * family_length)
    flagged[0] = False
    return flagged


def _gate_mask_by_profile(mask, max_half_width=6.0, min_pixels=24):
    """Keep pixels that lie on a thin line. Drop a component that is too wide.

    The Hough or Radon vote is a proposal. A component is a streak only when its
    pixels concentrate about one axis within ``max_half_width``. The returned
    mask is that band, not the whole voted corridor.
    """
    components = _label_components(mask)
    if components is None:
        return np.zeros(np.shape(mask), dtype=bool)
    labeled, _n_components, sizes = components
    out = np.zeros(labeled.shape, dtype=bool)
    all_ys, all_xs = np.nonzero(labeled)
    order = np.argsort(labeled[all_ys, all_xs], kind="stable")
    for pixels in np.split(order, np.cumsum(sizes[1:-1])):
        if pixels.size < int(min_pixels):
            continue
        ys, xs = all_ys[pixels], all_xs[pixels]
        y = ys.astype(np.float64)
        x = xs.astype(np.float64)
        yc = y - y.mean()
        xc = x - x.mean()
        cov_xx = float(np.dot(xc, xc))
        cov_yy = float(np.dot(yc, yc))
        cov_xy = float(np.dot(xc, yc))
        theta = 0.5 * float(np.arctan2(2.0 * cov_xy, cov_xx - cov_yy))
        direction = np.array([np.cos(theta), np.sin(theta)], dtype=np.float64)
        normal = np.array([-direction[1], direction[0]], dtype=np.float64)
        transverse = xc * normal[0] + yc * normal[1]
        along = xc * direction[0] + yc * direction[1]
        med = float(np.median(transverse))
        mad = 1.4826 * float(np.median(np.abs(transverse - med)))
        if not np.isfinite(mad) or mad < 0.5:
            mad = 0.5
        if mad > float(max_half_width):
            continue
        span = float(along.max() - along.min())
        if span < 4.0 * max(mad, 1.0):
            continue
        half = min(float(max_half_width), max(2.0 * mad, 1.5))
        keep = np.abs(transverse - med) <= half
        if int(np.count_nonzero(keep)) < int(min_pixels):
            continue
        out[ys[keep], xs[keep]] = True
    return out


def _veto_components(
    mask, data_sub, bkg_rms_map, existing_mask, config, family, limits="mask_params", lines_judged=False
):
    """Drop whole connected components that are not new trails.

    A component the upstream stages already flagged is not a new finding, and a
    component orders of magnitude above the sky is not a trail; components below
    ``min_mask_pixels`` are left to ``_gate_mask_by_profile``. ``config`` is the
    resolved ``streak_masking`` section, and ``limits`` its part that holds the
    ``max_component_sigma`` to apply. The lines of a mask with ``lines_judged`` have
    passed ``_is_new_trail``, so only the star-trail family is left to drop. Returns
    the kept mask and the count of components and pixels dropped by the star-trail
    family veto alone.
    """
    dropped = {"components": 0, "px": 0}
    components = _label_components(mask)
    if components is None:
        return mask, dropped
    labeled, n_components, sizes = components
    mask_cfg = config["mask_params"]
    judged = sizes >= mask_cfg["min_mask_pixels"]
    judged[0] = False
    max_sigma = config[limits]["max_component_sigma"]
    upstream = np.zeros(n_components + 1, dtype=bool)
    if not lines_judged:
        upstream |= _too_bright(labeled, n_components, data_sub, bkg_rms_map, max_sigma, existing_mask)
        upstream |= _premasked(labeled, n_components, sizes, existing_mask, mask_cfg["max_premasked_fraction"])
        upstream &= judged
    trail_family = _star_trail_family_members(labeled, n_components, family, config["star_trail_veto"])
    trail_family &= judged & ~upstream
    dropped["components"] = int(np.count_nonzero(trail_family))
    dropped["px"] = int(sizes[trail_family].sum())
    return mask & ~(upstream | trail_family)[labeled], dropped


def detect_streaks(data_sub, bkg_rms_map, existing_mask, config):
    """Detect linear streaks: binned-Hough peaks and contour morphology, then residual RANSAC.

    ``config`` is the ``streak_masking`` section (overrides merged over the
    packaged defaults). Returns a ``StreakDetection``. Benchmark-only Frangi
    lives in ``benchmarks.frangi_legacy``.
    """
    config = section_config("streak_masking", config)
    if not config["enable"]:
        print("Streak masking disabled in main config.")
        return StreakDetection(np.zeros(data_sub.shape, dtype=bool), {})

    streak_mask_bool = np.zeros(data_sub.shape, dtype=bool)
    report = {"houghpeaks": {}, "contours": {}, "sparse_ransac": None}
    mask_cfg = config["mask_params"]
    family_cfg = config["star_trail_veto"]
    family = None
    veto_dropped = {"components": 0, "px": 0}

    def _veto(mask, limits="mask_params", lines_judged=False):
        kept, dropped = _veto_components(
            mask, data_sub, bkg_rms_map, existing_mask, config, family, limits, lines_judged
        )
        veto_dropped["components"] += dropped["components"]
        veto_dropped["px"] += dropped["px"]
        return kept

    print("  Detecting streaks...")
    streak_t0 = time.time()
    if family_cfg["enable"]:
        t_family = time.time()
        family = frame_trail_family(data_sub, bkg_rms_map, existing_mask, family_cfg)
        if family is None:
            print(
                f"    [streak] no star-trail family (t+{time.time() - t_family:.1f}s): no shared trail angle in this frame."
            )
        else:
            print(
                f"    [streak] star-trail family (t+{time.time() - t_family:.1f}s): "
                f"{family['angle_deg']:.1f} deg, {family['length_px']:.0f} px, "
                f"{family['count']} of {family['population']} elongated sources, "
                f"spread {family['angle_spread_deg']:.1f} deg."
            )
    predictions = []
    hp_mask, hp_accepted, hp_debug = _detect_streaks_houghpeaks(
        data_sub, bkg_rms_map, existing_mask, config, predictions
    )
    hp_mask = _veto(hp_mask, lines_judged=True)
    streak_mask_bool |= hp_mask
    report["houghpeaks"] = {"accepted": hp_accepted, **hp_debug}
    ct_mask, ct_accepted, ct_debug = _detect_streaks_contours(data_sub, bkg_rms_map, existing_mask, config, hp_mask)
    ct_mask = _veto(ct_mask, lines_judged=True)
    streak_mask_bool |= ct_mask
    report["contours"] = {"accepted": ct_accepted, **ct_debug}
    n_prescreen_accepted = len(hp_accepted) + len(ct_accepted)
    print(
        f"    [streak] prescreen done in {time.time() - streak_t0:.1f}s: "
        f"{n_prescreen_accepted} accepted, {int(np.count_nonzero(streak_mask_bool))} px."
    )
    # The Radon rescue used to sit here as the *sensitive* stage -- the thing that
    # finds what the cheap prescreen misses. It is gone. Measured on 83 real amps
    # it accepted on 3, all three false positives, while houghpeaks explained the
    # historical real detections. On injected trails at 4/6/8/12 sigma over
    # two lengths and two seeds it changed recall_line by +0.000 in 8 of 8 cells.
    # It cost 121.7 s/amp of a 125.7 s/amp stage. See benchmarks/streak_recall_floor.py
    # and benchmarks/streak_stage_sweep.py; both must be re-run, not assumed, if
    # anyone proposes restoring a faint-trail stage.

    if config["enable_sparse_ransac"]:
        residual_existing = streak_mask_bool.copy()
        if existing_mask is not None:
            residual_existing |= existing_mask
        print(f"    [streak] sparse RANSAC pass (t+{time.time() - streak_t0:.1f}s)...")
        sparse_mask = _detect_trails_sparse_ransac(data_sub, bkg_rms_map, residual_existing, config)
        sparse_mask = _veto(sparse_mask, "sparse_ransac_params")
        if config["profile_accept"]:
            sparse_mask = _gate_mask_by_profile(
                sparse_mask, max_half_width=mask_cfg["max_support_width"] / 2.0, min_pixels=mask_cfg["min_mask_pixels"]
            )
        streak_mask_bool |= sparse_mask
        report["sparse_ransac"] = int(np.count_nonzero(sparse_mask))
    else:
        report["sparse_ransac"] = 0
    report["star_trail_family"] = family
    report["star_trail_dropped"] = dict(veto_dropped)
    if family is not None and veto_dropped["components"]:
        print(
            f"    [streak] star-trail veto dropped {veto_dropped['components']} component(s), "
            f"{veto_dropped['px']} px parallel to the field's own trails."
        )

    if predictions:
        # Predictions are added after every evidence gate. They cannot reject
        # a confirmed component or supply support for another prediction.
        inferred_mask = np.zeros_like(streak_mask_bool)
        for (yy, xx, occluded), candidate_mask in predictions:
            # Unrelated crossing trails cannot revive a vetoed candidate.
            confirmed = _veto(candidate_mask, lines_judged=True) & streak_mask_bool
            max_gap = mask_cfg["max_row_gap"]
            row_hits = _largest_contiguous_run(
                np.any(confirmed[yy, xx], axis=1),
                max_gap=max_gap,
                min_run_length=mask_cfg["min_row_run"] if max_gap > 0 else 0,
                valid=~occluded,
            )
            if (
                np.count_nonzero(row_hits) < mask_cfg["min_row_hits"]
                or np.mean(row_hits) < mask_cfg["min_row_hit_fraction"]
            ):
                continue
            rows = np.flatnonzero(row_hits)
            if not rows.size:
                continue
            selected = occluded.copy()
            selected[: rows[0]] = False
            selected[rows[-1] + 1 :] = False
            inferred_mask[yy[selected], xx[selected]] = True
        streak_mask_bool |= inferred_mask

    if existing_mask is not None:
        num_new_pixels = int(np.count_nonzero(streak_mask_bool & (~existing_mask)))
    else:
        num_new_pixels = int(np.count_nonzero(streak_mask_bool))

    streak_elapsed = time.time() - streak_t0
    if num_new_pixels > 0:
        print(f"  Final streak mask includes {num_new_pixels} new pixels ({streak_elapsed:.1f}s).")
    else:
        print(f"  No new streak pixels added ({streak_elapsed:.1f}s).")
    return StreakDetection(streak_mask_bool, report)
