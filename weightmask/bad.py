import contextlib
import hashlib
import json
import os
import re
import uuid

import numpy as np
from scipy.ndimage import label, median_filter, uniform_filter

from .config import section_config
from .utils import mad_scatter, nan_reduce, rms_valid_mask


def global_median(flat_data):
    """Calculate a robust global median of valid pixels."""
    flat = np.asarray(flat_data).reshape(-1)
    chunk_size = 100000
    valid_count = sum(
        np.count_nonzero(flat[start : start + chunk_size] > 0) for start in range(0, flat.size, chunk_size)
    )
    step = max(1, valid_count // 100000)
    samples = []
    seen = 0
    for start in range(0, flat.size, chunk_size):
        valid = flat[start : start + chunk_size]
        valid = valid[valid > 0]
        sample_start = (-seen) % step
        samples.append(valid[sample_start::step])
        seen += valid.size
    global_med = np.nanmedian(np.concatenate(samples)) if valid_count > 0 else 1.0
    if not np.isfinite(global_med):
        global_med = 1.0
    return global_med


def _median_at(values, pixels, size):
    """``median_filter(values, size)`` at the ``(rows, columns)`` in ``pixels`` only."""
    before = size // 2
    padded = np.pad(values, (before, size - 1 - before), mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (size, size))
    rank = size * size // 2
    medians = np.empty(pixels[0].size, dtype=values.dtype)
    for start in range(0, medians.size, 16384):
        chunk = slice(start, start + 16384)
        samples = windows[pixels[0][chunk], pixels[1][chunk]].reshape(-1, size * size)
        medians[chunk] = np.partition(samples, rank, axis=1)[:, rank]
    return medians


def _median_ratio_outliers(flat, clean, known_bad, size, low, high):
    """Pixels whose ratio to the local median of ``clean`` is outside ``(low, high)``.

    The same mask as dividing by ``median_filter(clean, size)``, at a fraction of
    its cost: two box counts prove, almost everywhere, that the local median lies
    within 25% of the array's own level, and a pixel well inside the thresholds for
    every median in that range needs no exact one. Only the others get it.
    """
    positive = clean[::7, ::7]
    positive = positive[positive > 0]
    level = float(np.median(positive)) if positive.size else 1.0
    lower, upper = 0.8 * level, 1.25 * level
    # The median has ``size**2 // 2`` samples before it; half a sample of slack
    # absorbs the rounding of the running mean.
    split = (size * size // 2 + 0.5) / (size * size)
    bracketed = uniform_filter((clean <= lower).astype(np.float32), size) < split
    bracketed &= uniform_filter((clean < upper).astype(np.float32), size) > split
    margin = 1e-4
    clear = bracketed & (flat > low * upper * (1 + margin)) & (flat < high * lower * (1 - margin))
    outliers = ~(clear | known_bad)
    pixels = np.nonzero(outliers)
    medians = _median_at(clean, pixels, size)
    medians[medians <= 0] = 1e-6
    with np.errstate(divide="ignore"):  # an integer flat cannot hold the 1e-6 floor
        ratio = flat[pixels] / medians
    outliers[pixels] = (ratio <= low) | (ratio >= high)
    return outliers


def _detect_bad_pixels_local(flat_data, config, global_med):
    """Detect bad pixels via local median deviation."""
    print("  Detecting bad pixels via local median deviation...")
    local_low_thresh = config["local_low_thresh"]
    local_high_thresh = config["local_high_thresh"]
    finite = np.isfinite(flat_data)
    pixel_mask_bool = ~finite | (flat_data <= 0)
    # The local median is the illumination model. Non-finite pixels take the
    # global median so they do not corrupt it.
    clean_flat = np.where(finite, flat_data, np.asarray(global_med, dtype=flat_data.dtype))
    pixel_mask_bool |= _median_ratio_outliers(
        flat_data, clean_flat, pixel_mask_bool, config["local_filter_size"], local_low_thresh, local_high_thresh
    )
    print(
        f"    Found {np.count_nonzero(pixel_mask_bool)} bad pixels (Ratio < {local_low_thresh:.2f} or > {local_high_thresh:.2f})."
    )
    return pixel_mask_bool


def _detect_bad_columns_derivative(flat_data, config, global_med):
    """Return indices of bad columns found via horizontal derivatives."""
    bad_columns = np.empty(0, dtype=int)

    if not config["col_enable"]:
        print("  Bad column detection disabled in config.")
        return bad_columns

    print("  Detecting bad columns via horizontal derivatives...")
    # A completely dead column will have zero variance and low median,
    # but a partially bad column will just cause a sharp jump.
    # We take the derivative across columns (axis 1) of the column medians.

    column_medians = np.array(
        [nan_reduce(np.nanmedian, flat_data[:, column : column + 1], axis=0)[0] for column in range(flat_data.shape[1])]
    )

    # Mask entirely NaN/Inf columns immediately
    invalid_cols = ~np.isfinite(column_medians)
    num_invalid = np.count_nonzero(invalid_cols)
    bad_columns = np.flatnonzero(invalid_cols)

    if num_invalid < len(column_medians):
        # Calculate horizontal derivative (difference between adjacent columns)
        valid_medians = column_medians.copy()
        valid_medians[invalid_cols] = np.nanmedian(valid_medians)  # Patch for diff

        col_diffs = np.abs(np.diff(valid_medians))

        # Robust statistics of the differences
        med_diff = np.nanmedian(col_diffs)
        mad_diff = np.nanmedian(np.abs(col_diffs - med_diff)) * 1.4826
        if mad_diff == 0:
            mad_diff = np.nanstd(col_diffs)

        sigma_thresh = config["col_deriv_sigma"]
        thresh = med_diff + sigma_thresh * mad_diff

        # Columns where the jump from the neighbor is huge
        jump_edges = np.where(col_diffs > thresh)[0]
        radius = max(2, config["local_filter_size"] // 2)
        local_baseline = np.empty_like(valid_medians)
        for column in range(len(valid_medians)):
            start = max(0, column - radius)
            stop = min(len(valid_medians), column + radius + 1)
            neighbors = np.concatenate((valid_medians[start:column], valid_medians[column + 1 : stop]))
            local_baseline[column] = np.nanmedian(neighbors) if neighbors.size else valid_medians[column]
        deviations = np.abs(valid_medians - local_baseline)
        jump_cols_idx = []
        for edge in jump_edges:
            left, right = edge, edge + 1
            jump_cols_idx.append(left if deviations[left] > deviations[right] else right)

        # Also catch columns that are completely dead (very close to 0)
        dead_thresh = config["col_dead_thresh"] * global_med
        dead_cols_idx = np.where(valid_medians < dead_thresh)[0]

        bad_cols_combined = np.unique(np.concatenate([jump_cols_idx, dead_cols_idx])).astype(int)
        bad_columns = np.union1d(bad_columns, bad_cols_combined)

        if len(bad_cols_combined) > 0:
            print(f"    Found {len(bad_cols_combined)} bad columns (Deriv > {thresh:.3g} or Med < {dead_thresh:.3g})")
            if num_invalid > 0:
                print(f"    Plus {num_invalid} columns masked due to being mostly NaNs/Infs.")
        else:
            print("    No bad columns detected.")

    return bad_columns


def compute_flat_bad_mask(flat_data, config, tile_size=1024):
    """Compute the full bad-pixel/column mask for one flat HDU, tiled.

    Local filtering uses halo-expanded tiles and writes only their cores, while
    column statistics are computed once over the full HDU. The result depends
    only on the flat HDU and the ``flat_masking`` settings;
    ``compute_flat_bad_mask_cached`` reuses it across every exposure that shares
    a flat instead of recomputing the expensive median filter each time.
    """
    config = section_config("flat_masking", config)
    bad_mask = np.zeros(flat_data.shape, dtype=bool)
    global_med = global_median(flat_data)
    halo = config["local_filter_size"] // 2
    for y in range(0, flat_data.shape[0], tile_size):
        for x in range(0, flat_data.shape[1], tile_size):
            y_stop = min(y + tile_size, flat_data.shape[0])
            x_stop = min(x + tile_size, flat_data.shape[1])
            expanded_y = slice(max(0, y - halo), min(flat_data.shape[0], y_stop + halo))
            expanded_x = slice(max(0, x - halo), min(flat_data.shape[1], x_stop + halo))
            expanded = flat_data[expanded_y, expanded_x]
            expanded_mask = _detect_bad_pixels_local(expanded, config, global_med)
            core_y = slice(y - expanded_y.start, y_stop - expanded_y.start)
            core_x = slice(x - expanded_x.start, x_stop - expanded_x.start)
            bad_mask[y:y_stop, x:x_stop] = expanded_mask[core_y, core_x]
    bad_columns = _detect_bad_columns_derivative(flat_data, config, global_med)
    bad_mask[:, bad_columns] = True
    return bad_mask


def detect_dark_hot_pixels(dark_data, config):
    """Upper-tail hot pixels in a mostly healthy, bias-subtracted dark HDU."""
    hot_sigma = section_config("dark_masking", config)["hot_sigma"]
    valid = np.isfinite(dark_data)
    if not np.any(valid):
        return ~valid
    values = dark_data[valid]
    # ponytail: one global median/MAD assumes a uniform dark pedestal and a
    # healthy majority; use per-amplifier/local baselines for structured darks.
    center = np.median(values)
    threshold = center + hot_sigma * mad_scatter(values, center)
    return (~valid) | (dark_data > threshold)


# Bump when the cache layout or the mask computation changes incompatibly.
_FLAT_BAD_CACHE_VERSION = 4
# flat_masking keys that configure the cache rather than the mask.
_FLAT_BAD_CACHE_CONTROL_KEYS = ("bad_mask_cache", "bad_mask_cache_dir")


def _flat_bad_settings(flat_cfg) -> str:
    """Canonical digest of the flat_masking settings that shape the mask.

    Every key is included (bar the cache controls) so that a retuned or newly
    added setting can never read a mask computed under the old settings.
    """
    payload = {k: v for k, v in flat_cfg.items() if k not in _FLAT_BAD_CACHE_CONTROL_KEYS}
    return json.dumps(payload, sort_keys=True)


def flat_bad_mask_cache_file(flat_cfg, flat_path, hdu_index, shape):
    """Cache file for one flat HDU, or None when caching does not apply.

    The identity covers the flat's absolute path, byte size and nanosecond
    mtime, the HDU index, its shape and the resolved flat_masking settings, so a
    replaced flat or retuned masking cannot read a stale mask.
    """
    if not flat_cfg["bad_mask_cache"] or not flat_path:
        return None
    try:
        stat = os.stat(str(flat_path))
    except OSError:
        return None
    cache_dir = flat_cfg["bad_mask_cache_dir"]
    if not cache_dir:
        cache_dir = os.path.join(os.path.dirname(os.path.abspath(str(flat_path))), ".weightmask_cache")
    identity = "|".join(
        (
            f"v{_FLAT_BAD_CACHE_VERSION}",
            os.path.abspath(str(flat_path)),
            str(stat.st_size),
            str(stat.st_mtime_ns),
            str(hdu_index),
            "x".join(str(int(d)) for d in shape),
            _flat_bad_settings(flat_cfg),
        )
    )
    digest = hashlib.sha256(identity.encode()).hexdigest()[:32]
    return os.path.join(str(cache_dir), f"flatbad_{digest}.npy")


def compute_flat_bad_mask_cached(flat_data, flat_cfg, tile_size=1024, *, flat_path=None, hdu_index=None):
    """``compute_flat_bad_mask``, reused across exposures that share a flat.

    One flat HDU's mask costs about 0.5 s on a 9.8 Mpix CCD, yet a survey that
    processes N exposures through one flat computes each HDU's mask N times.
    Caching it on disk (next to the flat, or in ``flat_masking.bad_mask_cache_dir``)
    turns that into one computation per flat HDU. Any cache miss, disabled
    cache or I/O error falls back to the plain computation, so products never
    depend on the cache being present or writable.
    """
    flat_cfg = section_config("flat_masking", flat_cfg)
    cache_file = flat_bad_mask_cache_file(flat_cfg, flat_path, hdu_index, flat_data.shape)
    if cache_file is None:
        return compute_flat_bad_mask(flat_data, flat_cfg, tile_size)
    if os.path.exists(cache_file):
        try:
            cached = np.load(cache_file, allow_pickle=False)
            if cached.dtype == np.bool_ and cached.shape == flat_data.shape:
                print(f"    Reusing cached flat bad-pixel mask for HDU {hdu_index} ({cache_file}).")
                return cached
        except (OSError, ValueError, EOFError):
            # Unreadable, truncated or zero-byte entry: recompute and overwrite
            # it. ``EOFError`` is what numpy raises for an empty file, which is
            # not an ``OSError`` subclass, so it has to be named explicitly.
            pass
    bad_mask = compute_flat_bad_mask(flat_data, flat_cfg, tile_size)
    try:
        directory = os.path.dirname(cache_file)
        if directory:
            os.makedirs(directory, exist_ok=True)
        # Process ids repeat between machines and containers that share the directory.
        tmp_path = f"{cache_file}.tmp{uuid.uuid4().hex}"
        try:
            with open(tmp_path, "wb") as handle:
                np.save(handle, bad_mask)
            os.replace(tmp_path, cache_file)  # atomic: concurrent readers see one or the other
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)
            raise
    except OSError as exc:
        # Results are still correct, but the median filter of the flat will be
        # recomputed on every run from here on. The usual cause is a read-only
        # mount (VOSpace), where the cache cannot live next to the flat, so
        # say so instead of failing silently.
        print(
            f"    WARNING: could not cache the flat bad-pixel mask ({exc}). "
            f"Set flat_masking.bad_mask_cache_dir to a writable path, or expect this "
            f"computation to repeat on every run."
        )
    return bad_mask


def parse_section(section):
    """Parse a FITS '[x1:x2,y1:y2]' section string to 0-based exclusive (r0, r1, c0, c1); None on failure."""
    if not isinstance(section, str):
        return None
    m = re.match(r"\[\s*(-?\d+)\s*:\s*(-?\d+)\s*,\s*(-?\d+)\s*:\s*(-?\d+)\s*\]", section.strip())
    if not m:
        return None
    x1, x2, y1, y2 = (int(v) for v in m.groups())
    if x1 == 0 or x2 == 0 or y1 == 0 or y2 == 0:
        return None
    return (min(y1, y2) - 1, max(y1, y2), min(x1, x2) - 1, max(x1, x2))


def detect_blanked_pixels(sci_data, config, exclude=None):
    """Pixels that hold 0 although the sky is well above 0, as a bool mask.

    Archives write 0 into the dead columns, dead spots and lost readouts of a
    calibrated frame; scaled integers can read back as 1e-11 instead. In a
    sky-subtracted or very faint frame 0 is an ordinary value: nothing is masked
    unless the median of the other pixels stands at least ``zero_sky_sigma`` times
    their robust scatter above 0.
    """
    none = np.zeros(sci_data.shape, dtype=bool)
    threshold = section_config("no_data", config)["zero_sky_sigma"]
    usable = np.isfinite(sci_data)
    if exclude is not None:
        usable &= ~exclude
    values = sci_data[usable]
    if threshold == 0 or values.size == 0:
        return none
    values = values[:: max(1, values.size // 100000)].astype(np.float64)
    tolerance = 1e-6 * np.percentile(np.abs(values), 99)
    values = values[np.abs(values) > tolerance]
    if values.size == 0:
        return none
    level = np.median(values)
    scatter = 1.4826 * np.median(np.abs(values - level))
    if scatter == 0 or level < threshold * scatter:
        return none
    return usable & (np.abs(sci_data) <= tolerance)


# A bad column is judged in blocks of this many rows, two of them at least. The longer blocks show columns that stand
# less far off, by this share of ``sigma``.
_COLUMN_BLOCKS = ((64, 1.0), (512, 0.25))
_COLUMN_STEP = 4  # on every 4th row, whose median is exact enough
_COLUMN_SKY = 12  # and against the columns up to this many pixels away
# One column, or two side by side: both above or below the sky, or the charge that one lacks in the other.
_COLUMN_SIGNS = ((1,), (-1,), (1, 1), (-1, -1), (1, -1), (-1, 1))


def detect_bad_columns(data_sub, bkg_rms_map, masked, config):
    """Stretches of one or two columns that stand sharply above or below the sky, as a bool mask.

    A column can hold twice the sky over thousands of rows, with ordinary neighbours
    (MegaCam 2501491p). Light cannot do that: a star arm or a trail along
    the columns is as wide as the seeing at least, so that the pixels beside its edge
    hold a good part of its brightness. In a pair, one can hold the charge that the other lacks.

    ``data_sub`` is the image without its sky and ``masked`` what earlier stages have
    found. ``sigma`` of ``bad_columns`` is the least offset, in sky RMS; 0 disables.
    Over 1024 rows or more a quarter of it is enough. Such a column averages into a
    line that the trail search would find.
    """
    bad = np.zeros(data_sub.shape, dtype=bool)
    sigma = section_config("bad_columns", config)["sigma"]
    for block_rows, share in _COLUMN_BLOCKS:
        if sigma:
            bad |= _columns_off_the_sky(data_sub, bkg_rms_map, masked | bad, block_rows, share * sigma)
    return bad


def _columns_off_the_sky(data_sub, bkg_rms_map, masked, block_rows, sigma):
    """The columns of ``detect_bad_columns`` that stand off by ``sigma`` in two blocks of ``block_rows`` or more."""
    bad = np.zeros(data_sub.shape, dtype=bool)
    n_blocks, n_columns = data_sub.shape[0] // block_rows, data_sub.shape[1]
    if n_blocks < 2 or n_columns < 2 * _COLUMN_SKY + 1:
        return bad
    # Twice the noise of the median of a block, and the rows that show where a column starts to stand off.
    slack, smoothing = 2.0 / np.sqrt(block_rows / _COLUMN_STEP), 15 if sigma > 2 else 121

    def significance(rows, columns=slice(None)):
        rms = bkg_rms_map[rows, columns]
        known = ~masked[rows, columns] & np.isfinite(data_sub[rows, columns]) & rms_valid_mask(rms)
        return np.where(known, data_sub[rows, columns] / np.where(known, rms, 1.0), np.nan)

    sample = significance(slice(0, n_blocks * block_rows, _COLUMN_STEP))
    sample = np.sort(sample.reshape(n_blocks, -1, n_columns), axis=1)  # NaN last
    count = np.count_nonzero(np.isfinite(sample), axis=1)
    level = np.take_along_axis(sample, count[:, None] // 2 - (count[:, None] > 0), axis=1)[:, 0]
    level[count < sample.shape[1] // 2] = np.nan

    padded = np.pad(level, ((0, 0), (_COLUMN_SKY, _COLUMN_SKY)), constant_values=np.nan)
    around = np.lib.stride_tricks.sliding_window_view(padded, 2 * _COLUMN_SKY + 1, axis=1)
    sky = nan_reduce(np.nanmedian, around.reshape(-1, around.shape[-1]), axis=1).reshape(level.shape)
    # A masked neighbour does not speak for light.
    offset = np.pad(np.nan_to_num(level - sky), ((0, 0), (1, 1)))
    found = np.zeros(level.shape, dtype=bool)
    for signs in _COLUMN_SIGNS:
        width = len(signs)
        inside = np.min([sign * offset[:, 1 + i : n_columns + 2 - width + i] for i, sign in enumerate(signs)], axis=0)
        beside = np.maximum(np.abs(offset[:, : n_columns + 1 - width]), np.abs(offset[:, 1 + width :]))
        sharp = (inside > sigma) & (beside < 0.1 * inside + slack)
        for i in range(width):
            found[:, i : n_columns + 1 - width + i] |= sharp
    for column in np.flatnonzero(np.any(found[1:] & found[:-1], axis=0)):
        runs, n_runs = label(found[:, column])
        for run in range(1, n_runs + 1):
            blocks = np.flatnonzero(runs == run)
            if blocks.size < 2:
                continue
            # The defect starts and ends inside a block.
            start, stop = blocks[0] * block_rows, (blocks[-1] + 1) * block_rows
            rows = slice(max(0, start - block_rows), stop + block_rows)
            values = significance(rows, column) - np.median(sky[blocks, column])
            half = 0.5 * np.median(level[blocks, column] - sky[blocks, column])
            smooth = median_filter(np.nan_to_num(values, nan=2.0 * half), smoothing, mode="nearest")
            pieces, _ = label(smooth * np.sign(half) > abs(half))
            core = pieces[start - rows.start : stop - rows.start]
            inside = np.flatnonzero(np.isin(pieces, np.unique(core[core > 0])))
            if inside.size:
                bad[rows.start + inside[0] : rows.start + inside[-1] + 1, column] = True
    return bad & ~masked


def detect_non_illuminated(shape, header):
    """Complement of the header DATASEC illuminated rectangle as a bool mask.

    MegaCam frames carry per-HDU overscan/prescan strips outside DATASEC
    (e.g. 2112x4644 with DATASEC '[33:2080,1:4612]'). The parsed rectangle must
    lie inside the image and cover more than half of it, or the card describes
    another array, such as the frame before it was trimmed or one CCD of a mosaic,
    and must overlap CCDSIZE when present; otherwise an all-False mask is
    returned. Malformed or missing sections never raise.
    """
    h, w = shape
    illum = parse_section(header.get("DATASEC")) if header is not None else None
    if illum is None:
        return np.zeros(shape, dtype=bool)
    r0, r1, c0, c1 = illum
    if r0 < 0 or c0 < 0 or r1 > h or c1 > w or 2 * (r1 - r0) * (c1 - c0) <= h * w:
        print(f"    WARNING: DATASEC {header.get('DATASEC')} does not fit the image of {w} x {h} pixels; ignored.")
        return np.zeros(shape, dtype=bool)
    ccd = parse_section(header.get("CCDSIZE"))
    if ccd is not None:
        cr0, cr1, cc0, cc1 = ccd
        if r0 >= cr1 or r1 <= cr0 or c0 >= cc1 or c1 <= cc0:
            return np.zeros(shape, dtype=bool)
    mask = np.ones(shape, dtype=bool)
    mask[r0:r1, c0:c1] = False
    return mask
