import numpy as np
from astropy.stats import mad_std
from scipy.stats import iqr, linregress

from .bad import parse_section
from .config import section_config
from .utils import nan_reduce, rms_valid_mask

# Cards that give each amplifier's pixels, with A or B appended.
_SECTION_CARDS = ("DETSEC", "DATASEC", "AMPSEC")
# CFHT MegaCam's name for DATASEC. It tells where the amplifiers meet, but makes no gain map: the two gains in
# those headers do not match the step of the flats, and predict the noise worse than a single gain.
_MEGACAM_CARD = "DSEC"
# Pixels left out on each side of the line where two amplifiers meet, and the width of the strips compared beyond.
_SEAM_GAP, _SEAM_WIDTH = 6, 12
# Two amplifiers of one CCD differ by a few percent; beyond this factor one of them is dead or the flat is not a flat.
_MAX_STEP = 2.0
# A sky map within this many sky RMS of 0 can come from an image whose sky was subtracted.
_SUBTRACTED_SIGMA = 3.0


def _calculate_empirical_noise_params(sci_data, obj_mask, patch_size, robust_sigma_clip):
    """
    Internal: Calculate gain and read noise empirically from the image data.

    Args:
        sci_data (ndarray): The full science image data.
        obj_mask (ndarray): Boolean mask where True indicates objects to ignore.
        patch_size (int): The size of the patches to analyze.
        robust_sigma_clip (float): Sigma value for clipping outlier patches before fitting.

    Returns:
        tuple: (empirical_gain, empirical_read_noise_e) or (None, None) on failure.
    """
    print("    Starting empirical noise parameter calculation...")
    img_shape = sci_data.shape
    patch_variances = []
    patch_medians = []

    ny, nx = img_shape
    ny_trunc = (ny // patch_size) * patch_size
    nx_trunc = (nx // patch_size) * patch_size
    n_patches_y = ny_trunc // patch_size
    n_patches_x = nx_trunc // patch_size

    # Vectorize patch calculation by reshaping views to avoid explicit Python loops over coordinates
    if n_patches_y > 0 and n_patches_x > 0:
        sci_blocks = (
            sci_data[:ny_trunc, :nx_trunc]
            .reshape(n_patches_y, patch_size, n_patches_x, patch_size)
            .transpose(0, 2, 1, 3)
            .reshape(-1, patch_size * patch_size)
        )
        mask_blocks = (
            obj_mask[:ny_trunc, :nx_trunc]
            .reshape(n_patches_y, patch_size, n_patches_x, patch_size)
            .transpose(0, 2, 1, 3)
            .reshape(-1, patch_size * patch_size)
        )

        # Replace masked pixels with NaNs for vectorized statistical functions
        sci_blocks_float = np.where(mask_blocks, np.nan, sci_blocks)

        valid_counts = np.sum(~mask_blocks, axis=1)
        valid_mask = valid_counts >= 100

        valid_sci_blocks = sci_blocks_float[valid_mask]

        if valid_sci_blocks.shape[0] > 0:
            patch_medians_arr = np.nanmedian(valid_sci_blocks, axis=1)
            # Vectorized MAD calculation using nanmedian
            patch_stds_arr = mad_std(valid_sci_blocks, axis=1, ignore_nan=True)

            valid_var_mask = patch_stds_arr > 1e-6
            patch_variances.extend((patch_stds_arr[valid_var_mask] ** 2).tolist())
            patch_medians.extend(patch_medians_arr[valid_var_mask].tolist())

    # Process any remaining edge patches
    for y in range(0, ny, patch_size):
        for x in range(0, nx, patch_size):
            if y < ny_trunc and x < nx_trunc:
                continue

            patch_slice = (slice(y, y + patch_size), slice(x, x + patch_size))
            patch_data = sci_data[patch_slice]
            patch_mask = obj_mask[patch_slice]

            valid_pixels = patch_data[~patch_mask]
            if valid_pixels.size < 100:
                continue

            patch_median = np.median(valid_pixels)
            patch_std_robust = mad_std(valid_pixels, ignore_nan=True)

            if patch_std_robust > 1e-6:
                patch_variances.append(patch_std_robust**2)
                patch_medians.append(patch_median)

    if len(patch_medians) < 10:
        print("    ERROR: Not enough valid patches found to perform empirical fit.")
        return None, None

    # Convert to numpy arrays for analysis
    patch_medians = np.array(patch_medians)
    patch_variances = np.array(patch_variances)

    # Robustly filter outlier patches (e.g., those with residual CRs or nebulosity)
    med_var = np.median(patch_variances)
    std_var = mad_std(patch_variances)
    good_patches_mask = patch_variances < med_var + robust_sigma_clip * std_var

    if np.count_nonzero(good_patches_mask) < 10:
        print("    ERROR: Not enough stable patches after outlier clipping.")
        return None, None

    # Perform linear regression: Variance = A + B * Median
    # B = 1 / gain, A = read_noise_adu^2
    fit_medians = patch_medians[good_patches_mask]
    fit_variances = patch_variances[good_patches_mask]

    try:
        slope, intercept, r_value, p_value, std_err = linregress(fit_medians, fit_variances)

        if slope < 1e-9 or np.isnan(slope) or np.isnan(intercept):
            print("    ERROR: Linear regression resulted in invalid slope or intercept.")
            return None, None

        # Derive gain and read noise from fit parameters
        empirical_gain = 1.0 / slope
        # Read noise in ADU is sqrt of intercept (variance at zero signal)
        if intercept < 0:
            print(f"    WARNING: variance fit intercept {intercept:.4g} is negative; clamping read noise to 0.")
        read_noise_adu = np.sqrt(max(0, intercept))
        # Convert read noise to electrons
        empirical_read_noise_e = read_noise_adu * empirical_gain

        print(
            f"    Empirical Fit Results: Gain = {empirical_gain:.3f} e-/ADU, Read Noise = {empirical_read_noise_e:.3f} e-"
        )
        return empirical_gain, empirical_read_noise_e

    except Exception as e:
        print(f"    ERROR: Linear regression for noise parameters failed: {e}")
        return None, None


def _card_reader(header):
    """A function that gives a card's value, or None without the card or a usable header."""
    get = getattr(header, "get", None)

    def read(key):
        try:
            return get(key, None)
        except Exception:
            return None

    return read


def amplifier_sections(header, shape, cards=(*_SECTION_CARDS, _MEGACAM_CARD)):
    """The pixels of the HDU's two amplifiers, each as ``(row0, row1, col0, col1)``, or None.

    Taken from the first pair of ``cards`` that lies inside the image and is
    disjoint: DETSEC can use mosaic coordinates, the local cards do not.
    """
    if shape is None or len(shape) != 2:
        return None
    read = _card_reader(header)
    h, w = shape
    for card in cards:
        sec_a, sec_b = parse_section(read(card + "A")), parse_section(read(card + "B"))
        if sec_a is None or sec_b is None:
            continue
        in_image = all(0 <= r0 < r1 <= h and 0 <= c0 < c1 <= w for r0, r1, c0, c1 in (sec_a, sec_b))
        overlap = max(sec_a[0], sec_b[0]) < min(sec_a[1], sec_b[1]) and max(sec_a[2], sec_b[2]) < min(
            sec_a[3], sec_b[3]
        )
        if in_image and not overlap:
            return sec_a, sec_b
    return None


def amplifier_gain_map(header, shape, fallback):
    """Per-pixel gain when both amplifiers and their sections are in the header.

    Returns ``None`` unless ``GAINA`` and ``GAINB`` are both present and
    ``_SECTION_CARDS`` give their pixels. Otherwise the caller keeps the single
    first-present gain keyword.
    """
    sections = amplifier_sections(header, shape, _SECTION_CARDS)
    if sections is None:
        return None
    read = _card_reader(header)
    try:
        gain_a = float(read("GAINA"))
        gain_b = float(read("GAINB"))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(gain_a) or not np.isfinite(gain_b) or gain_a <= 0 or gain_b <= 0:
        return None
    try:
        base = float(fallback)
    except (TypeError, ValueError):
        base = gain_a
    if not np.isfinite(base) or base <= 0:
        base = gain_a
    gain = np.full(shape, base, dtype=np.float32)
    for (r0, r1, c0, c1), value in zip(sections, (gain_a, gain_b)):
        gain[r0:r1, c0:c1] = value
    return gain


def _beside_the_seam(plane, bad, sections):
    """Both amplifiers and, for each row, the median of ``plane`` beside the line where they meet.

    Returns ``(plane, left, right, before, after)``: ``plane`` is a view of the input, transposed when one
    amplifier lies above the other, and the sections fit that view. A row without a usable pixel is NaN.
    """
    if max(s[0] for s in sections) >= min(s[1] for s in sections):  # one above the other
        plane, bad = plane.T, bad.T
        sections = [(c0, c1, r0, r1) for r0, r1, c0, c1 in sections]
    left, right = sorted(sections, key=lambda s: s[2])
    rows = slice(max(left[0], right[0]), min(left[1], right[1]))

    def strip(c0, c1):
        columns = slice(max(c0, left[2]), max(min(c1, right[3]), left[2]))
        usable = np.isfinite(plane[rows, columns]) & ~bad[rows, columns]
        return nan_reduce(np.nanmedian, np.where(usable, plane[rows, columns], np.nan), axis=1)

    before = strip(left[3] - _SEAM_GAP - _SEAM_WIDTH, left[3] - _SEAM_GAP)
    after = strip(right[2] + _SEAM_GAP, right[2] + _SEAM_GAP + _SEAM_WIDTH)
    return plane, left, right, before, after


def amplifier_offsets(sci_data, header, masked):
    """What to subtract from the image so that its two amplifiers meet at one level, or None.

    A raw frame holds two bias levels. The sky model is smooth and cannot follow the step between them,
    so the pixels along it would look like a trail. A step below the noise of a pixel is left in.
    """
    sections = amplifier_sections(header, sci_data.shape)
    if sections is None:
        return None
    _view, _left, _right, before, after = _beside_the_seam(sci_data, masked, sections)
    steps = (after - before)[np.isfinite(after - before)]
    if steps.size < _SEAM_WIDTH:
        return None
    step = float(np.median(steps))
    # The median of n pixels scatters by sqrt(pi / 2n) of a pixel's noise, and a step is the difference of two.
    noise = mad_std(steps) * np.sqrt(_SEAM_WIDTH / np.pi)
    if not abs(step) > noise > 0:
        return None
    print(f"    The two amplifiers differ by {step:.5g} ADU where they meet, as in a raw frame. Took it out.")
    row0, row1, col0, col1 = max(sections, key=lambda s: s[0] + s[2])
    offsets = np.zeros(sci_data.shape, dtype=np.float32)
    offsets[row0:row1, col0:col1] = step
    return offsets


def level_amplifiers(sensitivity, sections, bad_mask=None):
    """``gain * flat`` with its two amplifiers scaled so that it has no step where they meet.

    ``gain * flat`` is the number of electrons behind one calibrated ADU. The light
    and the quantum efficiency are the same on both sides of the line where the
    amplifiers meet, so that number is too. A flat in counts steps there by the ratio
    of the true gains, which the header gives roughly or not at all, so the step is
    measured: a strip on each side, their ratio in each row (or column), the median
    of those. Each amplifier takes half of it, which keeps their mean level.
    ``bad_mask`` marks the flat's bad pixels, to leave out.
    """
    leveled = np.array(sensitivity, copy=True)
    bad = np.zeros(leveled.shape, dtype=bool) if bad_mask is None else bad_mask
    view, left, right, before, after = _beside_the_seam(leveled, bad | ~(leveled > 0), sections)
    step = nan_reduce(np.nanmedian, (before / after)[:, None], axis=0)[0]
    if not 1 / _MAX_STEP < step < _MAX_STEP:  # also NaN, without a usable pixel
        print(f"    WARNING: a step of {step:.3g} between the two amplifiers is not a ratio of gains; left in.")
        return leveled
    print(f"    Took the step of gain x flat between the two amplifiers out: {100 * (step - 1):+.2f}%.")
    for (r0, r1, c0, c1), scale in ((left, step**-0.5), (right, step**0.5)):
        view[r0:r1, c0:c1] *= scale
    return leveled


def _mask_unmeasured_rms(inv_var, bkg_rms_map):
    """Zero inverse variance where the background RMS was never measured.

    The ``+inf`` sentinel means detection cannot judge those pixels. Leaving
    them a full theoretical weight would still coadd an unmeasured column.
    """
    if inv_var is None or bkg_rms_map is None:
        return inv_var

    valid = rms_valid_mask(bkg_rms_map)
    if valid is None or valid.shape != np.shape(inv_var) or bool(np.all(valid)):
        return inv_var
    out = np.array(inv_var, copy=True)
    out[~valid] = 0
    return out


def _calculate_inverse_variance_theoretical(sky_map, flat_map, gain, read_noise_e, epsilon, flat_rel_noise=0.0):
    """Flat-fielded Poisson and read-noise inverse variance, in ADU⁻².

    For sky ``S`` in ADU, flat ``F``, gain ``g`` in e⁻/ADU,
    read noise ``r`` in e⁻)::

        ivar = g² F² / (S g F + r²)

    ``flat_rel_noise`` is the dimensionless fractional flat uncertainty. It
    adds ``(S g F · rel)²`` to the pre-division electron variance, equivalent
    to ``(S · rel)²`` in calibrated ADU². ``rel`` is boosted where the flat is
    below its median. Zero disables it.

    """
    valid_flat_mask = flat_map > epsilon
    safe_flat = np.where(valid_flat_mask, flat_map, epsilon)
    safe_sky = np.maximum(sky_map, 0.0)
    gain = np.asarray(gain, dtype=np.float64)

    poisson = safe_sky * gain * safe_flat
    denom = poisson + read_noise_e**2
    if flat_rel_noise > 0:
        med_flat = float(np.median(safe_flat[valid_flat_mask])) if np.any(valid_flat_mask) else 1.0
        rel_map = flat_rel_noise / np.sqrt(np.clip(safe_flat / max(med_flat, epsilon), 0.1, None))
        sky_e = safe_sky * gain * safe_flat
        denom = denom + (sky_e * rel_map) ** 2
    inv_variance = np.zeros_like(denom)

    valid_variance = denom > epsilon
    gain2 = np.square(gain)
    numer = gain2 * safe_flat**2
    np.divide(numer, denom, out=inv_variance, where=valid_variance)

    # Mask out invalid regions
    inv_variance[~valid_flat_mask] = 0.0

    return inv_variance.astype(np.float32)


def _rescale_variance_robust(inv_variance, sci_data, sky_map, obj_mask, epsilon):
    """
    Internal: Robustly rescale variance so that SNR standard deviation is 1.
    Mimics LSST ScaleVarianceTask.
    """
    if inv_variance is None or sci_data is None or obj_mask is None:
        return inv_variance

    # SNR = (data - sky) * sqrt(inv_variance)
    # Background should have SNR stdev of 1.0
    data_sub = sci_data - sky_map
    valid = (~obj_mask) & np.isfinite(data_sub) & np.isfinite(inv_variance) & (inv_variance > epsilon)
    if np.count_nonzero(valid) < 100:
        return inv_variance

    snr = data_sub[valid] * np.sqrt(inv_variance[valid])
    snr = snr[np.isfinite(snr)]
    if snr.size < 100:
        return inv_variance

    # A sample keeps the percentiles cheap. A million pixels fix the scale to 0.25% (rms); 100,000 left the
    # inverse variance 0.8% off at random.
    step = max(1, snr.size // 1_000_000)

    # Use Interquartile Range for robust stdev
    robust_stdev = 0.7413 * iqr(snr[::step])

    if robust_stdev > 0:
        scale_factor = 1.0 / (robust_stdev**2)
        print(f"    Rescaling variance plane by factor {scale_factor:.3f} (SNR robust stdev was {robust_stdev:.3f})")
        return inv_variance * scale_factor

    return inv_variance


def _subtracted_sky(sky_map, flat_map, bkg_rms_map, gain, read_noise_e):
    """Sky level in ADU that was subtracted from the image before, or 0.

    The noise formula needs the light of the sky. When the sky map is near 0 and the measured noise is
    well above the read noise, that light was there and is no longer in the image. It is the level that
    explains the measured noise.
    """
    step = max(1, min(sky_map.shape) // 512)
    sky, flat, rms, gain = (
        np.broadcast_to(np.asarray(plane), sky_map.shape)[::step, ::step]
        for plane in (sky_map, flat_map, bkg_rms_map, gain)
    )
    good = rms_valid_mask(rms) & np.isfinite(sky) & (flat > 0)
    if not np.any(good):
        return 0.0
    sensitivity = (gain * flat)[good]
    level, noise = float(np.median(sky[good])), float(np.median(rms[good]))
    explained = np.median(rms[good] ** 2 * sensitivity - read_noise_e**2 / sensitivity)
    if level > _SUBTRACTED_SIGMA * noise or explained - max(level, 0.0) < 0.5 * noise**2 * np.median(sensitivity):
        return 0.0
    return float(explained - level)


def _calculate_inverse_variance_rms(bkg_rms_map, epsilon):
    """
    Internal: Calculate inverse variance based on SEP's background RMS map.
    """
    if bkg_rms_map is None:
        raise ValueError("variance method 'rms_map' requires a background RMS map")

    # The ``inf`` sentinel means "no RMS measurement here"; squaring it gives an
    # infinite variance, so those pixels fall through to zero inverse variance
    # (weight 0) -- the sentinel is honoured rather than papered over.
    variance_adu = bkg_rms_map**2
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_variance = np.where(variance_adu > epsilon, 1.0 / variance_adu, 0.0)
    inv_variance[~np.isfinite(inv_variance)] = 0.0

    return inv_variance.astype(np.float32)


def calculate_inverse_variance(
    variance_cfg, sky_map, flat_map, bkg_rms_map, gain, read_noise_e, sci_data=None, obj_mask=None
):
    """Inverse-variance map (ADU^-2) by ``variance_cfg["method"]``.

    ``gain`` (e-/ADU, scalar or per-pixel map) and ``read_noise_e`` (e-) are the
    header values; ``empirical_fit`` replaces them with a fit to ``sci_data``
    outside ``obj_mask`` when that fit succeeds. Raises ``ValueError`` when the
    method's inputs are missing.
    """
    cfg = section_config("variance", variance_cfg)
    method, epsilon = cfg["method"], cfg["epsilon"]
    print(f"  Calculating Inverse Variance using method: '{method}'")

    if method == "rms_map":
        inv_var = _calculate_inverse_variance_rms(bkg_rms_map, epsilon)
    else:
        if method == "empirical_fit":
            if sci_data is None or obj_mask is None:
                raise ValueError("variance method 'empirical_fit' requires science data and an object mask")
            emp_gain, emp_rn_e = _calculate_empirical_noise_params(
                sci_data, obj_mask, cfg["empirical_patch_size"], cfg["empirical_clip_sigma"]
            )
            if emp_gain is None or emp_rn_e is None:
                print("  WARNING: Empirical fit failed. Falling back to theoretical method with default/header values.")
            else:
                gain, read_noise_e = emp_gain, emp_rn_e
        elif flat_map is None or sky_map is None:
            raise ValueError("variance method 'theoretical' requires flat and sky maps")
        light = sky_map
        if bkg_rms_map is not None:
            subtracted = _subtracted_sky(sky_map, flat_map, bkg_rms_map, gain, read_noise_e)
            if subtracted:
                print(f"    The sky was subtracted before: the noise is that of a sky of {subtracted:.5g} ADU.")
                light = sky_map + subtracted
        inv_var = _calculate_inverse_variance_theoretical(
            light, flat_map, gain, read_noise_e, epsilon, cfg["flat_rel_noise"]
        )
        inv_var = _mask_unmeasured_rms(inv_var, bkg_rms_map)

    if cfg["rescale_variance"]:
        inv_var = _rescale_variance_robust(inv_var, sci_data, sky_map, obj_mask, epsilon)
    return inv_var
