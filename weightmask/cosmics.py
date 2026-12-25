import numpy as np
from astroscrappy import detect_cosmics
from scipy.ndimage import binary_dilation, binary_erosion, convolve, maximum_filter, uniform_filter
from skimage.measure import label, regionprops
from skimage.morphology import dilation, disk

from .config import section_config
from .errors import StageFailure
from .utils import rms_or_robust, rms_valid_mask


def _get_psf_peakiness(fwhm):
    """Central-pixel fraction of the 3x3 flux of a 2D Gaussian PSF."""
    sigma = max(float(fwhm), 0.1) / 2.355
    x, y = np.mgrid[-1:2, -1:2]
    kernel = np.exp(-(x**2 + y**2) / (2 * sigma**2))
    return (kernel / kernel.sum())[1, 1]


_TOUCHING = np.ones((3, 3), dtype=bool)

# The bright peaks that show how sharp the stars are: their least SNR, how many stars there must be among
# them, and the least share of stars. More cosmic rays than stars would spoil the measurement.
_BRIGHT_PEAK_SIGMA, _MIN_STARS, _MIN_STAR_SHARE = 100.0, 20, 0.5
# Below this FWHM in pixels (sigma 1) a star can be as sharp as a cosmic ray, and noise tips the balance.
_UNDERSAMPLED_FWHM = 2.355
# A peak above this SNR is a star when all of its 3x3 pixels have this share of its light or more.
_STAR_CORE_SIGMA, _STAR_CORE_SHARE = 30.0, 0.05


def _bright_peaks(sci_data, sky_map, bkg_rms_map, existing_mask):
    """The peaks above ``_STAR_CORE_SIGMA``: their rows and columns, their SNR, their 5x5 pixels, and which may be stars.

    A star has light on all four sides of its 5x5 pixels. Few cosmic rays do.
    """
    sci_sub = sci_data - sky_map
    bright = rms_valid_mask(bkg_rms_map) & (sci_sub > _STAR_CORE_SIGMA * bkg_rms_map)
    bright &= (sci_sub == maximum_filter(sci_sub, 5)) & ~binary_dilation(existing_mask, _TOUCHING, iterations=2)
    rows, cols = (index + 2 for index in np.nonzero(bright[2:-2, 2:-2]))
    step = np.arange(-2, 3)
    stamps = sci_sub[rows[:, None, None] + step[:, None], cols[:, None, None] + step]
    rms = bkg_rms_map[rows, cols]
    sides = (stamps[:, 0], stamps[:, 4], stamps[:, :, 0], stamps[:, :, 4])
    lit = np.all([side.sum(axis=1) > 3.0 * np.sqrt(5) * rms for side in sides], axis=0)
    return (rows, cols), stamps[:, 2, 2] / rms, stamps, lit


def _fwhm_from_stars(_where, snr, stamps, lit):
    """FWHM in pixels of a Gaussian as peaked as the sharpest tenth of the image's stars, or None if they are few."""
    bright = snr > _BRIGHT_PEAK_SIGMA
    stars = stamps[bright & lit]
    if len(stars) < max(_MIN_STARS, _MIN_STAR_SHARE * np.count_nonzero(bright)):
        return None
    peakiness = np.percentile(stars[:, 2, 2] / stars[:, 1:4, 1:4].sum(axis=(1, 2)), 90)
    # The inverse of _get_psf_peakiness.
    neighbour = np.clip((peakiness**-0.5 - 1) / 2, 1e-9, 0.999)
    return 2.355 * float(np.sqrt(-0.5 / np.log(neighbour)))


def _star_like(where, _snr, stamps, lit):
    """Rows and columns of the peaks whose light falls on all of their 3x3 pixels, above what lies around them."""
    around = stamps.min(axis=(1, 2))
    spread = stamps[:, 1:4, 1:4].min(axis=(1, 2)) - around > _STAR_CORE_SHARE * (stamps[:, 2, 2] - around)
    return tuple(index[lit & spread] for index in where)


# How far below the sky, in units of its RMS, a pixel is dead rather than noisy.
_HOLE_SIGMA = 5.0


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
    values = np.where(good, sci_data, 0.0).astype(np.float32)
    filled = np.where(good, sci_data, sky_map).astype(np.float32)
    left = ~good
    for size in (3, 5):
        weight = uniform_filter(good.astype(np.float32), size)
        near = left & (weight > 0.5 / size**2)
        filled[near] = uniform_filter(values, size)[near] / weight[near]
        left &= ~near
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
        return float(default)
    seeing = header.get("SEEING")
    pix = next((header.get(k) for k in ("PIXSCAL1", "PIXSCALE", "PIXSIZE") if header.get(k) is not None), None)
    try:
        seeing_f, pix_f = float(seeing), float(pix)
    except (TypeError, ValueError):
        return float(default)
    if not np.isfinite(seeing_f) or not np.isfinite(pix_f) or pix_f <= 0 or seeing_f <= 0:
        return float(default)
    return seeing_f / pix_f


def _apply_psf_protection(crmask, sci_data, fwhm_guess, gain, read_noise, bkg_rms_map, sky_map=None, header=None):
    """Unflag pixels whose 3x3 peakiness looks like a star core rather than a CR."""
    psf_fwhm = _fwhm_from_header(header, fwhm_guess)
    print(f"    Applying PSF-aware protection (FWHM: {psf_fwhm:.1f} pix)")

    if sky_map is not None and np.shape(sky_map) == np.shape(sci_data):
        sci_sub = np.maximum(np.asarray(sci_data, dtype=np.float32) - np.asarray(sky_map, dtype=np.float32), 0.0)
    else:
        sampled = sci_data[::10, ::10]
        finite_sampled = sampled[np.isfinite(sampled)]
        sky_est = np.median(finite_sampled) if finite_sampled.size > 0 else 0.0
        sci_sub = np.maximum(sci_data - sky_est, 0.0)

    local_flux_sum = convolve(sci_sub, np.ones((3, 3), dtype=np.float32), mode="constant", cval=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        peakiness = sci_sub / local_flux_sum
    cr_thresh = _get_psf_peakiness(psf_fwhm) * 1.1

    if bkg_rms_map is not None:
        # Detection threshold: with no measurable RMS the SNR test cannot be
        # asserted, so no protection is claimed there and those pixels stay
        # eligible for flagging -- the conservative direction for a gate whose
        # failure mode is leaving a cosmic ray unmasked.
        valid_rms = rms_valid_mask(bkg_rms_map)
        usable_rms = np.maximum(np.where(valid_rms, bkg_rms_map, 1.0), 1e-6)
        snr_map = np.where(valid_rms, sci_sub / usable_rms, 0.0)
        if psf_fwhm < _UNDERSAMPLED_FWHM:
            # Two standard deviations of the peakiness of a star at the limit.
            noise = 2.0 * np.sqrt((1 - cr_thresh) ** 2 + 8 * cr_thresh**2)
            cr_thresh = cr_thresh * (1.0 + noise / np.maximum(snr_map, 5.0))
        star_protection_mask = (peakiness < cr_thresh) & (snr_map > 5.0)
    else:
        star_protection_mask = (peakiness < cr_thresh) & (sci_sub > 5.0 * read_noise / max(float(gain), 1e-6))

    crmask = crmask.astype(bool)
    protected_count = np.count_nonzero(crmask & star_protection_mask)
    if protected_count > 0:
        print(f"    PSF protection: Saved {protected_count} pixels (likely star cores) from CR flagging.")
        crmask &= ~star_protection_mask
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
    labeled = label(np.ascontiguousarray(crmask, dtype=np.uint8), connectivity=2)
    filtered = np.zeros(crmask.shape, dtype=bool)
    if labeled.max() == 0:
        return filtered
    # Rejection gate: it must still be able to judge each component, so
    # unknown-RMS pixels borrow the robust global value rather than being
    # exempted from the test.
    safe_rms = rms_or_robust(bkg_rms_map) if bkg_rms_map is not None else np.ones_like(sci_data, dtype=np.float32)
    if sky_map is None:
        finite = sci_data[np.isfinite(sci_data)]
        sky_map = np.median(finite) if finite.size else 0.0
    contrast = sci_data - sky_map
    near_upstream = None if tracks_off is None else binary_dilation(tracks_off, _TOUCHING, iterations=2)
    for region in regionprops(labeled):
        if region.area < min_area:
            continue
        if region.area > max_area and (
            near_upstream is None
            or np.any(binary_erosion(region.image, _TOUCHING))
            or np.any(near_upstream[region.coords[:, 0], region.coords[:, 1]])
        ):
            continue
        if min_elongation > 0:
            major_length, minor_length = _axis_lengths(region)
            if major_length / max(minor_length, 1e-9) < min_elongation:
                continue
        rows, cols = region.coords[:, 0], region.coords[:, 1]
        snr = contrast[rows, cols] / np.maximum(safe_rms[rows, cols], 1e-6)
        snr = np.nanmax(snr) if region.area <= max_area else np.nanmedian(snr)
        if np.isfinite(snr) and snr >= min_contrast:
            filtered[rows, cols] = True
    return filtered


def _grow_into_wings(crmask, sci_data, sky_map, bkg_rms_map, wing_sigma):
    """Add the pixels touching a cosmic ray that stand ``wing_sigma`` above the sky.

    The charge that diffuses out of a hit has no sharp edge, so neither the
    Laplacian nor the PSF gate calls it a cosmic ray, and it can carry a fifth
    of the hit. Pixels without a measured RMS are left alone.
    """
    if not wing_sigma or sky_map is None or bkg_rms_map is None or not np.any(crmask):
        return crmask
    wings = binary_dilation(crmask, _TOUCHING) & ~crmask & rms_valid_mask(bkg_rms_map)
    rows, cols = np.nonzero(wings)
    excess = np.asarray(sci_data)[rows, cols] - np.asarray(sky_map)[rows, cols]
    wings[rows, cols] = excess >= wing_sigma * np.asarray(bkg_rms_map)[rows, cols]
    print(f"    Added {np.count_nonzero(wings)} cosmic-ray wing pixels above {wing_sigma:.1f} sigma.")
    return crmask | wings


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

    def lacosmic(inmask, sigclip, objlim, niter):
        crmask, _ = detect_cosmics(
            sci_data,
            inmask=inmask,
            invar=variance,
            satlevel=saturation_level * gain,  # astroscrappy compares it with electrons
            gain=gain,
            readnoise=read_noise,
            sigclip=sigclip,
            objlim=objlim,
            niter=niter,
            sepmed=cfg["sepmed"],
            cleantype=cfg["cleantype"],
            fsmode=cfg["fsmode"],
            psffwhm=cfg["psffwhm"],
            psfsize=cfg["psfsize"],
            verbose=False,
        )
        return np.ascontiguousarray(crmask, dtype=bool) & ~star_cores

    psf_fwhm = _fwhm_from_header(header, cfg["psf_fwhm_guess"])
    star_cores = np.zeros(sci_data.shape, dtype=bool)
    if cfg["psf_aware"] and sky_map is not None and bkg_rms_map is not None:
        peaks = _bright_peaks(sci_data, sky_map, bkg_rms_map, existing_mask)
        measured = _fwhm_from_stars(*peaks)
        if measured is None:
            star_cores[_star_like(*peaks)] = True
            star_cores = binary_dilation(star_cores, _TOUCHING)
        else:
            psf_fwhm = min(psf_fwhm, measured)

    def without_stars(mask):
        return _apply_psf_protection(mask, sci_data, psf_fwhm, gain, read_noise, bkg_rms_map, sky_map)

    crmask = np.zeros(sci_data.shape, dtype=bool)
    if primary_niter > 0:
        try:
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
                faint_raw = lacosmic(
                    existing_mask | crmask,
                    faint_cfg["sigclip"],
                    objlim * faint_cfg["objlim_boost"],
                    faint_cfg["niter"],
                )
                if cfg["psf_aware"] and psf_fwhm < _UNDERSAMPLED_FWHM:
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
