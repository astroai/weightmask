"""Science pipeline: per-image mask/weight generation."""

import time as _time
from contextlib import contextmanager
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from . import MASK_DTYPE, QUALITY_BITS
from .background import estimate_background, sky_to_mesh
from .bad import compute_flat_bad_mask, detect_bad_columns, detect_blanked_pixels, detect_non_illuminated
from .config import resolve_config
from .cosmics import detect_cosmic_rays
from .objects import detect_objects
from .satur import detect_saturated_pixels, grow_bleed_trails
from .streaks import detect_streaks
from .variance import (
    amplifier_gain_map,
    amplifier_offsets,
    amplifier_sections,
    calculate_inverse_variance,
    level_amplifiers,
)
from .weight import generate_weight_and_confidence


@contextmanager
def _timed(store: dict, key: str):
    """Accumulate wall-clock seconds for one pipeline stage (stdlib only)."""
    t0 = _time.perf_counter()
    try:
        yield
    finally:
        store[key] = float(store.get(key, 0.0)) + (_time.perf_counter() - t0)


def _format_sky_output(sky_map, output_params, mesh_box):
    if output_params["sky_format"].lower() != "mesh":
        return sky_map, {}
    if mesh_box is None:
        print("    WARNING: sky_format=mesh but this sky is not the spline of a SEP mesh; writing the full sky map.")
        return sky_map, {}
    sky_out, sky_cards = sky_to_mesh(sky_map, mesh_box)
    print(f"    Sky mesh product: {sky_out.shape} (box={mesh_box})")
    return sky_out, sky_cards


def _header_candidates(header, key_cfg):
    """Yield ``(keyword, value)`` for each configured keyword present in ``header``.

    ``key_cfg`` is one keyword or a list/tuple tried in order. Non-string and
    empty keywords are skipped, and any failed read counts as absent, so a
    malformed or absent header yields nothing rather than aborting the run.
    """
    keys = key_cfg if isinstance(key_cfg, (list, tuple)) else [key_cfg]
    get = getattr(header, "get", None)
    for key in keys:
        if not isinstance(key, str) or not key:
            continue
        try:
            value = get(key, None) if callable(get) else None
        except (TypeError, AttributeError, KeyError):
            value = None
        if value is None:
            try:
                if key in header:
                    value = header[key]
            except (TypeError, AttributeError, KeyError):
                value = None
        if value is not None:
            yield key, value


def _first_present_keyword(header, key_cfg):
    """Keyword name that ``_header_lookup`` would read, or None."""
    return next((key for key, _value in _header_candidates(header, key_cfg)), None)


def _fill_from_surroundings(values, known, target, sigma):
    """``values`` with each ``target`` pixel replaced by the Gaussian-weighted mean of the ``known`` ones.

    The kernel is a mesh box wide, so sums over blocks of ``sigma / 16`` pixels
    carry it to well under 1% of the sky's own variation, without a full-frame
    smoothing. A pixel no known one reaches keeps its value.
    """
    filled = np.array(values, copy=True)
    step = max(1, int(sigma // 16))
    rows, cols = (np.arange(0, size, step) for size in values.shape)

    def smooth(plane):
        blocks = np.add.reduceat(np.add.reduceat(plane, rows, axis=0, dtype=np.float64), cols, axis=1)
        return gaussian_filter(blocks, sigma=sigma / step, mode="nearest")

    pixels = np.nonzero(target)
    at = [(index + 0.5) / step - 0.5 for index in pixels]
    weights = map_coordinates(smooth(known), at, order=1, mode="nearest") / step**2
    totals = map_coordinates(smooth(np.where(known, values, 0.0)), at, order=1, mode="nearest") / step**2
    reached = weights > 1e-6
    filled[tuple(index[reached] for index in pixels)] = totals[reached] / weights[reached]
    return filled


def _detection_background_views(sky_cal, rms_cal, candidate_mask, mesh_box):
    """Build detector-only sky/RMS views from calibrated maps."""
    support = np.asarray(candidate_mask, dtype=bool)
    if not np.any(support):
        return np.array(sky_cal, copy=True), np.array(rms_cal, copy=True)
    sigma = max(float(mesh_box), 1.0)
    outside = ~support & np.isfinite(sky_cal)
    sky_det = _fill_from_surroundings(sky_cal, outside, support, sigma)
    measured = np.isfinite(rms_cal) & (rms_cal > 0)
    invalid_rms = support & ~measured
    if not np.any(invalid_rms):
        return sky_det, np.array(rms_cal, copy=True)
    return sky_det, _fill_from_surroundings(rms_cal, outside & measured, invalid_rms, sigma)


def _header_lookup(header, key_cfg, default):
    """First-present header value for a str-or-list keyword config, else default."""
    return next((value for _key, value in _header_candidates(header, key_cfg)), default)


def _in_electrons(header):
    """Whether ``BUNIT`` gives the pixels in electrons, or in electrons per second."""
    unit = str(_header_lookup(header, "BUNIT", "")).split("/")[0].strip().lower()
    return unit in ("electron", "electrons", "e-")


def header_gain_read_noise(header, variance_cfg):
    """Gain (e-/ADU) and read noise (e-) from the header, else the configured defaults.

    ``variance_cfg`` is the resolved ``variance`` section. A present but
    unusable header value (non-numeric, non-finite, gain <= 0, read noise < 0)
    falls back to the default with a warning. Pixels in electrons have a gain of 1,
    whatever that of the detector was. So do electrons per second: the photon noise of
    the sources is then overrated, which only makes the cosmic-ray search more careful there.
    """
    gain_raw = _header_lookup(header, variance_cfg["gain_keyword"], variance_cfg["default_gain"])
    if _in_electrons(header):
        gain_raw = 1.0
    rdnoise_raw = _header_lookup(header, variance_cfg["rdnoise_keyword"], variance_cfg["default_rdnoise"])
    try:
        gain = float(gain_raw)
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("gain must be finite and positive")
    except (ValueError, TypeError):
        gain = float(variance_cfg["default_gain"])
        print(f"  WARNING: GAIN header value {gain_raw!r} is invalid; using default {gain}.")
    try:
        read_noise_e = float(rdnoise_raw)
        if not np.isfinite(read_noise_e) or read_noise_e < 0:
            raise ValueError("read noise must be finite and non-negative")
    except (ValueError, TypeError):
        read_noise_e = float(variance_cfg["default_rdnoise"])
        print(f"  WARNING: RDNOISE header value {rdnoise_raw!r} is invalid; using default {read_noise_e}.")
    return gain, read_noise_e


def effective_tile_size(tile_size: int, shape) -> int:
    min_dim = min(shape)
    return min(max(16, tile_size), max(16, min_dim // 2), min_dim)


def process_image(
    sci_data_full: np.ndarray,
    sci_hdr: dict,
    flat_data_full: Optional[np.ndarray],
    config: dict,
    tile_size: int = 1024,
    bad_mask: Optional[np.ndarray] = None,
    badpix_mask: Optional[np.ndarray] = None,
    detector_prior: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Processes a single Science image to generate all mask and map products.

    Pixels masked in a NumPy masked array of the science or the flat become ``BAD``,
    like those of ``badpix_mask``.

    Raises ``ValueError`` for inconsistent inputs, ``RuntimeError`` when no
    background estimator succeeds, and ``StageFailure`` from failed stages.
    """
    config = resolve_config(config)
    hdu_start_time = _time.time()
    variance_cfg = config["variance"]
    streak_cfg = config["streak_masking"]
    masked_inputs = [np.ma.getmaskarray(data) for data in (sci_data_full, flat_data_full) if np.ma.is_masked(data)]
    sci_data_full = np.asarray(sci_data_full)
    if sci_data_full.ndim != 2 or sci_data_full.size == 0:
        raise ValueError("science data must be a nonempty 2-D image")
    if min(sci_data_full.shape) < 8:
        raise ValueError(f"science data of {sci_data_full.shape} pixels is too small; each side needs at least 8")
    saturation_data = sci_data_full
    # The C code behind SEP and astroscrappy takes writable arrays only.
    sci_data_full = np.require(sci_data_full, dtype=np.float32, requirements=["C", "A", "W"])
    sci_shape = sci_data_full.shape
    detector_prior_array = None
    if detector_prior is not None:
        detector_prior_array = np.asarray(detector_prior, dtype=bool)
        if detector_prior_array.shape != sci_shape:
            raise ValueError("detector prior shape must match science data")
    using_unit_flat = True
    eff_tile = effective_tile_size(tile_size, sci_shape)
    if flat_data_full is not None:
        using_unit_flat = False
        if flat_data_full.shape != sci_shape:
            raise ValueError("flat shape must match science data")
        flat_data_full = np.require(flat_data_full, dtype=np.float32, requirements=["C", "A", "W"])
    else:
        print("  INFO: No flat field provided, assuming flat = 1.0.")
        flat_data_full = np.ones_like(sci_data_full, dtype=np.float32)

    if bad_mask is not None:
        bad_mask = np.asarray(bad_mask, dtype=bool)
        if bad_mask.shape != sci_shape:
            raise ValueError("bad mask shape must match science data")
    if badpix_mask is not None:
        badpix_mask = np.asarray(badpix_mask, dtype=bool)
        if badpix_mask.shape != sci_shape:
            raise ValueError("badpix mask shape must match science data")
    for masked in masked_inputs:
        badpix_mask = masked if badpix_mask is None else badpix_mask | masked

    # --- 0. Initial Setup ---
    final_mask_int = np.zeros(sci_shape, dtype=MASK_DTYPE)
    header_info: dict = {}
    timings: dict = {}
    header_info["timings"] = timings

    # Initialize individual masks
    sat_mask = np.zeros(sci_shape, dtype=bool)
    cr_mask = np.zeros(sci_shape, dtype=bool)
    obj_mask = np.zeros(sci_shape, dtype=bool)
    streak_mask = np.zeros(sci_shape, dtype=bool)
    nodata_mask = np.zeros(sci_shape, dtype=bool)

    print("  (1/7) Processing Bad Pixel mask...")
    with _timed(timings, "bad_flat"):
        if bad_mask is None:
            bad_mask = np.zeros(sci_shape, dtype=bool)
            if not using_unit_flat:
                # Compute flat bad mask ONCE for the full HDU (replaces per-tile + cache)
                print("    Computing flat bad-pixel mask (full HDU)...")
                flat_bad_mask = compute_flat_bad_mask(flat_data_full, config["flat_masking"], eff_tile)
                bad_mask |= flat_bad_mask
            else:
                print("  Skipping flat bad-pixel detection (using unit flat).")
        if badpix_mask is not None:
            bad_mask = bad_mask | badpix_mask
        nodata_mask = ~np.isfinite(sci_data_full) | detect_non_illuminated(sci_shape, sci_hdr)
        nodata_mask |= detect_blanked_pixels(sci_data_full, config["no_data"], nodata_mask | bad_mask)
        n_nodata = int(np.count_nonzero(nodata_mask))
        if n_nodata:
            print(f"    Masking {n_nodata} non-finite, non-illuminated or blanked pixels NO_DATA.")
    final_mask_int[bad_mask] |= QUALITY_BITS["BAD"]
    final_mask_int[nodata_mask] |= QUALITY_BITS["NO_DATA"]

    print("  (1.1/7) Detecting saturation on the full image...")
    sat_cfg = config["saturation"]
    with _timed(timings, "saturation"):
        saturation_level, sat_method_used, sat_mask = detect_saturated_pixels(saturation_data, sci_hdr, sat_cfg)
    del saturation_data
    final_mask_int[sat_mask] |= QUALITY_BITS["SAT"]
    header_info["SAT_LVL"], header_info["SAT_METH"] = saturation_level, sat_method_used

    # --- Full Image Processing Steps ---
    interim_mask_bool = final_mask_int > 0
    offsets = amplifier_offsets(sci_data_full, sci_hdr, interim_mask_bool)
    if offsets is not None:
        sci_data_full = sci_data_full - offsets
    sep_bg_cfg = config["sep_background"]
    # Calculate preliminary background RMS for CR and Bleed masking
    print("  Calculating preliminary background RMS...")
    with _timed(timings, "background_prelim"):
        prelim_bkg_map, prelim_bkg_rms = estimate_background(
            sci_data_full, interim_mask_bool, sep_bg_cfg, no_data=nodata_mask
        )
    if prelim_bkg_map is None:
        raise RuntimeError("background estimation failed")

    # --- 1.5 Bleed Trail (Blooming) Masking ---
    with _timed(timings, "bleed"):
        if sat_cfg["mask_bleed_trails"]:
            print("  (1.5/7) Growing Bleed Trails for saturated stars...")
            sat_mask_full = grow_bleed_trails(sci_data_full, sat_mask, prelim_bkg_map, prelim_bkg_rms, sat_cfg)
            new_bleed_pixels = sat_mask_full & ~sat_mask
            sat_mask |= new_bleed_pixels
            final_mask_int[new_bleed_pixels] |= QUALITY_BITS["SAT"]
            interim_mask_bool |= new_bleed_pixels
            print(f"      Added {np.count_nonzero(new_bleed_pixels)} bleed trail pixels.")

    # --- 1.6 Bad Columns That Only the Sky Shows ---
    with _timed(timings, "bad_columns"):
        bad_columns = detect_bad_columns(
            sci_data_full - prelim_bkg_map, prelim_bkg_rms, interim_mask_bool, config["bad_columns"]
        )
    if np.any(bad_columns):
        print(f"      Masked {np.count_nonzero(bad_columns)} pixels of bad columns.")
        bad_mask = bad_mask | bad_columns
        final_mask_int[bad_columns] |= QUALITY_BITS["BAD"]
        interim_mask_bool |= bad_columns

    # --- 2. First-Pass Cosmic Ray Detection ---
    print("  (2/7) Running first-pass Cosmic Ray detection...")
    cosmic_cfg = config["cosmic_ray"]
    gain, read_noise_e = header_gain_read_noise(sci_hdr, variance_cfg)
    with _timed(timings, "cosmics"):
        cr_add_mask = detect_cosmic_rays(
            sci_data_full,
            interim_mask_bool,
            saturation_level,
            gain,
            read_noise_e,
            cosmic_cfg,
            bkg_rms_map=prelim_bkg_rms,
            sky_map=prelim_bkg_map,
            header=sci_hdr,
        )
    cr_mask |= cr_add_mask
    final_mask_int[cr_add_mask] |= QUALITY_BITS["CR"]
    interim_mask_bool |= cr_add_mask
    print(f"      Masked {np.count_nonzero(cr_add_mask)} new CR pixels.")

    # --- 3. Iterative Background and Object Detection ---
    print("  (3/7) Starting iterative Background/Object detection...")
    object_cfg = config["sep_objects"]
    iterations = sep_bg_cfg["iterations"]
    baseline_object_mask = np.zeros(sci_shape, dtype=bool)
    elongated_mask = np.zeros(sci_shape, dtype=bool)
    handoff_enabled = object_cfg["handoff_elongated_to_streak"]
    bg_diag: dict = {}
    last_bg_mask = None
    last_bkg_map = None
    last_bkg_rms_map = None
    with _timed(timings, "bgobj_loop"):
        for i in range(iterations):
            print(f"    Iteration {i + 1}/{iterations}...")
            total_mask_for_bg = interim_mask_bool | baseline_object_mask
            with _timed(timings, f"bg_iter_{i}"):
                # Reusing the preliminary background here would be wrong: it was
                # estimated with the pre-bleed/pre-CR mask, and iteration 0 masks
                # out the bleed and cosmic-ray pixels found since.
                bkg_map, bkg_rms_map = estimate_background(
                    sci_data_full, total_mask_for_bg, sep_bg_cfg, diagnostics=bg_diag, no_data=nodata_mask
                )
            if bkg_map is None:
                raise RuntimeError("background estimation failed")
            data_sub = sci_data_full - bkg_map
            with _timed(timings, f"obj_iter_{i}"):
                new_obj_add_mask, handoff = detect_objects(data_sub, bkg_rms_map, total_mask_for_bg, object_cfg)
            last_bg_mask = total_mask_for_bg
            last_bkg_map, last_bkg_rms_map = bkg_map, bkg_rms_map
            elongated_mask |= handoff
            baseline_object_mask |= new_obj_add_mask | handoff
            if np.count_nonzero(new_obj_add_mask) == 0 and i > 0:
                print("      No new objects found, ending iteration.")
                break

    baseline_object_mask &= ~interim_mask_bool
    elongated_mask &= baseline_object_mask
    ordinary_object_mask = baseline_object_mask & ~elongated_mask
    final_mask_int[baseline_object_mask] |= QUALITY_BITS["DETECTED"]
    print(f"      Masked {np.count_nonzero(baseline_object_mask)} DETECTED pixels total.")
    # --- 4. Final Sky Maps and Object Mask ---
    print("  (4/7) Finalizing sky maps and object mask...")
    final_full_mask = interim_mask_bool | baseline_object_mask
    with _timed(timings, "background_final"):
        if last_bg_mask is not None and np.array_equal(final_full_mask, last_bg_mask):
            print("  Reusing iteration background (mask unchanged)...")
            sky_map, final_bkg_rms_map = last_bkg_map, last_bkg_rms_map
        else:
            sky_map, final_bkg_rms_map = estimate_background(
                sci_data_full, final_full_mask, sep_bg_cfg, diagnostics=bg_diag, no_data=nodata_mask
            )
    if sky_map is None:
        raise RuntimeError("background estimation failed")

    # --- 5. Inverse Variance Map ---
    print("  (5/7) Calculating inverse variance map...")
    gain_map = None if _in_electrons(sci_hdr) else amplifier_gain_map(sci_hdr, sci_shape, gain)
    if gain_map is not None:
        header_info["GAIN_SRC"] = "GAINA+GAINB"
    elif _in_electrons(sci_hdr):
        header_info["GAIN_SRC"] = "BUNIT"
    else:
        header_info["GAIN_SRC"] = _first_present_keyword(sci_hdr, variance_cfg["gain_keyword"])
    variance_flat, variance_gain = flat_data_full, gain if gain_map is None else gain_map
    # ``rms_map`` never reads the flat, so there is no step to take out of it.
    flat_in_use = not using_unit_flat and variance_cfg["method"] != "rms_map"
    amplifiers = amplifier_sections(sci_hdr, sci_shape) if flat_in_use else None
    with _timed(timings, "variance"):
        if amplifiers is not None:
            # The gain map goes into the flat, so that one gain is left whatever the variance method.
            variance_flat = level_amplifiers(flat_data_full * (variance_gain / gain), amplifiers, bad_mask)
            variance_gain = gain
        inv_variance_map = calculate_inverse_variance(
            variance_cfg,
            sky_map,
            variance_flat,
            final_bkg_rms_map,
            variance_gain,
            read_noise_e,
            sci_data=sci_data_full,
            obj_mask=final_full_mask,
        )
    # --- 6. Streak Detection ---
    print("  (6/7) Detecting streaks...")
    with _timed(timings, "streaks"):
        if streak_cfg["enable"]:
            sky_det, rms_det = sky_map, final_bkg_rms_map
            effective_box = bg_diag.get("box_size")
            if handoff_enabled and effective_box is not None:
                sky_det, rms_det = _detection_background_views(
                    sky_map, final_bkg_rms_map, elongated_mask, effective_box
                )
            data_sub = sci_data_full - sky_det
            streak_exclude = interim_mask_bool | ordinary_object_mask
            if detector_prior_array is not None:
                streak_exclude = streak_exclude | detector_prior_array
            streak_add_mask, header_info["streaks"] = detect_streaks(data_sub, rms_det, streak_exclude, streak_cfg)
            if detector_prior_array is not None:
                streak_add_mask = streak_add_mask & ~detector_prior_array
            accepted = streak_add_mask & elongated_mask & ~ordinary_object_mask
            if np.any(accepted):
                detected_bit = np.asarray(
                    ~int(QUALITY_BITS["DETECTED"]) & np.iinfo(final_mask_int.dtype).max, dtype=final_mask_int.dtype
                )
                final_mask_int[accepted] &= detected_bit
            streak_mask |= streak_add_mask
            final_mask_int[streak_add_mask] |= QUALITY_BITS["STREAK"]
            final_full_mask |= streak_add_mask
            print(f"      Masked {np.count_nonzero(streak_add_mask)} new STREAK pixels.")

    accepted = streak_mask & elongated_mask & ~ordinary_object_mask
    final_detected = ordinary_object_mask | (elongated_mask & ~accepted)
    final_mask_int[final_detected] |= QUALITY_BITS["DETECTED"]
    obj_mask |= final_detected

    # --- 7. Generate Final Weight and Confidence Maps ---
    print("  (7/7) Generating final weight and confidence maps...")
    with _timed(timings, "weight_confidence"):
        weight_map, confidence_map, contract_product = generate_weight_and_confidence(
            inv_variance_map, final_mask_int, config
        )

    # Sky *output* product (internal sky_map above stays full-res for variance/streaks).
    if offsets is not None:
        sky_map = sky_map + offsets
    with _timed(timings, "sky_mesh"):
        # The step between two amplifiers has no place between the nodes of a mesh.
        mesh_box = bg_diag.get("box_size") if offsets is None else None
        sky_out, sky_cards = _format_sky_output(sky_map, config["output_params"], mesh_box)
    header_info["sky_cards"] = sky_cards
    header_info["contract_product"] = contract_product

    header_info["individual_masks"] = {
        "bad": bad_mask,
        "sat": sat_mask,
        "cr": cr_mask,
        "obj": obj_mask,
        "streak": streak_mask,
        "nodata": nodata_mask,
    }

    hdu_elapsed = _time.time() - hdu_start_time
    timings["hdu_total"] = float(hdu_elapsed)
    _top = sorted(
        (
            (k, v)
            for k, v in timings.items()
            if k != "hdu_total" and not k.startswith("bg_iter_") and not k.startswith("obj_iter_")
        ),
        key=lambda kv: kv[1],
        reverse=True,
    )[:3]
    _top_str = " ".join(f"{k}:{v:.1f}s" for k, v in _top)
    print(f"--- Image processed in {hdu_elapsed:.2f} seconds --- top={_top_str}")
    return (
        contract_product.quality_mask,
        contract_product.inverse_variance,
        weight_map,
        confidence_map,
        sky_out,
        header_info,
    )
