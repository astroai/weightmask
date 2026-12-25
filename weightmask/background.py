import warnings

import numpy as np
import sep
from astropy.stats import mad_std
from scipy import linalg
from scipy.interpolate import CubicSpline
from scipy.ndimage import distance_transform_edt, gaussian_filter, median_filter, minimum_filter

from .config import section_config

__all__ = [
    "sky_to_mesh",
    "reconstruct_sky_mesh",
    "parse_sky_mesh_header",
    "reconstruct_sky_from_header",
]


def _estimate_global_sep(sci_data, mask):
    """Estimate a single global background using a single SEP box."""
    try:
        sci_data, mask = (np.require(data, requirements=["C", "A", "W"]) for data in (sci_data, mask))
        bkg = sep.Background(sci_data, mask=mask, bw=sci_data.shape[1], bh=sci_data.shape[0])
        if np.isclose(bkg.globalback, 0.0) and np.any(~mask):
            return None, None
        bkg_map = np.full(sci_data.shape, bkg.globalback, dtype=np.float32)
        bkg_rms_map = np.full(sci_data.shape, bkg.globalrms, dtype=np.float32)
        return bkg_map, bkg_rms_map
    except Exception as e:
        warnings.warn(
            f"Global SEP fallback failed: {e}. Trying robust median.",
            RuntimeWarning,
        )
        return None, None


def _check_and_fix_edge_artifacts(bkg_map, sci_data_shape, edge_thresh):
    """Check for edge artifacts and apply smoothing if necessary."""
    edge_width = 50
    h, w = sci_data_shape
    if h <= 2 * edge_width or w <= 2 * edge_width:
        return bkg_map
    edge_regions = [
        bkg_map[:edge_width, :],
        bkg_map[-edge_width:, :],
        bkg_map[:, :edge_width],
        bkg_map[:, -edge_width:],
    ]
    center_median = np.nanmedian(bkg_map[edge_width:-edge_width, edge_width:-edge_width])
    for edge_region in edge_regions:
        edge_median = np.nanmedian(edge_region)
        if np.isfinite(edge_median) and np.isfinite(center_median) and abs(edge_median - center_median) > edge_thresh:
            bkg_map = gaussian_filter(bkg_map, sigma=2.0)
            print(f"    Applied Gaussian smoothing to reduce edge artifacts (edge-center diff > {edge_thresh}).")
            break
    return bkg_map


def _fill_rms_dips(bkg_rms_map, box):
    """``bkg_rms_map`` with SEP's spline kept from dipping between the nodes of its mesh, in place.

    Beside a box with a far larger RMS (an overscan, the core of a nebula) the spline swings below half
    of the smallest node around, even below 0. Such a pixel gets that node's value. Where a node itself
    is 0 the RMS was not measured, and nothing is filled.
    """
    rows, cols = (_mesh_node_coords((size - 1) // box + 1, size, box).astype(np.intp) for size in bkg_rms_map.shape)
    floor = minimum_filter(bkg_rms_map[np.ix_(rows, cols)], 3, mode="nearest")
    floor = np.repeat(np.repeat(floor, box, axis=0), box, axis=1)[: bkg_rms_map.shape[0], : bkg_rms_map.shape[1]]
    dips = bkg_rms_map < 0.5 * floor
    if np.any(dips):
        print(f"    Filled {np.count_nonzero(dips)} pixels where the background RMS map dips between its boxes.")
        bkg_rms_map[dips] = floor[dips]
    return bkg_rms_map


def _estimate_sep_tiered(sci_data, mask, box_size, filter_size, max_box_size, edge_thresh):
    """Estimate background using SEP with tiered retries.

    Returns ``(bkg_map, bkg_rms_map, box_used)``; ``box_used`` is None on failure.
    """
    # SEP refuses read-only arrays (memory maps, arrays of other libraries): "W" copies those.
    sci_contig = np.require(sci_data, dtype=np.float32, requirements=["C", "A", "W"])
    mask_contig = np.require(mask, dtype=np.bool_, requirements=["C", "A", "W"]) if mask is not None else None
    current_box = box_size
    attempt = 0
    while current_box <= max_box_size:
        try:
            if attempt > 0:
                print(f"    Retrying SEP with larger box size: {current_box}")

            bkg = sep.Background(
                sci_contig,
                mask=mask_contig,
                bw=current_box,
                bh=current_box,
                fw=filter_size,
                fh=filter_size,
                maskthresh=0.0,
            )
            if bkg.globalback == 0 and bkg.globalrms == 1:
                # What SEP returns, without an error, when more than half of every box is masked.
                raise RuntimeError("more than half of every box is masked")
            bkg_map = bkg.back()
            bkg_rms_map = _fill_rms_dips(bkg.rms(), current_box)
            print(f"    SEP background global RMS: {bkg.globalrms:.3f} (box={current_box})")

            bkg_map = _check_and_fix_edge_artifacts(bkg_map, sci_data.shape, edge_thresh)
            return bkg_map, bkg_rms_map, int(current_box)

        except Exception as e:
            next_box = current_box * 2
            if next_box > max_box_size:
                warnings.warn(
                    f"All SEP background retries failed: {e}. Falling back to robust global median.",
                    RuntimeWarning,
                )
                break
            current_box = next_box
            attempt += 1
    return None, None, None


def _estimate_robust_median(sci_data, mask, method, kernel_size):
    """Estimate background using median filter or robust median fallback."""
    try:
        if method == "robust_median_fallback":
            print("    Using robust global median fallback.")
            kernel_size = 0
        else:
            print(f"    Using median filter with kernel size: {kernel_size}")

        if kernel_size > 0:
            valid = (~mask) & np.isfinite(sci_data)
            if not np.any(valid):
                return None, None
            filter_data = sci_data
            if not np.all(valid):
                nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
                filter_data = sci_data[tuple(nearest)]
            bkg_map = median_filter(filter_data, size=kernel_size)
        else:
            valid_data = sci_data[~mask] if np.any(~mask) else sci_data
            step = max(1, valid_data.size // 100000)
            bkg_val = np.nanmedian(valid_data.ravel()[::step])
            bkg_map = np.full(sci_data.shape, bkg_val, dtype=np.float32)

        data_sub = sci_data - bkg_map
        valid_sub = data_sub[~mask] if np.any(~mask) else data_sub
        step_sub = max(1, valid_sub.size // 100000)
        global_rms = mad_std(valid_sub.ravel()[::step_sub], ignore_nan=True)
        bkg_rms_map = np.full(sci_data.shape, global_rms, dtype=np.float32)
        print(f"    Final RMS (mad_std): {global_rms:.3f}")
        return bkg_map, bkg_rms_map

    except Exception as e:
        warnings.warn(f"Final background fallback failed: {e}", RuntimeWarning)
        return None, None


def _estimate_smooth_surface(sci_data, mask):
    """Estimate a smooth low-order background surface for gradient-dominated fields."""
    valid = np.isfinite(sci_data) & (~mask)
    if np.count_nonzero(valid) < 100:
        return None, None

    y_idx, x_idx = np.indices(sci_data.shape, dtype=np.float32)
    sample_y = y_idx[valid]
    sample_x = x_idx[valid]
    sample_v = sci_data[valid].astype(np.float32)
    step = max(1, sample_v.size // 100000)
    sample_y = sample_y[::step]
    sample_x = sample_x[::step]
    sample_v = sample_v[::step]

    x_norm = (sample_x - 0.5 * (sci_data.shape[1] - 1)) / max(float(sci_data.shape[1]), 1.0)
    y_norm = (sample_y - 0.5 * (sci_data.shape[0] - 1)) / max(float(sci_data.shape[0]), 1.0)
    design = np.column_stack(
        [
            np.ones_like(x_norm),
            x_norm,
            y_norm,
            x_norm * y_norm,
            x_norm**2,
            y_norm**2,
        ]
    )
    try:
        coeffs, *_ = linalg.lstsq(design, sample_v)
    except Exception as e:
        warnings.warn(f"Smooth-surface background fit failed: {e}", RuntimeWarning)
        return None, None

    full_x = (x_idx - 0.5 * (sci_data.shape[1] - 1)) / max(float(sci_data.shape[1]), 1.0)
    full_y = (y_idx - 0.5 * (sci_data.shape[0] - 1)) / max(float(sci_data.shape[0]), 1.0)
    bkg_map = (
        coeffs[0]
        + coeffs[1] * full_x
        + coeffs[2] * full_y
        + coeffs[3] * full_x * full_y
        + coeffs[4] * full_x**2
        + coeffs[5] * full_y**2
    ).astype(np.float32)
    residual = sci_data - bkg_map
    valid_resid = residual[valid]
    step_r = max(1, valid_resid.size // 100000)
    global_rms = mad_std(valid_resid[::step_r], ignore_nan=True)
    if not np.isfinite(global_rms) or global_rms <= 0:
        global_rms = float(np.nanstd(valid_resid))
    bkg_rms_map = np.full(sci_data.shape, global_rms, dtype=np.float32)
    print(f"    Smooth-surface fallback RMS: {global_rms:.3f}")
    return bkg_map, bkg_rms_map


def _auto_box_size(sci_data_shape, mask_fraction, cfg_box):
    """Choose a background box size from image scale and crowding."""
    min_dim = min(sci_data_shape)
    auto = max(32, min(256, int(round(min_dim / 8.0))))
    if mask_fraction > 0.5:
        auto = min(512, auto * 2)
    # Config box is a ceiling: small detectors scale down to 64/32 automatically.
    return max(16, min(auto, cfg_box))


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer")
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _sky_mesh_shape(shape, box):
    try:
        dimensions = tuple(shape)
    except TypeError as exc:
        raise ValueError("Sky output shape must contain exactly two positive integers") from exc
    if len(dimensions) != 2:
        raise ValueError("Sky output shape must contain exactly two positive integers")
    h = _positive_int(dimensions[0], "Sky output height")
    w = _positive_int(dimensions[1], "Sky output width")
    box = _positive_int(box, "Sky mesh box size")
    return (h, w), ((h - 1) // box + 1, (w - 1) // box + 1), box


def validated_sky_mesh(mesh, shape, box):
    shape, expected_shape, box = _sky_mesh_shape(shape, box)
    try:
        data = np.asarray(mesh)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sky mesh data must be a finite two-dimensional numeric array") from exc
    if data.ndim != 2:
        raise ValueError(f"Sky mesh data must be two-dimensional, got rank {data.ndim}")
    try:
        data = np.ascontiguousarray(data, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sky mesh data must be numeric") from exc
    if not np.all(np.isfinite(data)):
        raise ValueError("Sky mesh data must contain only finite values")
    if data.shape != expected_shape:
        raise ValueError(f"Sky mesh shape {data.shape} does not match expected shape {expected_shape}")
    return data, shape, box


def _mesh_node_coords(n, size, box):
    """SEP node abscissae ``(k + 0.5) * box``, clipped to ``[0, size-1]``."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return np.clip(np.rint((np.arange(n) + 0.5) * box), 0, max(size - 1, 0))


def sky_to_mesh(sky_map, box):
    """Downsample full-res sky to SEP mesh nodes + FITS rebuild cards.

    ``n = (size - 1) // box + 1`` nodes at clipped ``(k + 0.5) * box``.
    Returns ``(mesh_float32, cards_dict)``.
    """
    try:
        source = np.asarray(sky_map)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sky map must be a finite two-dimensional numeric array") from exc
    if source.ndim != 2:
        raise ValueError(f"Sky map must be two-dimensional, got rank {source.ndim}")
    try:
        arr = np.ascontiguousarray(source, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sky map must be numeric") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sky map must contain only finite values")
    (h, w), (ny, nx), box = _sky_mesh_shape(arr.shape, box)
    yi = _mesh_node_coords(ny, h, box).astype(np.intp)
    xi = _mesh_node_coords(nx, w, box).astype(np.intp)
    mesh = arr[np.ix_(yi, xi)]
    cards = {"SKYMESH": True, "MESHBW": box, "MESHBH": box, "SKYH": h, "SKYW": w}
    return np.ascontiguousarray(mesh, dtype=np.float32), cards


def reconstruct_sky_mesh(mesh, shape, box):
    """Rebuild full-res sky from mesh (SEP node phase + natural cubic)."""
    # scipy CubicSpline rather than SEP's C bicubic; agree to sub-ADU on MegaPrime.
    # Swap back to a SEP port if bit-identical back() is ever required.
    m, (h, w), box = validated_sky_mesh(mesh, shape, box)
    ny, nx = m.shape
    if ny == 1 and nx == 1:
        return np.full((h, w), float(m[0, 0]), dtype=np.float32)
    node_y = _mesh_node_coords(ny, h, box)
    node_x = _mesh_node_coords(nx, w, box)
    ys = np.arange(h, dtype=np.float64)
    xs = np.arange(w, dtype=np.float64)
    if ny > 1:
        cols = CubicSpline(node_y, m, bc_type="natural", axis=0)(ys)
    else:
        cols = np.broadcast_to(m, (h, nx)).copy()
    if nx > 1:
        out = CubicSpline(node_x, cols, bc_type="natural", axis=1)(xs)
    else:
        # One node column: there is nothing to interpolate along x, but the
        # result still has to span the full width. Returning `cols` gave
        # (h, 1) and silently wrote a wrong-shaped sky product.
        out = np.repeat(cols, w, axis=1)
    return np.ascontiguousarray(out, dtype=np.float32)


def parse_sky_mesh_header(header):
    """Parse SKYMESH cards into ``((h, w), box)``."""
    if header is None:
        raise ValueError("Header is missing SKYMESH=T (not a sky mesh product)")
    try:
        skymesh = header["SKYMESH"]
    except Exception as e:
        raise ValueError("Header is missing SKYMESH=T (not a sky mesh product)") from e
    if skymesh is not True and str(skymesh).strip().upper() not in ("T", "TRUE", "1"):
        raise ValueError("Header is missing SKYMESH=T (not a sky mesh product)")
    try:
        h = _positive_int(header["SKYH"], "SKYH")
        w = _positive_int(header["SKYW"], "SKYW")
        box_w = _positive_int(header["MESHBW"], "MESHBW")
        box_h = _positive_int(header["MESHBH"], "MESHBH")
    except Exception as e:
        raise ValueError("SKYMESH header requires positive integer SKYH, SKYW, MESHBW, and MESHBH") from e
    if box_w != box_h:
        raise ValueError(f"SKYMESH MESHBW and MESHBH must match, got {box_w} and {box_h}")
    return (h, w), box_w


def reconstruct_sky_from_header(mesh, header):
    """Rebuild full-res sky from a mesh array and its SKYMESH FITS header cards."""
    shape, box = parse_sky_mesh_header(header)
    return reconstruct_sky_mesh(mesh, shape, box)


def _repair_negative_dips(bkg_map, sci_data, bkg_rms_map, mask, sigma, max_frac, diagnostics=None):
    """Nearest-valid fill for unphysical negative-sky interpolation overshoots.

    SEP's mesh interpolation can undershoot below zero next to masked bright
    sources and image edges (measured: 0.2-0.5% of a MegaPrime CCD at -100s of
    ADU while the data sit at +1700). A negative *level* is only repaired when
    the data agree with the repaired sky: the pixel must be inconsistent with
    the map (data far above it) and consistent with the fill (data near
    neighbor sky). Faint regions, blanks, and rms-unknown pixels never qualify.
    """
    data = np.asarray(sci_data, dtype=np.float64)
    guide = np.isfinite(np.asarray(bkg_map, dtype=np.float64))
    candidate = guide & (np.asarray(bkg_map) < 0) & np.isfinite(data) & (~np.asarray(mask, dtype=bool))
    n_cand = int(np.count_nonzero(candidate))
    if n_cand == 0:
        return bkg_map
    frac = n_cand / bkg_map.size
    if not np.isfinite(frac) or frac > max_frac:
        # Around a sky that was subtracted before, half of the map is below 0 and nothing is wrong.
        if np.nanmedian(bkg_map) > np.nanmedian(bkg_rms_map):
            print(f"    WARNING: negative sky over {frac:.1%} of image exceeds repair cap; leaving map as-is.")
        return bkg_map
    rms = np.asarray(bkg_rms_map, dtype=np.float64)
    finite_rms = np.isfinite(rms) & (rms > 0)
    thresh = np.where(finite_rms, sigma * rms, np.nan)
    skymap = np.asarray(bkg_map, dtype=np.float64)
    skymed = np.median(skymap[np.isfinite(skymap)]) if np.any(np.isfinite(skymap)) else np.nan
    invalid = candidate | ~guide
    _, idx = distance_transform_edt(invalid, return_indices=True)
    fill_nn = skymap[tuple(idx)]
    bad_map = (data - skymap) > thresh
    # Tier 1: neighbor fill where the data agree with it.
    accept = candidate & np.isfinite(thresh) & np.isfinite(fill_nn) & bad_map & (np.abs(data - fill_nn) <= thresh)
    # Tier 2: deep interiors whose border fill is still depressed fall back
    # to the global median when the data agree with that instead.
    if np.isfinite(skymed):
        accept2 = candidate & ~accept & np.isfinite(thresh) & bad_map & (np.abs(data - skymed) <= thresh)
    else:
        accept2 = np.zeros_like(candidate, dtype=bool)
    n_bad = int(np.count_nonzero(accept)) + int(np.count_nonzero(accept2))
    if n_bad == 0:
        return bkg_map
    out = skymap.copy()
    out[accept] = fill_nn[accept]
    out[accept2] = skymed
    print(f"    Repaired {n_bad} negative-sky pixels ({n_bad / bkg_map.size:.3%}) via nearest-valid fill.")
    if diagnostics is not None:
        diagnostics["dip_repaired"] = n_bad
    return out.astype(np.asarray(bkg_map).dtype, copy=False)


def estimate_background(sci_data, mask, config, diagnostics=None, no_data=None):
    """Background and background-RMS maps, or ``(None, None)`` on failure.

    ``config`` is the ``sep_background`` section. ``diagnostics``, if given, is
    filled with ``effective_method``, ``fallback``, ``dip_repaired`` and the SEP
    ``box_size`` that built the map (absent when no SEP mesh was used). ``no_data`` marks the
    pixels without a measurement, such as the empty border of a mosaic: they do not count as crowding.
    """
    cfg = section_config("sep_background", config)
    method = cfg["method"]
    print(f"  Estimating background using method: '{method}'")
    if diagnostics is None:
        diagnostics = {}
    diagnostics.pop("box_size", None)

    bkg_map, bkg_rms_map = None, None
    if method == "sep":
        exposed = np.ones(mask.shape, dtype=bool) if no_data is None else ~no_data
        mask_fraction = np.mean(mask[exposed]) if np.any(exposed) else 1.0
        if mask_fraction > cfg["mask_threshold"]:
            print(f"    WARNING: High mask coverage ({mask_fraction:.1%}). Proactively falling back to global mode.")
            bkg_map, bkg_rms_map = _estimate_global_sep(sci_data, mask)
            diagnostics["fallback"] = "global_sep"
            if bkg_map is None:
                print("    Global SEP fallback failed; switching to robust median fallback.")
                method = "robust_median_fallback"
        else:
            box_size = cfg["box_size"]
            if cfg["auto_box_scaling"]:
                box_size = _auto_box_size(sci_data.shape, mask_fraction, box_size)
            bkg_map, bkg_rms_map, used_box = _estimate_sep_tiered(
                sci_data, mask, box_size, cfg["filter_size"], cfg["max_box_size"], cfg["edge_artifact_thresh"]
            )
            if used_box is not None:
                diagnostics["box_size"] = used_box
            if bkg_map is None:
                print("    SEP tiered retries failed; switching to robust median fallback.")
                method = "robust_median_fallback"

    if method in ("robust_median_fallback", "median_filter"):
        bkg_map, bkg_rms_map = _estimate_robust_median(sci_data, mask, method, cfg["median_kernel_size"])
        diagnostics.pop("box_size", None)
        if bkg_map is None and cfg["smooth_surface_fallback"]:
            bkg_map, bkg_rms_map = _estimate_smooth_surface(sci_data, mask)
            method = "smooth_surface"

    if bkg_rms_map is not None:
        invalid = ~np.isfinite(bkg_rms_map) | (bkg_rms_map <= 0)
        if np.any(invalid):
            bkg_rms_map = np.where(~invalid, bkg_rms_map, np.inf)

    if bkg_map is not None and bkg_rms_map is not None and cfg["dip_repair_enable"]:
        bkg_map = _repair_negative_dips(
            bkg_map, sci_data, bkg_rms_map, mask, cfg["dip_repair_sigma"], cfg["dip_repair_max_fraction"], diagnostics
        )

    diagnostics["effective_method"] = method
    return bkg_map, bkg_rms_map
