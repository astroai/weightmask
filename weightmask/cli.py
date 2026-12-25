#!/usr/bin/env python3
"""
WeightMask CLI using fitsio instead of astropy.io.fits for better performance with MEF files.
"""

import argparse
import os
import sys
import time
from collections import Counter
from typing import Optional

import fitsio
import numpy as np
import yaml

from . import __version__
from .config import clean_config_dict, resolve_config
from .errors import StageFailure
from .mef import process_all_hdus
from .persistence import PersistenceProfileAccumulator
from .utils import extract_hdu_spec, image_hdus, paths_alias


def validate_fits_file(file_path: str) -> bool:
    """Validate that a file is a proper FITS file."""
    try:
        with fitsio.FITS(file_path, "r") as f:
            if len(f) == 0:
                print(f"ERROR: FITS file {file_path} appears to be empty.")
                return False
            return True
    except OSError as e:
        print(f"ERROR: Cannot open FITS file {file_path}: {e}")
        return False


def parse_arguments(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        # Pinned so `--version` and the usage line read the same whether invoked
        # as the `weightmask` console script or via `python -m weightmask.cli`,
        # which would otherwise report prog "cli.py". Matches the prog that
        # reconstruct_sky already sets.
        prog="weightmask",
        description=(
            "Build weight, mask, inverse-variance, and sky maps for astronomical "
            "FITS/MEF images. The bundled configuration is used unless --config overrides it."
        ),
        epilog=(
            "Examples:\n"
            "  weightmask science.fits --config weightmask.yml --flat_image flat.fits "
            "-o out.weight.fits --output_mask out.mask.fits\n"
            "  weightmask science.fits --config weightmask.yml --output_sky sky.fits "
            "--output_invvar invvar.fits\n"
            "  weightmask-reconstruct-sky sky_mesh.fits -o sky_full.fits\n"
            "\n"
            "Config keys: weightmask.yml is bundled; copy it with "
            "weightmask.config.copy_default_config. Usage: docs/usage.md\n"
            "Mesh skies: weightmask-reconstruct-sky."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    inputs = parser.add_argument_group("Inputs")
    outputs = parser.add_argument_group("Outputs")
    run = parser.add_argument_group("Run")

    inputs.add_argument("input_file", type=str, help="Path to the science FITS/MEF.")
    inputs.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML overrides of the bundled weightmask.yml. If omitted, the bundled defaults are used.",
    )
    inputs.add_argument(
        "--flat_image",
        type=str,
        default=None,
        help="Flat-field FITS/MEF used for BAD pixels and the F² weight term.",
    )
    inputs.add_argument(
        "--dark_image",
        type=str,
        default=None,
        help="Dark frame FITS/MEF. Hot pixels from dark_masking are OR'd into BAD.",
    )
    inputs.add_argument(
        "--badpix_mask",
        type=str,
        default=None,
        help="External keep-map MEF (0 = bad, 1 = good). Zeros are OR'd into BAD.",
    )
    outputs.add_argument(
        "--output_map",
        "-o",
        type=str,
        default=None,
        help=(
            "Primary map (weight or confidence). Default: <input_base>.weight.fits "
            "next to the input, or .weight.fits.fz when output_params.compress "
            "is true."
        ),
    )
    outputs.add_argument(
        "--output_mask",
        type=str,
        default=None,
        help="Combined integer quality mask FITS.",
    )
    outputs.add_argument(
        "--output_invvar",
        type=str,
        default=None,
        help="Inverse-variance FITS (sanitized plane).",
    )
    outputs.add_argument(
        "--output_sky",
        type=str,
        default=None,
        help="Sky FITS (full map or SKYMESH, from output_params.sky_format).",
    )
    outputs.add_argument(
        "--output_weight_raw",
        type=str,
        default=None,
        help="Unnormalized masked inverse variance, if different from the primary map.",
    )
    run.add_argument(
        "--hdu",
        type=int,
        default=None,
        help="HDU index to process. Default: every 2-D image extension.",
    )
    run.add_argument(
        "--individual_masks",
        action="store_true",
        help="Also write per-component mask FITS files.",
    )
    run.add_argument(
        "--persistence",
        nargs="+",
        default=None,
        help=(
            "Other science MEFs of the same detectors. A column or row that is "
            "bright on at least two of them is excluded from STREAK. A single-file "
            "run without this flag does not apply that prior."
        ),
    )
    run.add_argument(
        "--nproc",
        dest="max_workers",
        type=int,
        default=None,
        help=(
            "Max parallel HDU workers (default min(8, ncpu); 0/1 = sequential). "
            "Capped at the number of HDUs being processed."
        ),
    )
    run.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser.parse_args(argv)


def _check_aux_input(value: str, label: str) -> bool:
    """Validate a flat/dark/keep-map path.

    These are matched to the science HDU by index, so an explicit ``[N]`` has
    no meaning: reject it rather than accept and ignore it.
    """
    path, spec = extract_hdu_spec(value)
    if spec is not None:
        print(
            f"ERROR: {label} '{value}' specifies an HDU, which is not supported. "
            f"The {label.lower()} is matched to each science HDU by index."
        )
        return False
    if not os.path.exists(path):
        print(f"ERROR: {label} file not found: {path}")
        return False
    if not validate_fits_file(path):
        print(f"ERROR: {label} file validation failed: {path}")
        return False
    return True


def validate_input_files(args: argparse.Namespace) -> bool:
    # Strip any CFITSIO-style "[N]" before touching the filesystem: the spec
    # is not part of the path, so stat()ing the raw string made the documented
    # `science.fits[1]` form fail with "Input file not found" before the spec
    # was ever parsed.
    input_path, input_spec = extract_hdu_spec(args.input_file)
    if not os.path.exists(input_path):
        print(f"ERROR: Input file not found: {input_path}")
        return False

    if not validate_fits_file(input_path):
        print(f"ERROR: Input file validation failed: {input_path}")
        return False

    if args.flat_image:
        if not _check_aux_input(args.flat_image, "Flat field"):
            return False

    if args.dark_image:
        if not _check_aux_input(args.dark_image, "Dark frame"):
            return False
    if args.badpix_mask:
        if not _check_aux_input(args.badpix_mask, "Bad pixel mask"):
            return False

    for path in args.persistence or []:
        if not os.path.exists(path):
            print(f"ERROR: Persistence exposure not found: {path}")
            return False
        if not validate_fits_file(path):
            print(f"ERROR: Persistence exposure validation failed: {path}")
            return False

    return True


def _ccd_name(header):
    if header is None:
        return None
    get = getattr(header, "get", None)
    for key in ("CCDNAME", "CCDNAM"):
        try:
            value = get(key) if callable(get) else header[key]
        except Exception:
            value = None
        if value is None:
            continue
        # fitsio hands back bytes for a card it read as a string; decode it the
        # way _hdu_identifier does so both naming paths agree on the token.
        if isinstance(value, bytes):
            value = value.decode(errors="replace")
        text = str(value).strip()
        if text:
            return text
    return None


def _detector_keys(handle):
    """(HDU index, detector key) of every image of ``handle`` that names its CCD.

    The key is the CCD name, the shape and the image's turn among those that share both:
    a file with one HDU per amplifier repeats the CCD name.
    """
    turns = Counter()
    for index in range(len(handle)):
        try:
            header = handle[index].read_header()
        except Exception:
            continue
        name = _ccd_name(header)
        info = handle[index].get_info()  # the header of a compressed image describes the table that holds it
        if name and info.get("hdutype") == 0 and info.get("ndims") == 2:
            shape = tuple(handle[index].get_dims())
            yield index, (name, shape, turns[name, shape])
            turns[name, shape] += 1


def build_persistence_priors(science_path, hdus, other_paths, min_other=2):
    """Per-HDU column/row prior from other exposures of the same detector.

    Each other file is streamed once and its extensions are dispatched to the
    science HDU with the same key (see ``_detector_keys``), so the cost is one pass
    per file, and a file contributes at most one frame to a detector.
    """
    with fitsio.FITS(science_path, "r") as science:
        keys = {index: key for index, key in _detector_keys(science) if index in hdus}

    accumulators = {key: PersistenceProfileAccumulator(key[1], min_other=min_other) for key in keys.values()}
    distinct_paths = []
    for path in other_paths:
        if paths_alias(path, science_path) or any(paths_alias(path, previous) for previous in distinct_paths):
            continue
        distinct_paths.append(path)
        with fitsio.FITS(path, "r") as handle:
            for ext, key in _detector_keys(handle):
                if key not in accumulators:
                    continue
                try:
                    data = np.ascontiguousarray(handle[ext].read(), dtype=np.float32)
                except (OSError, TypeError, ValueError) as exc:
                    print(f"  WARNING: cannot read persistence HDU {ext} from '{path}': {exc}")
                    continue
                if data.shape == key[1]:
                    accumulators[key].add(data)
                del data

    return {
        index: accumulators[key].mask()
        for index, key in keys.items()
        if accumulators[key].frame_count >= int(min_other)
    }


def load_configuration(config_path: Optional[str]) -> Optional[dict]:
    """The packaged defaults, overridden by ``config_path`` if given; None on error."""
    overrides = {}
    if config_path is not None:
        try:
            with open(config_path, "r") as f:
                # A file with nothing but comments parses to None: the defaults.
                overrides = yaml.safe_load(f)
                overrides = {} if overrides is None else overrides
        except OSError as e:
            print(f"ERROR: Failed to read config file '{config_path}': {e}")
            return None
        except (yaml.YAMLError, UnicodeDecodeError) as e:
            e = "it is not a text file" if isinstance(e, UnicodeDecodeError) else e
            print(f"ERROR: Failed to parse config file '{config_path}': {e}")
            return None
        if not isinstance(overrides, dict):
            print(f"ERROR: Config file '{config_path}' must be a YAML dictionary.")
            return None
    try:
        return resolve_config(clean_config_dict(overrides))
    except ValueError as e:
        print(f"ERROR: {e}")
        return None


def _validate_output_paths(paths, inputs):
    outputs = [path for key, path in paths.items() if key != "individual_mask_paths" and path]
    outputs.extend((paths.get("individual_mask_paths") or {}).values())
    checked = [path for path in inputs if path]
    for path in outputs:
        directory = os.path.dirname(os.path.abspath(path))
        if not os.path.isdir(directory):
            print(f"ERROR: Output directory not found: {directory}")
            return False
        if any(bracket in path for bracket in "[("):
            print(f"ERROR: Output path '{path}' has a bracket, which CFITSIO reads as part of its own syntax.")
            return False
        for previous in checked:
            if paths_alias(path, previous):
                print(f"ERROR: Output path '{path}' aliases an input or another output: '{previous}'.")
                return False
        checked.append(path)
    return True


def determine_output_paths(args: argparse.Namespace, input_path: str, config: dict) -> dict:
    out_map_path = args.output_map
    compress = config["output_params"]["compress"]
    if out_map_path is None:
        input_basename = os.path.basename(str(input_path))
        if input_basename.endswith(".fits.fz"):
            base = input_basename[:-8]
        elif input_basename.endswith(".fits"):
            base = input_basename[:-5]
        else:
            base = os.path.splitext(input_basename)[0]
        output_dir = os.path.dirname(str(input_path)) or "."
        default_suffix = ".weight.fits.fz" if compress else ".weight.fits"
        out_map_path = os.path.join(output_dir, f"{base}{default_suffix}")
        print(f"Output map path not specified, using default: {out_map_path}")

    output_dir = os.path.dirname(out_map_path)
    base_out = os.path.splitext(os.path.basename(out_map_path))[0]
    out_mask_path = (
        args.output_mask if args.output_mask is not None else os.path.join(output_dir, f"{base_out}.mask.fits")
    )
    out_invvar_path = (
        args.output_invvar if args.output_invvar is not None else os.path.join(output_dir, f"{base_out}.ivar.fits")
    )
    out_sky_path = args.output_sky if args.output_sky is not None else os.path.join(output_dir, f"{base_out}.sky.fits")
    out_weight_raw_path = args.output_weight_raw

    individual_mask_paths = {}
    if args.individual_masks:
        individual_mask_paths = {
            "bad": os.path.join(output_dir, f"{base_out}.bad.fits"),
            "sat": os.path.join(output_dir, f"{base_out}.sat.fits"),
            "cr": os.path.join(output_dir, f"{base_out}.cr.fits"),
            "obj": os.path.join(output_dir, f"{base_out}.obj.fits"),
            "streak": os.path.join(output_dir, f"{base_out}.streak.fits"),
            "nodata": os.path.join(output_dir, f"{base_out}.nodata.fits"),
        }

    return {
        "out_map_path": out_map_path,
        "out_mask_path": out_mask_path,
        "out_invvar_path": out_invvar_path,
        "out_sky_path": out_sky_path,
        "out_weight_raw_path": out_weight_raw_path,
        "individual_mask_paths": individual_mask_paths,
    }


def open_fits_files(input_path: str, flat_path: Optional[str]):
    hdul_input = None
    try:
        hdul_input = fitsio.FITS(input_path, "r")
        hdul_flat = fitsio.FITS(flat_path, "r") if flat_path else None
        return hdul_input, hdul_flat
    except OSError as e:
        print(f"ERROR: Could not open input files: {e}")
        # The input handle is already open at this point if the flat is what
        # failed; returning (None, None) dropped it on the floor.
        if hdul_input is not None:
            try:
                hdul_input.close()
            except Exception:
                pass
        return None, None


def _cleanup_hdul(hdul_input, hdul_flat, hdul_badpix=None, hdul_dark=None):
    if hdul_input:
        hdul_input.close()
    if hdul_flat:
        hdul_flat.close()
    if hdul_badpix:
        hdul_badpix.close()
    if hdul_dark:
        hdul_dark.close()


def run_pipeline(argv=None) -> int:
    """Main function to parse arguments and run the pipeline."""
    args = parse_arguments(argv)

    print("Starting WeightMask Pipeline...")
    start_pipeline_time = time.time()

    config = load_configuration(args.config)
    if config is None:
        return 1

    if not validate_input_files(args):
        return 1

    input_path, input_hdu = extract_hdu_spec(args.input_file)
    # The flat, dark and keep-map are matched to each science HDU by index, so
    # an "[N]" on them is rejected in validate_input_files rather than parsed
    # into a variable nothing reads.
    flat_path = extract_hdu_spec(args.flat_image)[0] if args.flat_image else None
    badpix_path = extract_hdu_spec(args.badpix_mask)[0] if args.badpix_mask else None
    if args.hdu is not None:
        # --hdu wins over an "[N]" in the input spec; say so rather than
        # silently processing a different extension than the one written.
        if input_hdu is not None and input_hdu != args.hdu:
            print(f"NOTE: --hdu {args.hdu} overrides the HDU {input_hdu} in '{args.input_file}'.")
        input_hdu = args.hdu

    paths = determine_output_paths(args, input_path, config)
    if not _validate_output_paths(
        paths, [input_path, flat_path, badpix_path, args.dark_image, args.config, *(args.persistence or [])]
    ):
        return 1

    hdul_input, hdul_flat = open_fits_files(input_path, flat_path)
    if hdul_input is None:
        return 1

    hdus_to_process = image_hdus(hdul_input, input_hdu)
    if not hdus_to_process:
        _cleanup_hdul(hdul_input, hdul_flat)
        return 1
    print(f"Processing {len(hdus_to_process)} Image HDU(s): {hdus_to_process}")

    dark_path, _ = extract_hdu_spec(args.dark_image) if args.dark_image else (None, None)
    hdul_dark = None
    if dark_path:
        try:
            hdul_dark = fitsio.FITS(dark_path, "r")
        except OSError as e:
            print(f"ERROR: Could not open dark frame {dark_path}: {e}")
            _cleanup_hdul(hdul_input, hdul_flat)
            return 1

    hdul_badpix = None
    if badpix_path:
        try:
            hdul_badpix = fitsio.FITS(badpix_path, "r")
        except OSError as e:
            print(f"ERROR: Could not open badpix mask {badpix_path}: {e}")
            _cleanup_hdul(hdul_input, hdul_flat, None, hdul_dark)
            return 1

    detector_priors = None
    persistence = args.persistence or []

    # Every exit from here must release the handles, including an exception out
    # of the run itself: _cleanup_hdul used to run only on the success path.
    try:
        if persistence:
            detector_priors = build_persistence_priors(input_path, hdus_to_process, persistence)
            print(f"Persistence prior for {len(detector_priors)} HDU(s) from {len(persistence)} other exposure(s).")
            if len(detector_priors) < len(hdus_to_process):
                print(
                    f"  WARNING: no prior for {len(hdus_to_process) - len(detector_priors)} HDU(s). Each needs at least two "
                    "other exposures with an image of the same shape and the same CCDNAME."
                )
        try:
            process_success_count = process_all_hdus(
                hdus_to_process,
                hdul_input,
                hdul_flat,
                config,
                paths,
                flat_path=flat_path,
                hdul_badpix=hdul_badpix,
                hdul_dark=hdul_dark,
                max_workers=args.max_workers,
                input_path=input_path,
                badpix_path=badpix_path,
                dark_path=dark_path,
                detector_priors=detector_priors,
            )
        except StageFailure as exc:
            print(f"ERROR: {exc}")
            return 1
    finally:
        _cleanup_hdul(hdul_input, hdul_flat, hdul_badpix, hdul_dark)

    if process_success_count == 0:
        print("\nNo HDUs processed and published successfully. Existing outputs were preserved.")
        return 1

    if process_success_count != len(hdus_to_process):
        print(
            f"\nERROR: only {process_success_count} of {len(hdus_to_process)} HDUs were "
            f"processed successfully. No new product set was published; existing outputs, "
            f"if any, were preserved. Fix the failing HDU and re-run."
        )
        return 1

    print(f"\nPipeline finished in {time.time() - start_pipeline_time:.2f} seconds.")
    return 0


if __name__ == "__main__":
    sys.exit(run_pipeline())
