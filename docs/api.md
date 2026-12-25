# API

Supported Python imports are the package root names in `weightmask.__all__`,
the names listed below in `weightmask.process`, `weightmask.contract`,
`weightmask.config`, `weightmask.background`, `weightmask.reconstruct_sky`, and
`weightmask.torchfits_adapter`. Other modules and names are callable internals,
not a stability promise. Science methods are in [algorithms.md](algorithms.md).
Config keys are in the canonical [`weightmask.yml`](../weightmask/weightmask.yml).

## `weightmask.config`

The canonical YAML is packaged with wheel and sdist artifacts. Use the resource
directly or copy it to a writable working directory:

```python
from weightmask.config import (
    clean_config_dict,
    configuration_errors,
    copy_default_config,
    default_config,
    default_config_bytes,
    default_config_path,
    default_config_resource,
    default_config_sha256,
    default_config_text,
    resolve_config,
    section_config,
)

resource = default_config_resource()
copy_default_config("weightmask.yml")
config = resolve_config(clean_config_dict({"output_params": {"compress": "true"}}))
```

`resolve_config(overrides)` deep-merges a (possibly partial) config over the
packaged defaults and raises `ValueError` listing every problem;
`configuration_errors(overrides)` returns that list instead. Mappings merge
key by key; any other value, including lists and `null`, replaces the default.
`section_config(name, overrides)` does the same for one top-level section.
`default_config()` returns a fresh copy of the packaged defaults.

`default_config_resource()` returns an `importlib.resources.abc.Traversable`.
`default_config_path()` is a context manager for a temporary filesystem path
when the package is stored in an archive. `copy_default_config()` uses exclusive
creation by default, rejects existing or dangling symlinks, and never follows a
target symlink. With `overwrite=True`, an existing regular file is replaced
atomically; symlink targets are still rejected.
`default_config_bytes()`, `default_config_text()`, and
`default_config_sha256()` expose the packaged bytes, UTF-8 text, and digest.
`clean_config_dict()` converts YAML scalar strings to their typed values before
validation. Every stage entry point (`detect_cosmic_rays`, `estimate_background`,
...) accepts its section as overrides and resolves it the same way.

The reconstruction and torchfits names are module imports, not package-root
re-exports. In particular, `weightmask.sky_to_mesh` and
`weightmask.TorchfitsArrayHeaderIO` are not supported paths.

## `weightmask.process`

```python
from weightmask.process import process_image

mask, ivar, weight, confidence, sky, header_info = process_image(data, hdr, flat_data, config, tile_size=1024)
```

Single-array entry: no dark, keep-map file, or MEF dead-CCD veto. Pass a real flat,
or `None` to skip the flat-based `BAD` (`F = 1`). Use the CLI
(`weightmask.cli.run_pipeline`) for those extra `BAD` sources and MEF orchestration.

Three optional boolean arrays of the shape of the image take ready-made masks:

| Argument | Meaning of `True` |
|---|---|
| `bad_mask` | `BAD`. Replaces the search in the flat |
| `badpix_mask` | `BAD`, added to the search in the flat. The CLI's `--badpix_mask` file has the opposite sense (`0` = bad) |
| `detector_prior` | Withheld from the streak search, as with `--persistence`. Sets no bit |

If the image or the flat is a NumPy masked array, its masked pixels become `BAD` too.

`process_image()` returns `(mask, ivar, weight, confidence, sky, header_info)`,
where `header_info` includes:

| Key | Contents |
|---|---|
| `individual_masks` | Component boolean maps (`bad`, `sat`, `cr`, `obj`, `streak`, `nodata`) |
| `contract_product` | `WeightMaskProduct` |
| `sky_cards` | `SKYMESH` header cards when `output_params.sky_format: mesh` |
| `timings` | Per-stage wall-clock seconds |
| `streaks` | What each streak stage found and accepted (absent when `streak_masking.enable` is false) |
| `SAT_LVL`, `SAT_METH` | Saturation level in ADU, and the method that found it |
| `GAIN_SRC` | Header keyword of the gain, or `GAINA+GAINB`; `BUNIT` for pixels in electrons |

Science input must be a nonempty 2-D array; supplied bad masks must match its
shape and are interpreted as boolean pixel masks. Invalid shapes raise
`ValueError`; a frame no background estimator can model raises `RuntimeError`;
a failed detection stage raises `weightmask.errors.StageFailure`. Non-finite
science pixels, and pixels that hold 0 under a bright sky (`no_data.zero_sky_sigma`),
receive `NO_DATA` and zero weight.
`tile_size` caps flat-mask tiles, with smaller tiles on small images.

## Bits and polarity

```python
from weightmask import QUALITY_BITS, MASK_DTYPE
```

`QUALITY_BITS`:

| Name | Value |
|---|---|
| `BAD` | 1 |
| `SAT` | 2 |
| `CR` | 4 |
| `DETECTED` | 8 |
| `STREAK` | 16 |
| `INVALID_VARIANCE` | 32 |
| `NO_DATA` | 64 |

Polarity is `set_means_flagged` (`weightmask.contract.MASK_POLARITY`).
`DETECTED` does not zero weight unless `output_params.mask_detected_in_weight`
is true. `MASK_DTYPE` is `"uint32"` in memory; FITS masks are written as
uint16 (`output_params.mask_bitpix: 16`) because values 0–127 fit.

`weightmask.__version__` imports the runtime version from `weightmask/_version.py`.
Packaging also declares it in `pyproject.toml`; `tests/test_version_single_source.py`
checks that the two values agree.

## `weightmask.contract`

```python
from weightmask.contract import (
    WeightMaskProduct,
    build_weight_product,
    QUALITY_BITS,
    MASK_POLARITY,
    INVERSE_VARIANCE_SEMANTICS,
)
```

`build_weight_product(inverse_variance, quality_mask=None, *, exclude_detected=False, confidence_percentile=99.0, producer=None, provenance=None)`
returns a `WeightMaskProduct` with quality flags, non-negative inverse variance
and weight. Confidence from this function is always in `[0, 1]`; the CLI
product may then multiply by 100 if `confidence_params.scale_to_100` is true.
Non-finite or non-positive inverse variance, including overflow or underflow
when converted to float32, is marked `INVALID_VARIANCE` and zeroed.
`INVERSE_VARIANCE_SEMANTICS` is `"inverse_variance_adu^-2"`; the estimator and
flat convention are selected in `variance` (see [algorithms.md](algorithms.md)).
Missing provenance is allowed; malformed or truncated provenance warns and
reports an unknown producer.
`CONTRACT_VERSION` (`"1.0"`) is the array-schema version; the package version
is `weightmask.__version__` (`0.4.0`).

`ArrayHeaderIO` is an optional read/write protocol at
`weightmask.contract.ArrayHeaderIO`. The optional adapter is exposed at
`weightmask.torchfits_adapter`:

```python
from weightmask.torchfits_adapter import (
    TorchfitsArrayHeaderIO,
    TorchfitsUnavailableError,
    torchfits_available,
)
```

`TorchfitsArrayHeaderIO` implements `ArrayHeaderIO` when torchfits and torch
are installed; neither is a required dependency. `torchfits_available()` is
the supported availability probe, and constructing or using the adapter raises
`TorchfitsUnavailableError` when the optional dependencies are unavailable.

## `weightmask.reconstruct_sky`

Module and CLI for compact sky meshes (`output_params.sky_format: mesh`).

```python
from weightmask.reconstruct_sky import reconstruct_sky_fits
from weightmask.background import (
    parse_sky_mesh_header,
    reconstruct_sky_from_header,
    reconstruct_sky_mesh,
    sky_to_mesh,
)
```

`reconstruct_sky_fits(input_path, output_path, hdu=None)` rebuilds a FITS file
and returns an exit code. Input/output aliases are rejected. Node layout: `n = (size - 1) // box + 1` at
`clip(rint((k + 0.5) * box), 0, size - 1)`; reconstruction is a natural cubic spline. See
[algorithms.md](algorithms.md).

`sky_to_mesh`, `reconstruct_sky_mesh`, `parse_sky_mesh_header`, and
`reconstruct_sky_from_header` are the supported array/header helpers in
`weightmask.background`. The CLI entry point is
`weightmask.reconstruct_sky.main`, installed as
`weightmask-reconstruct-sky`.

## Console scripts

| Script | Entry |
|---|---|
| `weightmask` | `weightmask.cli:run_pipeline` |
| `weightmask-reconstruct-sky` | `weightmask.reconstruct_sky:main` |
