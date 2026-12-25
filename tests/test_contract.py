import sys
import warnings
from types import ModuleType

import numpy as np
import pytest

import weightmask
from tests.fixtures.wave5_contract import FIXTURE_LABEL, classical_contract_fixture
from weightmask._version import __version__ as _declared
from weightmask.contract import (
    _CONFIDENCE_SAMPLE_CHUNK_SIZE,
    CONFIDENCE_SEMANTICS,
    INVERSE_VARIANCE_SEMANTICS,
    MASK_POLARITY,
    MAX_CONFIDENCE_SAMPLES,
    ArtifactMetadata,
    BoundedPrioritySampler,
    ProducerMetadata,
    QualityBit,
    WeightMaskProduct,
    _bounded_percentile,
    _priority_keys,
    build_weight_product,
    quality_bit_names,
    quality_bits_from_names,
)
from weightmask.torchfits_adapter import TorchfitsArrayHeaderIO, TorchfitsUnavailableError, torchfits_available


def test_wave5_fixture_has_a_stable_label_and_explicit_polarity():
    inverse_variance, quality_mask = classical_contract_fixture()
    product = build_weight_product(inverse_variance, quality_mask)

    assert FIXTURE_LABEL == "wave5-classical-3x3-v1"
    assert product.metadata["quality_mask"].mask_polarity == MASK_POLARITY
    assert product.weight[2, 0] == 1.0  # DETECTED is informative by default.
    assert product.weight[1, 1] == 0.0  # SATURATED is excluded.


def test_invalid_variance_is_zero_weight_and_marked():
    inverse_variance, quality_mask = classical_contract_fixture()
    product = build_weight_product(inverse_variance, quality_mask)

    invalid = ~np.isfinite(inverse_variance) | (inverse_variance <= 0)
    assert np.all(product.inverse_variance[invalid] == 0)
    assert np.all(product.weight[invalid] == 0)
    assert np.all((product.quality_mask[invalid] & QualityBit.INVALID_VARIANCE) != 0)
    assert product.confidence.dtype == np.float32
    assert 0.0 <= product.confidence.min() <= product.confidence.max() <= 1.0


def test_confidence_percentile_is_deterministically_bounded(monkeypatch):
    inverse_variance = np.linspace(1.0, 2.0, 2 * MAX_CONFIDENCE_SAMPLES, dtype=np.float32)
    percentile_inputs = []
    original_percentile = np.percentile

    def bounded_percentile(values, percentile):
        percentile_inputs.append(values.size)
        return original_percentile(values, percentile)

    monkeypatch.setattr("weightmask.contract.np.percentile", bounded_percentile)
    first = build_weight_product(inverse_variance).confidence
    second = build_weight_product(inverse_variance).confidence

    assert percentile_inputs == [MAX_CONFIDENCE_SAMPLES, MAX_CONFIDENCE_SAMPLES]
    np.testing.assert_array_equal(first, second)


def test_priority_sampling_is_invariant_to_hdu_reordering_above_cap():
    populations = {
        "CCD-A": np.ones(50_500, dtype=np.float32),
        "CCD-B": np.full(50_501, 100, dtype=np.float32),
    }
    samples = []
    for identities in (("CCD-A", "CCD-B"), ("CCD-B", "CCD-A")):
        sampler = BoundedPrioritySampler()
        for identity in identities:
            sampler.update(identity, populations[identity])
        samples.append(sampler.sample())

    assert samples[0].size == MAX_CONFIDENCE_SAMPLES
    np.testing.assert_array_equal(samples[0], samples[1])
    assert np.percentile(samples[0], 99) == np.percentile(samples[1], 99)


def test_priority_sampling_is_invariant_to_splitting_one_hdu_above_cap():
    values = np.linspace(1, 200_001, 200_001, dtype=np.float32)
    unsplit = BoundedPrioritySampler()
    unsplit.update("CCD-A", values)
    split = BoundedPrioritySampler()
    for chunk in np.array_split(values, [17_123, 99_999, 150_007]):
        split.update("CCD-A", chunk)

    np.testing.assert_array_equal(unsplit.sample(), split.sample())
    assert np.percentile(unsplit.sample(), 99) == np.percentile(split.sample(), 99)


def test_priority_collisions_are_resolved_independently_of_update_order(monkeypatch):
    monkeypatch.setattr(
        "weightmask.contract._priority_keys",
        lambda _identity_key, pixel_indices: np.zeros(pixel_indices.size, dtype=np.uint64),
    )
    populations = {
        "CCD-A": np.arange(1, 9, dtype=np.float32),
        "CCD-B": np.arange(101, 109, dtype=np.float32),
    }
    samples = []
    for identities in (("CCD-A", "CCD-B"), ("CCD-B", "CCD-A")):
        sampler = BoundedPrioritySampler(max_samples=7)
        for identity in identities:
            sampler.update(identity, populations[identity])
        samples.append(sampler.sample())

    np.testing.assert_array_equal(samples[0], samples[1])


def test_priority_sampling_keeps_the_lowest_priorities_of_everything_seen():
    rng = np.random.default_rng(3)
    sampler, seen, offsets = BoundedPrioritySampler(max_samples=1000), [], {}
    for identity, size in (("b", 150_000), ("a", 40_000), ("b", 90_000), ("c", 10)):
        values = rng.normal(1.0, 1.0, size)
        values[::50] = np.nan
        sampler.update(identity, values)
        good = np.flatnonzero(values > 0)
        pixels = good.astype(np.uint64) + np.uint64(offsets.get(identity, 0))
        offsets[identity] = offsets.get(identity, 0) + size
        seen += zip(_priority_keys(identity, pixels), [identity] * good.size, pixels, values[good])

    np.testing.assert_array_equal(sampler.sample(), [value for *_, value in sorted(seen)[:1000]])


def test_priority_sampling_uses_bounded_chunks(monkeypatch):
    concatenated_sizes = []
    finite_input_sizes = []
    mask_sizes = []
    original_concatenate = np.concatenate
    original_flatnonzero = np.flatnonzero
    original_isfinite = np.isfinite

    def bounded_concatenate(arrays, *args, **kwargs):
        concatenated_sizes.append(sum(array.size for array in arrays))
        return original_concatenate(arrays, *args, **kwargs)

    def bounded_flatnonzero(mask):
        mask_sizes.append(mask.size)
        return original_flatnonzero(mask)

    def bounded_isfinite(values):
        finite_input_sizes.append(values.size)
        return original_isfinite(values)

    monkeypatch.setattr("weightmask.contract.np.concatenate", bounded_concatenate)
    monkeypatch.setattr("weightmask.contract.np.flatnonzero", bounded_flatnonzero)
    monkeypatch.setattr("weightmask.contract.np.isfinite", bounded_isfinite)
    sampler = BoundedPrioritySampler()
    values = np.ones((2 * MAX_CONFIDENCE_SAMPLES, 2), dtype=np.float32)[:, ::2]
    assert not values.flags.c_contiguous
    sampler.update("CCD-A", values)

    assert sampler.sample().size == MAX_CONFIDENCE_SAMPLES
    assert max(finite_input_sizes) <= _CONFIDENCE_SAMPLE_CHUNK_SIZE
    assert max(mask_sizes) <= MAX_CONFIDENCE_SAMPLES + _CONFIDENCE_SAMPLE_CHUNK_SIZE
    assert max(concatenated_sizes) <= MAX_CONFIDENCE_SAMPLES + _CONFIDENCE_SAMPLE_CHUNK_SIZE


def test_bounded_percentile_handles_empty_and_nonfinite_values_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(_bounded_percentile(np.array([], dtype=np.float32), 50))
        assert _bounded_percentile(np.array([np.nan, -1, 0, 1, 3, np.inf]), 50) == 2


@pytest.mark.parametrize("percentile", [True, np.bool_(True)])
def test_confidence_percentile_rejects_boolean(percentile):
    with pytest.raises(ValueError, match="confidence_percentile"):
        _bounded_percentile(np.ones(4), percentile)
    with pytest.raises(ValueError, match="confidence_percentile"):
        build_weight_product(np.ones(4), confidence_percentile=percentile)


def test_build_weight_product_does_not_mutate_the_callers_quality_mask():
    """A uint32 input must not be aliased by the product's INVALID_VARIANCE pass."""
    inverse_variance = np.array([[1.0, 0.0], [4.0, np.nan]], dtype=np.float64)
    callers_mask = np.zeros((2, 2), dtype=np.uint32)
    before = callers_mask.copy()

    product = build_weight_product(inverse_variance, callers_mask)

    np.testing.assert_array_equal(callers_mask, before)
    assert product.quality_mask is not callers_mask
    # The product itself must still carry the INVALID_VARIANCE marks.
    assert (product.quality_mask[0, 1] & QualityBit.INVALID_VARIANCE) != 0
    assert (product.quality_mask[1, 1] & QualityBit.INVALID_VARIANCE) != 0


def test_quality_mask_wider_than_uint32_is_refused_not_truncated():
    """A flag at bit >= 32 must not be laundered into a full-weight pixel."""
    wide = np.array([[0, 1 << 40]], dtype=np.int64)
    with pytest.raises(ValueError, match="wider than uint32"):
        build_weight_product(np.ones((1, 2)), wide)
    # uint32 and narrower are still fine.
    narrow = np.array([[0, 1]], dtype=np.uint8)
    assert build_weight_product(np.ones((1, 2)), narrow).quality_mask[0, 1] == 1


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
def test_negative_signed_quality_mask_values_are_rejected_before_conversion(dtype):
    with pytest.raises(ValueError, match="non-negative"):
        build_weight_product(np.ones(2), np.array([0, -1], dtype=dtype))


def test_nonnegative_signed_quality_mask_values_are_bounded_and_preserved():
    mask = np.array([0, 1 << 31, (1 << 32) - 1], dtype=np.int64)

    product = build_weight_product(np.ones(3), mask)

    assert product.quality_mask.dtype == np.uint32
    np.testing.assert_array_equal(product.quality_mask, mask.astype(np.uint32))


@pytest.mark.parametrize(
    "mask",
    [
        np.array([True]),
        np.array([1.0]),
        np.array([1], dtype=object),
    ],
)
def test_quality_mask_rejects_non_integer_values(mask):
    with pytest.raises(TypeError, match="integer dtype"):
        build_weight_product(np.ones(mask.shape), mask)


@pytest.mark.parametrize("mask", [np.array([1 << 32], dtype=np.uint64), np.array([1 << 32], dtype=np.int64)])
def test_quality_mask_rejects_oversized_integer_values(mask):
    with pytest.raises(ValueError, match="uint32"):
        build_weight_product(np.ones(mask.shape), mask)


def test_quality_mask_normalizes_byte_order_and_noncontiguous_input_without_mutation():
    source = np.array([0, 1 << 31, (1 << 32) - 1, 7], dtype=">u4")
    mask = source[::2]
    before = source.copy()

    product = build_weight_product(np.ones(2), mask)

    assert product.quality_mask.dtype == np.uint32
    assert product.quality_mask.flags.c_contiguous
    np.testing.assert_array_equal(product.quality_mask, mask)
    np.testing.assert_array_equal(source, before)


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int64, bool])
def test_direct_product_requires_canonical_uint32_quality_mask(dtype):
    mask = np.zeros(1, dtype=dtype)
    with pytest.raises(TypeError, match="uint32"):
        WeightMaskProduct(mask, np.ones(1, np.float32), np.ones(1, np.float32), np.ones(1, np.float32), {})


@pytest.mark.parametrize("mask", [[np.uint32(0)], (np.uint32(0),)])
def test_direct_product_rejects_non_array_quality_mask(mask):
    with pytest.raises(TypeError, match="uint32"):
        WeightMaskProduct(mask, np.ones(1, np.float32), np.ones(1, np.float32), np.ones(1, np.float32), {})


def test_direct_product_preserves_future_uint32_bits():
    mask = np.array([np.uint32(1 << 31)], dtype=np.uint32)

    product = WeightMaskProduct(mask, np.ones(1, np.float32), np.ones(1, np.float32), np.ones(1, np.float32), {})

    assert product.quality_mask[0] == np.uint32(1 << 31)


def test_non_finite_weight_and_confidence_are_rejected():
    """`x < 0` is False for NaN, so the range test alone lets it through."""
    shape = (2, 2)
    for bad in (np.nan, np.inf):
        with pytest.raises(ValueError, match="weight must be finite"):
            WeightMaskProduct(
                np.zeros(shape, np.uint32),
                np.zeros(shape, np.float32),
                np.full(shape, bad, np.float32),
                np.zeros(shape, np.float32),
                {},
            )
        with pytest.raises(ValueError, match="confidence must be finite"):
            WeightMaskProduct(
                np.zeros(shape, np.uint32),
                np.zeros(shape, np.float32),
                np.zeros(shape, np.float32),
                np.full(shape, bad, np.float32),
                {},
            )


def test_undecodable_provenance_warns_instead_of_becoming_version_unknown():
    """A truncated provenance payload must not masquerade as a real 'unknown'.

    `from_header` collapsed any decode failure to an empty payload, so a
    truncated or perturbed FITS header produced a plausible
    ProducerMetadata(version="unknown") indistinguishable from a genuine one.
    """
    artifact = ArtifactMetadata("quality_mask", ProducerMetadata(version="1.0"), {"k": "v"})
    good = artifact.to_header()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert ArtifactMetadata.from_header(good).producer.version == "1.0"
    assert not caught, "a clean round trip must not warn"

    truncated = {**good, "WMPVCNT": "1"}  # reassembles to invalid JSON
    with pytest.warns(RuntimeWarning, match="could not be decoded"):
        restored = ArtifactMetadata.from_header(truncated)
    assert restored.producer.version == "unknown"

    # Absent provenance is legitimate -- not every product carries it -- so it
    # stays quiet rather than warning about a foreign producer.
    absent = {k: v for k, v in good.items() if not k.startswith("WMPV") and k != "WMPVCNT"}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert ArtifactMetadata.from_header(absent).producer.version == "unknown"
    assert not caught, "absent provenance is not an error"


def test_quality_bits_round_trip_through_integer_mask():
    bits = QualityBit.BAD_PIXEL | QualityBit.COSMIC_RAY | QualityBit.STREAK
    restored = QualityBit(np.uint32(bits))

    assert restored & QualityBit.BAD_PIXEL
    assert restored & QualityBit.COSMIC_RAY
    assert restored & QualityBit.STREAK
    assert not restored & QualityBit.SATURATED
    assert quality_bit_names(restored) == {"BAD_PIXEL", "COSMIC_RAY", "STREAK"}
    assert quality_bits_from_names(quality_bit_names(restored)) == restored


def test_producer_and_artifact_metadata_round_trip_with_ml_fields_reserved():
    producer = ProducerMetadata(
        name="weightmask",
        version="1.2.3",
        kind="classical",
        algorithm="robust_classical",
        model_id=None,
        model_version=None,
        inference_backend=None,
    )
    artifact = ArtifactMetadata(
        "quality_mask",
        producer,
        provenance={"input_id": "fixture-42", "config_digest": "abc"},
        mask_polarity=MASK_POLARITY,
        semantics="named_quality_bits",
    )

    restored = ArtifactMetadata.from_header(artifact.to_header())
    assert restored.producer == producer
    assert restored.provenance == artifact.provenance
    assert restored.mask_polarity == MASK_POLARITY
    assert "WMQDCNT" in artifact.to_header()
    assert CONFIDENCE_SEMANTICS == "normalized_weight_0_to_1"
    assert INVERSE_VARIANCE_SEMANTICS == "inverse_variance_adu^-2"

    assert weightmask.__version__ == _declared


def test_torchfits_adapter_uses_only_present_public_root_api():
    calls = []
    module = ModuleType("torchfits")

    def read(path, *, hdu, return_header):
        calls.append(("read", path, hdu, return_header))
        return np.array([[3]], dtype=np.uint32), {"EXTNAME": "MASK"}

    module.read = read
    adapter = TorchfitsArrayHeaderIO(module)
    array, header = adapter.read_array("fixture.fits", hdu=2)

    np.testing.assert_array_equal(array, [[3]])
    assert header == {"EXTNAME": "MASK"}
    assert calls == [("read", "fixture.fits", 2, True)]


def test_torchfits_adapter_writes_through_public_root_api(monkeypatch):
    calls = []
    module = ModuleType("torchfits")
    torch = ModuleType("torch")
    torch.as_tensor = lambda value: ("tensor", np.asarray(value))

    def write(path, data, *, header, overwrite):
        calls.append((path, data, header, overwrite))

    module.write = write
    monkeypatch.setitem(sys.modules, "torch", torch)
    TorchfitsArrayHeaderIO(module).write_array("out.fits", np.array([5]), {"WMVERS": "1.0"}, overwrite=True)

    assert calls[0][0] == "out.fits"
    np.testing.assert_array_equal(calls[0][1][1], [5])
    assert calls[0][2] == {"WMVERS": "1.0"}
    assert calls[0][3] is True


def test_torchfits_adapter_reports_absence_without_importing_private_modules(monkeypatch):
    def missing_torchfits(name, *args, **kwargs):
        if name == "torchfits":
            raise ImportError("not installed")
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr("weightmask.torchfits_adapter.importlib.import_module", missing_torchfits)
    assert not torchfits_available()
    with pytest.raises(TorchfitsUnavailableError):
        TorchfitsArrayHeaderIO()


@pytest.mark.skipif(not torchfits_available(), reason="torchfits is optional")
def test_metadata_round_trips_through_real_torchfits_header(tmp_path):
    artifact = ArtifactMetadata(
        "quality_mask",
        ProducerMetadata(version="1.2.3"),
        provenance={"input_id": "fixture-42", "config_digest": "abc"},
        mask_polarity=MASK_POLARITY,
        semantics="named_quality_bits",
    )
    adapter = TorchfitsArrayHeaderIO()
    path = tmp_path / "contract.fits"
    adapter.write_array(str(path), np.zeros((2, 2), dtype=np.uint32), artifact.to_header(), overwrite=True)

    _, header = adapter.read_array(str(path))
    restored = ArtifactMetadata.from_header(header)
    assert restored == artifact
