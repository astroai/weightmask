# Changelog

## Unreleased

More cosmic rays on galaxies are flagged, faint bad columns too, and fewer false trails. Cail Daley reported the cosmic
rays and wrote the first part of the fix (#88): 552 bright galaxies were missing from 995 survey tiles.

Real hits from dark frames, laid on galaxies of 24 random MegaCam CCDs, are flagged in 85% of the cases, up from 31%.
Of those above 30 times the noise 98% are flagged, up from 43%. On the nine sharpest exposures it is 75%, up from 27%.
As many Gaia stars lose core pixels as before (1 of 1,493). Where repeated exposures tell which pixels were hit, 95.8%
of them are flagged, up from 94.4%.

On 284 random MegaCam CCDs all 30 trail pieces brighter than 5 times the noise are found, as before, and `STREAK` holds
28,000 wrong pixels instead of 175,000. The masks of 12 images of Hubble, HAWK-I and Gemini
GMOS do not change.

### Fixed

- A cosmic ray on a compact galaxy is no longer taken for a star. Where the FWHM of the stars could not be measured,
  each bright peak was judged by itself, and one with light on all four sides counted as a star. A galaxy gives a
  cosmic ray that light. The FWHM was measured only where bright stars outnumber cosmic rays, and on nine of ten short
  MegaCam exposures far from the Milky Way they do not. Now 20 bright peaks with light on all four sides are enough,
  unless the stars are undersampled. Peaks above 50 sky RMS count where those above 100 are few (#88).
- The FWHM comes from the sharpest quarter of these peaks instead of the sharpest tenth, which can be cosmic rays, except
  where stars prevail (#88).
- Stars of 2.0 to 2.4 pixels FWHM no longer count as undersampled where the peaks agree on that width.
- The gate that keeps stars out of `CR` uses the FWHM measured on the image. It used `psf_fwhm_guess` where that was
  smaller, and with stars 4 pixels wide a guess of 3 let many hits on galaxies go.
- A bad column that is at least 1,024 rows long is flagged from a quarter of `bad_columns.sigma` on. Dead columns, which
  hold 0, passed for good pixels in the u band, where 0 is only 4 times the noise below the sky.
- A dark column beside a bright one is `BAD`. In MegaCam 2785842p two such pairs of 3,400 and 4,600 rows, 65 times the
  noise below the sky and 33 above it, were partly `CR` and partly unflagged.
- A line along a side of the chip is dropped up to twice `edge_band` from it, if it keeps its distance to the side. In
  the u band the response of a CCD ripples there.

### Performance

- A CCD takes about 5% less time, and a fifth less where the search for faint trails has much to do. The masks are the
  same: that search compares distances in integers, and holes in the image are filled with plain sums.

### Added

- `cosmic_ray.objlim_resolved` (0.5) multiplies `objlim` where the stars of the image are measured not to be
  undersampled. Set it to 1 to keep the old limit.
- `benchmarks/dark_hits.py` scores the cosmic-ray search on hits that no finder chose, and a small sample of real hits,
  stars and galaxies is part of the tests.

## 0.4.1 - 2026-12-25

Faster, with the same masks and sky maps, and fixes for faults on unusual input. The weights
and the inverse variance of a CCD change by one factor, see "Fixed".

Eleven whole public CFHT MegaCam exposures were run with both versions, 424 CCDs in all, two
of the exposures for the first time. The masks and the sky maps are the same, pixel for pixel.
With `--nproc 4` on four cores an exposure takes 157 s instead of 273 s on average, and half
the CPU time. The masks and sky maps of 28 images of other cameras (Hubble, ZTF, Pan-STARRS,
Gemini GMOS, ESO HAWK-I and OmegaCAM) and of raw MegaCam frames are the same too. Three of
them are stitched Hubble mosaics.

### Performance

- The cosmic-ray stage runs about 6 times faster on one thread, with the same masks, by Cail
  Daley (#86). It computes the Laplacian and the noise map of the frame once and uses them for
  the faint pass too, runs the medians of the fine structure and the second iteration only in
  padded boxes around the candidates, uses a separable median that is computed in tiles, and
  evaluates the gates after the search on candidate pixels only. Options that this search does
  not cover still run in astroscrappy.
- That search calls astroscrappy thousands of times on small boxes, and each call started a
  team of OpenMP threads. It now stays on one thread. Without that, four runs side by side on
  four cores took about 190 s per CCD in this stage, instead of 2.5 s.
- Contours that are too short for a trail are dropped before they are traced, which is 2 to 5
  times faster, and the sample behind the confidence scale is drawn 4 times faster. Both give
  the same result as before. Workers wait less for each other, because this code held Python's
  global lock.

### Fixed

- The inverse variance is scaled so that the sky has a scatter of 1. The scatter was measured
  on 100,000 pixels, which left the inverse variance of each CCD off by 0.8% at random. It is
  measured on a million now, for 0.25%. Against 0.4.0 the weights of a CCD change by one factor,
  between 0.977 and 1.019 on the 424 CCDs.
- Read-only arrays, such as memory maps and the arrays of other libraries, are taken by the
  Python functions. SEP refuses them, and the sky was one number for the whole image.
- The masked pixels of a NumPy masked array, image or flat, become `BAD` in `process_image`.
  Their mask was dropped.
- An image whose sky lies above 65535, such as a sum of many exposures, is no longer `SAT` as a
  whole when no header gives a level. Nothing is `SAT` then, and a warning says so.
- A configuration file or a section of it that holds nothing but comments keeps the packaged
  defaults. It was an error.
- These are refused at the start with a message: a binary file as `--config`, and an output name
  with `[` or `(`, which CFITSIO reads as its own syntax. They ended in a traceback, or in an
  error after the first CCD was done. `sep_objects.spike_flux_thresh: 0` and
  `sparse_ransac_params.max_candidates: 1` made the run fail and are not accepted any more.
- No warning about a negative sky on images whose sky was subtracted before.
- The cache of the flats' bad-pixel masks can be shared by several machines or containers: its
  temporary files had names that could collide. They are removed when writing fails.
- The science gate always tests the package of its own checkout, not an installed one.

### Security

- `benchmarks/canfar/pod_ship.py` checks the certificate of the server. It had this turned off
  while it sent the user's proxy certificate.
- `benchmarks/canfar/submit_all.sh` no longer passes the login of the image registry on the
  command line and into the job.
- The token of the CI workflow can only read, and its actions are pinned to commits.

None of the three is part of the installed package.

### Known limitations

- Those of 0.4.0 still hold.
- This release does not claim validated real-trail recall. The label set of the science
  gate has no independently confirmed trail, so that recall is `n/a`.

## 0.4.0 - 2026-12-24

Faster, with better cosmic-ray and streak masks. Defaults changed, so masks,
weights and confidence maps differ from 0.3.0. The figures below marked
"simulated" come from simulated MegaCam CCDs (2112 x 4644 pixels or part of one)
with known truth.

### Real exposures

The release was run on 23 whole public CFHT MegaCam exposures, 900 CCDs in eight filters,
and in the course of its preparation on five of them with their own flats and masks. Trails
were identified by eye.

- Ten of the exposures were picked at random and played no part in the development. On
  the 30 CCDs that a satellite trail crosses there, `STREAK` covers 80% of the trail's
  length on average, against 4% with 0.3.0. (0.3.0 gave most of the rest `DETECTED`,
  which leaves the weight as it is.) On 45 other CCDs of theirs 1,527 pixels are flagged
  wrongly, on the ghost of a very bright star; 0.3.0 flagged 53,252.
- `STREAK` is wrong on 7 of the 900 CCDs, 13,995 pixels in all: four of two frames with bad
  tracking, on which every star is a dash, one with that ghost, one with the halo of a star
  off the chip, and one line from a star to a galaxy.
- The scatter of the sky is within 4% of what the inverse variance predicts on every CCD.
  No good pixel lost its weight to an invalid variance.
- Four stitched Hubble ACS mosaics with empty corners, 25 to 63 million pixels, run as they
  are. In two normal fields the scatter is within 1%. In the core of the cluster 47 Tuc,
  where 84 to 90% of the pixels are `DETECTED`, the sky is a single median.

### Performance

- A whole MegaCam exposure of 40 CCDs with its flat and mask takes 397 s instead of
  830 s on four cores (`--nproc 4`, 2079618p, bad-pixel masks not cached).
- The bad-pixel search takes 0.5 s instead of 27 s on a 9.8 Mpix flat without a
  cached mask: box counts settle nearly every pixel, and the exact median is
  computed only for the rest. The mask is the same.
- The streak stage takes 4.7 s instead of 32 s on a simulated CCD with three
  trails, and grows far less with the number of sources in the field. The RANSAC
  search picks the same inliers, computed in batches.
- The sky under elongated sources is filled from block sums instead of a wide
  Gaussian on the full frame (25 s to 0.4 s where it applies; the sky moves by at
  most 0.001 of its noise).
- The confidence sample ignores candidates that cannot enter it (same result), and
  the flats of an exposure are read in parallel for the dead-CCD check.
- A simulated CCD with trails and an uncached flat takes 20 s instead of 73 s
  on two cores. The gain is smaller when the bad-pixel masks are cached.

### Changed

- Python 3.14 is supported, and the project's own environment runs on it. CI runs the
  package's tests on Python 3.10 through 3.14. On 3.14, pip builds `sep` from source.
- `cosmic_ray.objlim` is 5 instead of 15. At 15 a hit whose charge had diffused
  into the next pixels was taken for a star.
- New `cosmic_ray.wing_sigma` (3): pixels that touch a cosmic ray and stand that
  many sky RMS above the sky get `CR` too. 0 restores the former masks.
- `streak_masking.mask_params.max_component_sigma` is 50 instead of 20, which
  deleted bright satellite trails, and no longer applies to a line that is steady from
  end to end and runs across the pixel grid. RANSAC trails keep 20, in the new
  `sparse_ransac_params.max_component_sigma`.
- `streak_masking.mask_params.max_support_width` limits the width of a trail at
  half of its peak instead of its width above the noise, which grows with the
  brightness of the trail. It is 20 pixels instead of 12, because satellites are out of
  focus for a large telescope; 12 still holds along a pixel row or column.
  `profile_accept` applies to RANSAC trails only.
- `streak_masking.mask_params.max_premasked_fraction` and `max_component_sigma` judge
  a fitted trail as a whole. The stars on a trail cut it into pieces, and a piece
  between two of them could be dropped alone.
- The star-trail veto counts the pieces of one line as one source, so that a broken
  satellite trail is no longer taken for the trails of the field's stars.

### Fixed

- Diffraction spikes of saturated stars are rarely flagged as `STREAK` now (#80). A
  line that is bright beside a star and fades away from it is a spike, and bright
  pixels must cover four times as much of a RANSAC line as of a band beside it, which
  is not so for a line through a halo. A line that stays close to its star is held to
  a stricter limit. On 16 simulated frames with one or two saturated stars whose spikes
  fall as in #80, false `STREAK` pixels go from 183,392 to 0 and all 12 trails are
  found, each at 97% or more.
- A streak is masked over its whole width and length. The mask had holes in a
  slanted trail, missed the wings of a bright one, ran past the end of a short one
  and lost most faint ones. Simulated full-length trails of 3.5 to 6.5 pixels FWHM
  and 1 to 18 sigma are recovered at 92% or more, against 0 to 88% before.
- A trail of steady brightness that ends inside the frame is scored over its own
  length. Over the whole chord it scored too low to be kept on a frame with many
  masked pixels. Simulated trails of 1000 pixels are now found from 1.5 sigma.
- The outermost columns of a chip are no longer flagged as `STREAK` when they stand
  above the sky over its whole height. New `streak_masking.mask_params.edge_band` (32
  pixels): a long line inside this band along a side is dropped. On one of the 40 CCDs
  of the MegaCam exposure 2079618p, 0.3.0 lost 19,487 good pixels that way.
- A bright trail blended with a saturated star is masked as a trail. The ellipse
  drawn from the moments of the blend covered hundreds of pixels of good sky on
  both sides with `DETECTED` and hid the trail from the streak stage. Any object of
  1000 pixels or more that covers less than 2.5 times `pi a b` is now masked by its
  pixels.
- A cosmic ray is masked with its wings: 99% of the pixels it raises by 20 to 50
  sigma instead of 63% (simulated). Tracks longer than
  `cosmic_ray.max_component_area` pixels are kept when they are thin and clear of
  the pixels masked before.
- Pixels that an archive blanked with 0 get `NO_DATA`. The calibrated files of CFHT
  MegaCam hold 0 in dead columns, dead spots and lost readouts, up to 116,000 pixels
  per CCD. Without a flat they passed for good sky with full weight, and pulled down
  the sky and the noise around them: beside one such block (2079618p, ccd06) the sky
  was about 20 ADU too low and 17,317 good pixels got no weight. The rule applies
  when the sky is at least `no_data.zero_sky_sigma` (new, 5) times its scatter above
  0, so sky-subtracted frames are left alone.
- Columns that hold a wrong level in the image alone are `BAD` now. In MegaCam exposure
  2501491p, over 100 columns hold twice the sky, most beside a blanked one. They got
  `DETECTED`, which leaves the weight as it is, and on some CCDs so did three quarters of
  the good pixels. The new
  `bad_columns.sigma` (5 sky RMS, 0 disables) applies to one or two columns that differ
  sharply from their neighbours over 128 rows or more.
- L.A.Cosmic gets the saturation level in electrons, as it expects, and not in ADU.
- Cosmic rays are judged by the measured noise of the sky. L.A.Cosmic derived the noise from
  the pixel values, which is far too little once the sky is subtracted. On two sky-subtracted
  MegaCam CCDs 0.3.0 gave `CR` to 9,107 and 8,337 pixels, and to 1,845 and 1,558 when the
  sky was left in. Now it is 4,159 and 4,048 without the sky, 4,093 and 3,847 with it. On a
  Pan-STARRS stack `CR` goes from 28,988 pixels to 394.
- Stars that hardly fill more than one pixel are no longer taken for cosmic rays. The gate
  that protects stars measures how sharp they are on the image itself, and allows for noise when
  they are sharper than 2.4 pixels FWHM. On two crowded ZTF frames of one field with stars of
  1.7 pixels, `CR` goes from 2,642 and 1,329 pixels to 79 and 66.
- Far more cosmic rays are found where they outnumber the stars. In two Hubble ACS exposures of
  one field, compared with each other, `CR` holds 98% of the cosmic-ray pixels above 20 sky RMS
  and 96% of those from 10 to 20, instead of 61% and 7%. Of the 235 brightest stars 18 lose
  their peak instead of 13.
- A bright trail that passes a very bright star is masked on both sides of it. On one MegaCam
  CCD `STREAK` goes from 1,353 pixels to 118,760.
- The inverse variance of a sky-subtracted frame follows the light that was subtracted. It
  depended on what was left of the sky: in parts of one MegaCam CCD it was 12% from the one
  measured with the sky, and is within 2% now.
- More saturated pixels get `SAT`. The division by the flat spreads them over a few percent, and
  often only the highest value that many of them share was flagged, or no pixel at all once the
  sky was subtracted. On 348 CCDs of nine MegaCam exposures 2.70 million pixels lie above the
  level that is found now, and 2.16 million above the former one. Bleed growth used to make up
  for most of the difference, but not on sky-subtracted frames: on 2514827p ccd03 without its
  sky, `SAT` goes from 0 pixels to 52,483.
- The header's `SATURATE` counts even when a hot pixel lies far above it.
- A gain of 1 is used for pixels in electrons (`BUNIT`), and ZTF's `READNOI` is read.
- The sky RMS no longer dips, even below 0, beside an area with far more scatter. On a raw
  OmegaCAM frame that cost 56 columns of good sky their weight.
- The empty border of a mosaic no longer counts as crowding, which made the sky one number
  over the whole image. In a crowded field where more than half of every box is masked, the sky
  is the median of the free pixels, and no longer 0.
- An object larger than the buffer of SEP (300,000 pixels), such as a nebula or the core of a
  cluster, no longer stops the run.
- The step between the two bias levels of a raw frame is taken out before the sky is measured.
  On six CCDs of a raw MegaCam exposure `DETECTED` covers 15% of the pixels instead of 41%.
  Raw frames are still not what this package is for.
- Files of other cameras that stopped the run after all its work. Header cards without a
  keyword (Hubble) are skipped. In a file with images named `SCI` only those are
  processed, not the errors and quality flags beside them. Images that share a
  `CCDNAME`, one per amplifier (raw Gemini GMOS), get the HDU index in their `EXTNAME`,
  and `--persistence` tells them apart. A missing output directory is reported at the
  start.
- `--persistence` works with compressed exposures (`.fits.fz`), which it left out without a word,
  and the run warns when an HDU has too few other exposures to compare. In images of whole
  numbers it no longer takes many good columns for outliers.
- `output_params.compress: true` keeps every pixel as it is. Weight, inverse variance and sky were
  quantized, and most masked pixels came back as tiny values instead of 0, so that `weight > 0`
  kept them. These maps are stored with GZIP_2 now, masks with Rice as before. The confidence of a
  compressed exposure is normalized in a new file, in seconds instead of minutes, and
  `mask_bitpix: 64` is refused with `compress: true` before the run, not after it.
- A sky mesh (`output_params.sky_format: mesh`) can be written again. The check before the
  products are published refused every one. A raw frame with a step between its amplifiers
  gets the full map.
- A dark in whole numbers with little noise no longer makes much of the CCD `BAD`.
- A `DATASEC` that belongs to another array is ignored with a warning: one that reaches beyond
  the image, as in a cutout, or that covers half of it or less, as in a mosaic with the header
  of its first CCD. Good pixels got no weight that way.
- Products no longer repeat the `BLANK` of the image, and only the sky keeps its `BUNIT`.
- An image with a side below 8 pixels is refused. It could crash Python. A flat, a dark or a
  keep-map without an image in the HDU that is needed stops the run with a message that names it.
- `streak_masking.mask_params.rotation_interpolation_order` takes 0 or 1. With 2 to 5 no trail
  was ever found.
- With a flat, the weights no longer step between the two amplifiers of a CCD. A
  flat in counts steps there by the ratio of the two true gains (up to 3.6% on
  CFHT MegaCam); the noise of the calibrated sky does not. The step went into the
  variance as if it were sensitivity, so one half of the chip got too much weight
  and the other too little. The step of gain × flat is now measured where the
  amplifiers meet and taken out before the variance. Inverse variance, weight and
  confidence change for images given with a flat, when the header tells where the
  amplifiers meet (`DETSECA`/`B`, `DATASECA`/`B`, `AMPSECA`/`B`, or MegaCam's
  `DSECA`/`B`). Without a flat nothing changes.
  On 155 CCD-nights of MegaCam exposures with their own flats, the noise of the
  two halves over the predicted one differed by 0.58% beside the line where they
  meet (median; worst 2.5%), now by 0.22% (worst 1.4%). Masks and sky maps do not
  change.

### Known limitations

- This release does not claim validated real-trail recall. The label set of the science
  gate has no independently confirmed trail, so that recall is `n/a`. The trails under
  "Real exposures" were identified by eye.
- A trail that runs within a few degrees along a diffraction spike and through its
  star is dropped with the spike, unless it is bright compared with it (simulated
  trails are lost at 8 sigma and kept at 20). 0.3.0 kept such trails, together with
  the spikes.
- Trails of about 500 pixels are still missed below about 6 sigma, and so are the short
  pieces of a trail that crosses the corner of a CCD. Long trails are found down to
  about 1 sky RMS at their peak.
- A line between the spikes of two bright stars, or the edge of the ghost of a very
  bright one, can still be flagged as `STREAK`.
- The sky is the mode that SEP estimates. Where the pixel noise is skewed, it lies below
  the median: by 0.16 sky RMS in the z-band exposure 2501491p.

## 0.3.0 - 2026-10-15

Products from a complete configuration (such as a copy of the bundled
`weightmask.yml`) are bit-identical to 0.2.1. Partial configurations now get the
bundled defaults for every key they omit, so their products can change.

### Performance

- The object stage no longer dilates each elongated hand-off component on its
  own full-frame mask. Dilation distributes over union, so that per-component
  pass rebuilt the hand-off mask the stage already had, at a cost of
  components x frame size. On nine real MegaCam CCDs (`--nproc 8`, Apple M2,
  three interleaved runs each) the background/object loop drops from about
  30 s to 5 s per CCD and the exposure from 213 s to 174 s (median), with
  bit-identical products.

### Changed

- The bundled `weightmask/weightmask.yml` is the single source of defaults.
  `--config` (and any dict passed to the Python API) is an override that is
  deep-merged over it; without `--config` the CLI runs on the bundled defaults
  instead of requiring a `weightmask.yml` in the working directory. Previously
  each stage fell back to its own in-code default for a missing key, and those
  disagreed with the shipped file (for example `variance.flat_rel_noise` 0 vs
  0.003, `variance.rescale_variance` off vs on, `cosmic_ray.faint_cr.enable` off
  vs on), so a partial config silently ran a different pipeline.
- Cross-field checks see the merged configuration, so an override such as
  `sep_background.box_size: 2048` must also raise `max_box_size` (default 1024).
- `validate_config` is replaced by `weightmask.config.configuration_errors`
  (returns the list of problems) and `resolve_config` (returns the merged
  configuration or raises `ValueError`). `section_config(name, overrides)`
  resolves one section.
- Stage functions return their results instead of writing them into the config
  dict: `detect_streaks` returns `StreakDetection(mask, report)` (the report is
  also kept in `header_info["streaks"]`), `detect_objects` returns
  `ObjectDetection(added, handoff)`, `estimate_background` takes a
  `diagnostics` dict argument, and `calculate_inverse_variance` takes `gain` and
  `read_noise_e` as arguments.
- Persistence-prior helpers moved from `weightmask.streaks` to
  `weightmask.persistence`.
- `mef.process_all_hdus` no longer takes the CLI `argparse.Namespace`; pass
  `max_workers=` directly. It and `mef.process_hdu` resolve the configuration
  themselves, so partial configs work through the MEF API as well.
- `weightmask.mef` is split: product writers, map assembly and publication live
  in `weightmask.products` (`make_output_writers`, `flush_hdu_output`,
  `store_output_maps`, `rescale_confidence_to_global`, `ProductPublication`,
  `strip_compression_keywords`, `header_with_contract_metadata`,
  `ensure_hdu_extname`), and the cross-chip replica veto in
  `weightmask.replicas` (`streak_catalog`, `clear_chip_replicas`). Helpers used
  across modules lost their leading underscore (`global_median`,
  `effective_tile_size`, `validated_sky_mesh`, `parse_section`,
  `BoundedPrioritySampler`).
- `process_image` and `mef.process_hdu` raise instead of returning six `None`s:
  `ValueError` for inconsistent inputs (flat or keep-map shape, non-binary
  keep-map), `OSError` for unreadable HDUs, `RuntimeError` when no background
  estimator succeeds. `calculate_inverse_variance` raises `ValueError` when its
  method's inputs are missing. The MEF driver still skips such an HDU and the
  CLI still exits 1 without publishing.
- `cli.get_hdus_to_process` and `reconstruct_sky`'s private copy are replaced
  by `weightmask.utils.image_hdus`.
- Output dtypes and the worker count no longer fall back silently: an unknown
  output dtype raises, and `max_workers` is used as given (clamped to the HDU
  count).
- Benchmarks and tests are linted (ruff, including no inline imports); the
  pre-commit ruff hook matches the pixi ruff version.
- The benchmark suite runner, its downloader and manifests, and the synthetic
  simulator moved out of `tests/` into `benchmarks/`: run suites with
  `python -m benchmarks.suite` (the `pixi run benchmark-*` tasks are updated)
  and import the simulator from `benchmarks.simulate`.

### Removed

- The repository-root `weightmask.yml` copy; use
  `weightmask.config.copy_default_config` to write an editable copy.
- The `streak_masking.mode` and `streak_masking.debug` keys (now rejected), and
  `bad.detect_bad_pixels` (use `compute_flat_bad_mask`).
- The `weightmask.MASK_BITS` alias (use `QUALITY_BITS`) and the
  `weightmask.utils.clean_config_dict` re-export (use
  `weightmask.config.clean_config_dict`).
- The undocumented `args.tile_size` override read by `process_all_hdus` (the
  CLI never set it), and benchmark and CANFAR probe scripts nothing referenced.

### Fixed

- Supplying `--dark_image` no longer drops the flat-field bad-pixel mask. The
  dark's hot pixels (and the dead-CCD veto) used to replace the flat mask
  instead of adding to it, so every flat defect lost its BAD flag and kept full
  weight.
- The residual faint cosmic-ray pass protects PSF-like sources with the
  configured `cosmic_ray.psf_fwhm_guess` instead of a hard-coded 3 px.

### Known limitations

- This release does not claim validated real-trail recall. The local MegaCam
  label set has no independently confirmed trail, so that recall is `n/a`.

## 0.2.1 - 2026-10-14

Correctness, I/O safety, and release validation fixes. Masks, skies, weights,
and confidence maps can change from 0.2.0.

### Fixed

- Object detection retains bright first-pass seeds instead of excluding them
  from both passes. Elongated-source sky handoff also works with an empty config.
- Streak refits retain coherent along-trail support instead of choosing a narrow
  fragment and rejecting the whole trail. Hough support can bridge short gaps
  from star masks without treating missing samples as empty sky; minimum run
  length is enforced for isolated runs too. The two linear-feature regressions
  are now pinned by centerline coverage, recovered span, corridor purity, and
  area bounds; those geometry invariants are unchanged by the brightness-veto
  setting.
- A primary streak no longer suppresses the residual RANSAC search for another
  trail. Its sigma threshold uses the measured RMS directly, so changing ADU
  units does not change which residual pixels qualify.
  Rejected clutter models do not consume the accepted-trail budget or stop the
  search. Confirmed Hough bands cross interior source masks with finite science
  and measured RMS; occluded pixels do not supply detection or brightness-veto
  evidence, and unknown-noise gaps remain excluded. Each prediction must retain
  its own coherent support after component vetoes; unrelated crossing trails
  cannot revive a rejected model.
- Cosmic-ray contrast gates measure signal above the sky. Unknown RMS pixels
  cannot seed residual CR detections or authorize negative-sky repairs. Masked
  pixels are excluded from the explicit median-filter background method.
- Non-finite science pixels receive `NO_DATA` and zero weight. Entire invalid
  flat tiles are `BAD`; cached masks are invalidated for this correction.
  Integer bad masks are interpreted per pixel, and mismatched masks are rejected.
- Integer science retains its native saturation ceiling with the canonical
  configuration as well as an empty configuration. Amplifier gains
  use valid local, disjoint sections when mosaic `DETSEC` coordinates do not
  describe the HDU. Invalid header gain/read-noise values use validated defaults.
- A zero or signed, bias-subtracted dark is valid. Dark hot pixels use the HDU
  median plus `dark_masking.hot_sigma` times the robust scatter, rather than
  dividing by a flat-like positive response. Non-finite dark values are `BAD`.
- Output paths cannot alias inputs or other products, including through links.
  Failed FITS writes and partial runs report failure. Invalid YAML section
  shapes and unsupported float16 FITS output are rejected before processing.
  Supplied keep-maps must be matching, finite, binary arrays.
- Confidence normalization uses unclipped weights and the configured percentile
  once per exposure. Compressed outputs track their actual image HDUs.
  Chip-replica clearing restores confidence/raw weights while respecting
  detected-source exclusions.
- Sky reconstruction strips consumed FITS scaling/compression cards, streams
  full-resolution images, and reports reconstruction/write failures.
  Persistence priors require distinct other exposures and accept a later
  compatible extension after a mismatched one.
- Contract inverse variance is sanitized after float32 conversion, including
  overflow/underflow. Direct products reject invalid inverse variance, and
  truncated provenance warns rather than silently becoming empty provenance.
- Flat-mask `tile_size` is honored. Big-endian FITS arrays use native,
  contiguous buffers for SEP. Streak debug output is restored, and obsolete
  perimeter constants and diagnostics are removed.
- Release validation preserves existing `--outdir` contents, checks the newest
  numeric release tag across branches, and independently installs/tests both
  wheel and sdist outside the source tree. Local CI carries deletions, renames,
  links, and quoted filenames correctly, reports test failures, and runs the
  suite once.
- Examples resolve repository configuration independently of the current
  directory and report processing failures. Downloads replace an existing
  science image only after transfer and complete FITS structure checks.
- Test assertions now exercise elongated-source bits, cosmic failures, and
  instrument mismatches. Synthetic injection honors flux/complex settings,
  uses the known read noise, and seeds sweeps and pre-masks deterministically.
  Recall measures recovered truth pixels; tolerated halos affect precision.
- Benchmark gates reject empty, non-finite, failed, or mismatched evidence.
  Reference crops and stage-ablation cells must match their actual inputs;
  dark diagnostics use the production dark detector without self-truth baselines.
  The science gate preserves declared fixture paths and profiles its selected
  FITS input rather than depending on an unrelated cached exposure list.
- Real-image injections add signal to finite, measured pixels; tolerant recall
  counts truth pixels near the mask. Baseline caches include detector inputs,
  configuration, and source. Timing comparisons retain calibration, reject
  self-comparison, and fail on incomplete HDUs; CPU time matches the timed
  region. Pull scatter is centered, and worker scaling requires a one-worker
  reference. Historical scores and timings remain historical.
- CANFAR runs honor manifest thread settings and `--no-wait`, wait for every
  submitted job when requested, and compare masks across all image HDUs and
  matching exposure identifiers.

### Changed

- Removed obsolete variance switches and the old theoretical denominator;
  theoretical inverse variance always uses `g² F² / (S g F + RN²)`.
  Background-only variance is never reduced by source noise a second time.
- Removed ignored saturation selectors, retired streak parameters, the
  `readnoise_keyword` configuration alias, `--max-workers`, and the old
  reconstruction subcommand. Implicit configuration discovery uses
  `weightmask.yml`; sky reconstruction uses `weightmask-reconstruct-sky`.
  Supplied dark frames always use hot-pixel detection, with defaults when the
  section is omitted. Unsupported settings are rejected.
- Package and producer versions come directly from the required version module;
  missing code cannot silently stamp a development version into products.
- `WMSEM` / `INVERSE_VARIANCE_SEMANTICS` now describes the shared units as
  `inverse_variance_adu^-2`, rather than labeling every estimator as a
  flat-fielded Poisson weight. The array schema and quality-bit values stay 1.0.
- Release is manual, dry-run by default, and runs lint/tests before building or
  tagging. Publishing requires `astroai/weightmask` on `main`; version inputs
  are passed as data, validated artifacts are saved, and failed jobs do not
  announce successful releases. The old duplicate publish workflow is removed.
- User docs/examples match the callable API, `NO_DATA` bit, configuration,
  command names, and output behavior. README links work from PyPI.
- Streak detection now drops a chain of the frame's own star trails. On a
  non-sidereal field every star is trailed, so long-and-straight is not evidence,
  and the measured dominant false positive is two or more star trails
  near-collinear enough for the RANSAC pass to join their heads at sky level. The
  frame's own trail angle and median length are estimated per HDU
  (`star_trail_veto`, from the elongated sources the stage already thresholds) and
  a component parallel to them within `length_factor` of that length is dropped;
  `enable: false` restores the previous behavior. Measured on the acceptance
  harness: the flat-less `1851960` HDU 17 crop's STREAK footprint falls from
  4,379 px to 0 px with no injected trail cell lost at any sigma or offset, and a
  sidereal frame of round stars yields no family at all, leaving those masks
  unchanged. Its length window is now measured rather than designed
  (`benchmarks/star_trail_veto_window.py`): the decision flips at 189 px, which is
  3.985x the family's measured length and 3.44x the star trails themselves, so a
  satellite flying parallel to the field's motion inside 3.4 star-trail lengths
  is lost to this rule by design and `length_factor` sets exactly where. A chain
  whose star trails are separated by gaps -- the campaign's geometry -- is
  dropped at every span measured, up to 21x the family length; a chain whose
  segments touch is one component and behaves exactly like the satellite the
  window protects, so length alone cannot separate those two.

### Known limitations

- Streak angular/dashed-trail recovery and the high-brightness veto remain
  limited by the evidence described under 0.2.0; the veto can be disabled.
- Exposure confidence uses a bounded sample per HDU, so its percentile is
  approximate for differently sized detectors. Dark hot-pixel detection assumes
  a mostly healthy HDU with a uniform pedestal; structured darks need calibrated
  per-amplifier/local baselines.
- This release does not claim validated real-trail recall. The local MegaCam
  label set has no independently confirmed trail, so that recall is `n/a`.
  Injected non-sidereal trails are recalled in only a minority of cells at low
  significance, unchanged by `star_trail_veto`.
- `star_trail_veto`'s length condition cannot separate a chain of *touching*
  star trails from a satellite flying parallel to the field's motion: both are
  dropped inside the same window -- up to 3.985x the field's measured star-trail
  length, bounded by `length_factor` -- and both survive outside it. A parallel
  satellite inside that window is a false negative by design, and the local
  corpus contains no such trail, so the cost is measured but not calibrated
  against a real detection. Gapped chains, which is what the campaign's false
  positives were, are dropped at every span measured.
- Axis-aligned detector bands that reach the streak stage are still not vetoed.
  On the 2026-10-14 campaign's flat-less runs they were the largest class of
  STREAK pixels; supplying the flat removes them upstream (measured: 4,379 px to
  0 px on the crop tested), and the persistence prior does the same where other
  exposures exist.
- The full synthetic suite is not a pass. `pixi run benchmark-synthetic` on
  this tree reports average streak F1 0.149, below the unchanged 0.200 gate.
  The CI-sized sparse case passes its own gates. This release does not change
  that gate; it stays open, and the science gate now passes on floors re-derived
  against the corrected instrument, which Qualification states in full.
- The science-gate floors were re-derived on 2026-10-15 (see Qualification and
  `docs/releasing.md`). Two injected trails are still missed at length: the
  400 px, 6 sigma trail scores 0.000 and the 800 px, 8 sigma trail 0.603, while
  both 1500 px trails score 1.000 and 0.998. Faint cosmic-ray sensitivity is
  also unchanged: the corrected instrument measures 0.207 worm and 0.054
  single-pixel recall before and after this release's fixes, so its two floors
  are no-regression guards rather than sensitivity claims.
- Full science benchmarks are opt-in. Historical scores under 0.2.0 used the
  earlier generator and recall metric. Broad multi-seed/angular sweeps and
  other instrument campaigns remain unqualified. Stage diagnostics with a
  global sky and empty initial mask do not establish production-pipeline quality.

### Qualification

`pixi run science-gate` on this tree **passed** on 2026-10-15, under four floors
re-derived against the corrected instrument; the derivation, with both
measurements and both rules, is in `docs/releasing.md` and the release
remediation plan. Do not treat the 2026-10-06 figures (continuous recall 0.753 /
0.903, worm 0.322, single-pixel 0.167) as the candidate result: they were
measured on the superseded harness.

- Artefact false positives on 89 annotated HDUs and 241 labelled artefacts are
  still 0 (rate 0.000) with persistence on. Real-trail recall is `n/a`.
- Injected continuous-trail mean recall on `1013719p` HDU 1 is 0.720 exact and
  0.800 within five pixels, against floors of 0.61 and 0.68. The
  pre-remediation detector scores 0.506 and 0.561 on the same harness, seed and
  config, and fails both floors.
- Two-pass cosmic-ray recall is 0.207 for worms and 0.054 for single pixels,
  which are also the pre-remediation scores. The floors of 0.15 and 0.01 sit two
  binomial standard errors below that measurement and guard against a
  regression rather than claiming that sensitivity.
- The two-HDU timing run completed. It is not a speedup claim.
- The local suite covers both geometry-guarded linear-feature regressions. One
  optional torchfits test skips. A clean export passes lint, expected data/optional
  skips, and entry-point smoke.

## 0.2.0 - 2026-10-02

Streak detection rewritten on measurement, and the measurement code itself
audited. Behavioural changes are listed first because a consumer's masks will
change.

### Removed

- **The Radon rescue** (`mrt_rescue_params`). Measured on 83 real amps it
  accepted on 3, all three false positives, and moved `recall_line` by +0.000
  across 8 of 8 injected-trail cells at 4-12 sigma, two lengths, two seeds. It
  cost 121.7 s/amp of a 125.7 s/amp stage. Removed with its config block, the
  `curate_trail_truth` proposer that read it, and `tests/test_radon_rescue.py`.
- **`_streak_image_core`**, unused since the Canny/Hough stage went.
- **The version literal**, which appeared in five files. Runtime consumers now
  import `weightmask/_version.py`; the packaging copy in `pyproject.toml` is asserted to agree rather than
  trusted, because `ProducerMetadata.version` stamps provenance into every
  output map and a missed update writes a stale version into science products.

### Unchanged, and now pinned

- The two unconfirmed linear features in 996195p HDUs 35 and 36 still satisfy
  the geometry-based corridor invariants at the shipped default, with the
  brightness veto off, and with it wide open. `tests/test_brightness_veto.py`
  asserts those invariants directly. A stage deletion that dropped one of them
  to zero passed the suite green before that test existed.
- Zero of ~1,100 stars fall inside the mask on the two unconfirmed-linear-feature chips.

### Changed

- **The brightness veto is optional.** `max_component_sigma: null` disables it.
  Trails are unaffected either way; a hot column group (10,734 px) and a bright
  star arm (4,385 px) return. Both sit below `max_premasked_fraction`, so the
  pre-masked veto cannot take them. The column is instead catchable without
  reference to brightness, since it is static: it persists at 0.90 across epochs
  of the same field against 0.02 for a trail, which is what `--persistence` uses.
- Corrected the p90 table that config, usage and this file all carried. It read
  "~2 sigma" for trails and "54-66" for bleed; re-measured they are 3.0/3.2 and
  1138/1345, and a star arm at 155 was missing entirely.
- `docs/detector_audit.md` is marked historical and lists the stages it
  describes that no longer ship.

### Measured, for reference

- Full 36-chip MegaCam exposure, one core: **389.9 s** without streak detection,
  **420.4 s** with. The stage is 7% of the run, not the majority of it.
- With `--nproc 8`: 139.6 s, 3.08x. The fall-off is machine saturation, not
  serialisation -- per-chip wall time rises from 11.06 s to 27.14 s as threads
  are added, and the two candidate serial sections measure 2.4 s and 1.0 s.

### Known limitations

- The detector's angular response is limited. On injected trials it recovers
   near-horizontal trails and misses 25-160 degrees. Both unconfirmed linear features are at
  ~1 degree, so the local corpus does not expose this. The response may be
  telescope-specific and was not investigated further.
- `max_component_sigma: 20` is a 6x margin above a sample of two trails. It is
  provisional, and it would suppress a bright satellite constellation without
  anything local revealing it.
- `synthetic_v2` fails its quality gate at F1 0.159 against a 0.200 threshold.
  This predates the work in this release and is unchanged by it.

### Historical engineering record (not current release evidence)

The following measurements document superseded MRT/Radon and detector-stage
chronology. They are retained for reproducibility and are not claims about the
current shipped detector or release qualification.

### Per-stage findings behind the release

### Sparse RANSAC keeps its place, and its price is 0.82 s/amp

The third stage of the same question. On 224 real amps RANSAC runs on 222,
accepts on 0, and costs 184 s of the 782 s stage -- 0.82 s/amp, 24%. Measured on
its own remit, dashed trails:

| injected trail | with RANSAC | without | |
|---|---|---|---|
| 1500 px dashed, 12 sigma | 0.167 | **0.000** | RANSAC is the only finder |
| 800 px solid, 12 sigma | 0.165 | **0.000** | RANSAC is the only finder |
| other 14 cells | equal | equal | no effect |
| cells helped / hurt | 2 / 16 | | **0 hurt** |

So it stays, for the same reason contours stays and the rescue did not: it is the
sole finder in the cells where it helps and costs recall in none.

Two things about this measurement that are worth not getting wrong.

The timing column of the recall grid cannot price this stage. RANSAC is gated by
`sparse_on_primary_weak_only`, and on the injected grid the gate is shut in
**94 of 96 runs** -- the prescreen has usually already succeeded, so RANSAC is
never entered. Its measured cost there is -0.1 s/run, which is noise, and
negative cost is the signature of a stage that did not run. The honest price is
the real-amp sweep's 0.82 s/amp, where the gate is open on 222 of 224.

The grid was extended to inject dashed trails at all. RANSAC's stated job is
dashed-trail recovery, and the first version of this grid only injected
continuous ones -- which would have measured it on inputs it was never built for
and returned a clean +0.000 for the wrong reason. That is the same error as
judging contours on real amps alone, caught by asking what the stage was for
before measuring it.

`benchmarks/streak_recall_floor.py` now sweeps `{solid, dashed}` for every
(length, sigma) cell and records `dashed` in each row.

### Contours keeps its place; the instrument that decides is now reusable

The Radon rescue was removed below because it cost 121.7 s/amp and found nothing.
Contours has the same two surface signals -- 0 acceptances on 224 real amps, and
44% of what the stage now costs -- and the opposite answer underneath:

| injected trail | with contours | without | |
|---|---|---|---|
| 800 px, 6 sigma | 0.167 | **0.000** | contours is the only finder |
| 800 px, 8 sigma | 0.167 | **0.000** | contours is the only finder |
| other 6 cells | equal | equal | no effect |
| mean gain | **+0.042** | | costs 3.3 s/run, 56% of the stage |

Contours costs recall on **0 of 8** cells. That asymmetry is the whole result:
the rescue moved recall by +0.000 everywhere, contours is the sole reason some
injected trails are found at all. Per-amp, the whole gain is on 1013719p:9 at
seed 0, where houghpeaks reaches 0.000 and contours reaches 1.000.

The two stage runs of `benchmarks/streak_recall_floor.py` that produced this are
the same instrument that killed the rescue, so the comparison is like-for-like:
same amps, same grid, same production input path, stages switched by their own
config block rather than by monkeypatching.

`benchmarks/streak_recall_floor.py` now takes `--disable {contours,houghpeaks,ransac}`
(repeatable). A stage switch that is not in that list is a `ValueError` rather
than a silently ignored flag -- the failure mode this whole section is about is a
knob that looks connected and is not.

### Delete the Canny/Hough stage, and stop a re-mask of known-bad pixels

Measured over 56 real MegaCam amps (every 4th HDU of six exposures, production
inputs captured from the `process_image` streak stage), the `satdet` stage --
multi-scale Canny + probabilistic Hough + segment clustering -- **ran on 56 of
56 amps, accepted a candidate on none, and explained zero pixels of any final
mask: 1,543 s across the sweep, 27.5 s per amp.**

It is not mis-tuned. Sweeping `confidence_threshold` from 0.22 down to 0.02
produced zero acceptances on six amps including both known unconfirmed linear features. Sweeping
the Canny thresholds from 0.06/0.22 up to 0.60/1.30 left acceptance at zero
too. Internally the stage is not idle -- it produces ~131,000 Hough segments and
~5,300 clusters on a 9.8 Mpix amp -- but only 16 clusters survive its own gates
and **the closest survivor is 1,357 px from the known unconfirmed linear feature**, so the
trail is not in the stage's own candidate list at any setting. Its
`min_cluster_segments` gate is also undocumented: the config's `min_segment_
accept` gates a different, later check.

Removed: `_detect_streaks_satdet` and 13 helpers only it called, plus
`_StreakImageCache` and the three unmasked-retry config knobs.
`_refine_trail_mask`, `_sample_trail_strip` and the rest of the strip machinery
survive -- houghpeaks, contours and the rescue all use them.

**All four unconfirmed linear-feature detections in 996195p are bit-identical before and after** (1286,
584, 12001, 11034 px), so nothing was lost. HDU 35's streak stage went 37 s ->
1.2 s, because the prescreen's own detection is now enough to skip the rescue;
HDU 1 is 37 s -> 31.5 s, where the rescue still runs.

The rescue gate was rewritten while the stage it depended on was being deleted.
It used to be `low_confidence`, a flag owned by satdet, combined with a
`prescreen_confirmed` heuristic -- a cost optimisation that could veto a more
sensitive detector. It is now a statement about the image: the rescue runs unless
the prescreen has already masked enough to have handled the frame.

**Pre-masked veto.** A component lying mostly inside the mask the pipeline already
carries is not a new finding. The dominant false positive on real amps is a
saturated star's bleed: 45% of its pixels are already flagged, against **2%** for
an unconfirmed linear feature -- a factor of 22, and free to compute because both masks
are already in hand. Applied per component so a stage returning both a bleed and
a trail keeps the trail, and to all four stages. On 996195p this removes the two
false positives (HDUs 1 and 16) and leaves both unconfirmed linear features untouched.

**Who owns the survivors?** Bit attribution in the final mask says 97% of the
dead-column pixels carry `STREAK` and nothing else, so this is not a duplicate
label -- `bad.py` genuinely does not own them. It detects bad columns *from the
flat*, and in `1013719p` HDU 5 those columns are ordinary in the flat
(median 1.0108 vs a flat median of 0.9967). They are instead at 97-99.5% of the
`SATURATE` level (column medians 62,069-63,663 against `SATURATE = 63,973`), so
the saturation stage misses them by a hair. The same structure appears in all
three epochs of the QW322 pointing, so it is static.

**Brightness veto** (`mask_params.max_component_sigma`, default 20). As a
multiple of the local background RMS at p90, measured on real amps:

| feature | p90 |
|---|---|
| unconfirmed linear feature (996195p HDU 35/36) | 3.0 / 3.2 sigma |
| saturated-star bleed | 1138 / 1345 sigma |
| bright star arm | 155 sigma |
| near-saturated column group | ~2000 sigma |

**Optional and uncalibrated at the high end.** `max_component_sigma: null`
disables the veto. Setting it that way leaves both unconfirmed linear features byte-identical
(12,001 and 11,034 px) and lets two artefacts back in: the column group
(10,734 px) and the star arm (4,385 px), both of which sit below
`max_premasked_fraction` so the pre-masked veto cannot take them. The column is
alternatively catchable by persistence -- it is static, so it holds at 0.90
across epochs of the same field against 0.02 for an unconfirmed linear feature -- via the CLI's
`--persistence`; the star arm holds at 0.41 and is not reliably caught that way.

The threshold itself is a 6x margin above a sample of **two** trails. That is a
provisional setting rather than a measured constant, and it would suppress a
bright satellite constellation without anything local showing it. Pinned by
`tests/test_brightness_veto.py`.

Both unconfirmed linear features survive **byte-identically** (12,001 and 11,034 px). The
column components fall 10,773 -> 7,182 and 9,256 -> 5,785: the veto removes the
saturated core but not the ~3-sigma halo around it, so it is a partial fix for
that class. This is a stopgap; a pixel at 99% of `SATURATE` arguably belongs to
the saturation stage, which is a wider change than this stage should make on
its own.

**No confirmed satellite trail exists locally, and an attempt to build one
failed.** The two faint linear features in `996195p` HDUs 35/36 are unconfirmed
(60-90 sigma after line integration, row median 34 e- against 40 e- noise,
i.e. genuinely marginal) but nothing confirms either as a satellite: their
fitted sky position angles differ by 1.74 deg once the 0.15 deg chip rotation is
removed, roughly 18x the fit uncertainty, so they are probably two separate
features rather than one trail, and there is no sibling epoch locally to test
persistence against. A first attempt at a stability fixture was discarded
because its independent line-integration fit reported the feature 66 px from
where the detector puts it; the cause was a scoring bug in the fit, which
rewarded raw line sums so a few bright pixels at y=3220 (row median 0.49 e-
outlived the unconfirmed linear feature at y=3180, row median 34 e-). The detector was right.

Consequence: **the repository still cannot measure confirmed real-data trail recall.**
The veto thresholds are currently justified by one unconfirmed linear feature and a
0.25 pre-masked fraction, not by a recall measurement. That is the honest state.

### Streak benchmarks were scoring a code path production never runs

`score_trail_truth.py` and `streak_inject.py` each built their own detector
inputs: one `estimate_background` pass over the raw frame with an all-False
exclusion. Production does neither. It iterates the background (preliminary pass,
then cosmic-ray and bleed masking, then a final pass over the accumulated mask)
and it hands `detect_streaks` a populated
`interim_mask_bool | final_obj_mask | detector_prior`. Both benchmarks therefore
measured something the pipeline never executes.

Three separate things followed from that, and the first two were wrong:

1. **The committed false-positive baseline was the background stage's error
   attributed to the streak stage.** A single unmasked pass leaves the chip-fixed
   columns and rows in `data_sub` as bright linear features. Re-scored on the
   production path, on the same 8 HDUs and the same 32 labelled entries: **8
   false positives (rate 0.250) -> 1 (0.031)**, gate 0.100, so the gate passes
   where the committed run recorded 0.124 and failed. Seven of the eight HDUs go
   to zero. `houghpeaks` scores 0.000 on the same inputs for 12 s against 567 s
   for the full cascade.
2. **The `bin` recall table in `weightmask.yml` cannot be used to pick a knob.**
   It was measured on the same non-production path, so the documented
   non-monotonicity (bin=1 scoring 0.36 at 6 sigma where bin=4 scores 0.94) was
   never a resolution trade. The pick in that comment is withdrawn pending
   re-measurement.
3. **The `prescreen_confirmed` suppression is not the recall defect it looked
   like.** It was the natural suspect -- the cheap prescreen accepting something
   skips satdet and the Radon rescue. Flipping
   `satdet_params.skip_when_prescreen_confirmed` to `false` on injected trails
   moved the cost from 6.0 s to 22.6 s and left recall **exactly unchanged** at
   0.101. Rejected.

The scoring tally was checked against the committed totals before any comparison
was drawn: the method reproduces 30 FP / 241 entries on the full set exactly.

`benchmarks/production_inputs.py` replaces the hand-rolled inputs with a capture
of the real `process_image` streak stage, so the harnesses cannot drift from the
pipeline again. It raises rather than falling back if the streak stage is not
reached, because a silent fallback is the defect. The score artifact now records
the config path, its sha256 and the `streak_masking` block; the 2026-09-18
artifact recorded none, which is why its timings could not be reconciled with a
direct measurement. Five new tests in `tests/test_production_inputs.py` pin the
capture to production and were each mutation-checked.

### Verified against real data

Every performance change in the audit below was checked end-to-end, not just per
change: mask, inverse variance, weight, confidence and sky products for three
real MegaCam amps of `1013719p` (4644x2112, 29.4 Mpix total), streaks enabled,
`weightmask.yml` unmodified, against the pre-audit revision `0811166`.

**All 15 arrays bit-identical: zero differing pixels, max|diff| exactly 0.** The
throughput work cost nothing in output on real data.

- Saturation tail histogram: 1285 ms -> 47 ms per 9.8 Mpix amp, by binning only
  the pixels in the tail instead of letting `np.histogram` sort all 9,811,968 of
  them to count the 510 that lie in it. Exact -- counts are integers, so there is
  no summation order to preserve.
- Sky mesh reconstruction: 4.4x and bit-identical, via the `axis=0`/`axis=1`
  form of the same cubic spline. Note this is the mesh<->full-res inverse used
  when reading a stored sky product, not the per-CCD path, so it is not counted
  toward CCD throughput.
- `variance`: `np.divide(..., where=)` in place of boolean fancy-indexing.
- `mef`: dropped redundant `np.array(..., copy=True)` around FITS reads, and
  `astype(copy=False)` on reads. `fitsio.read()` returns an owning, writable
  array for plain and RICE_1 tile-compressed images alike, so this is not an
  mmap alias.

### Correctness and performance audit (bugs found and fixed)

Continuation of the audit below, covering the MEF/CLI input layer:

- **Fixed: the documented CFITSIO input form did not work.** `validate_input_files`
  stat'ed the raw string, so `science.fits[1]` failed with "Input file not found"
  before the spec was ever parsed — while `docs/usage.md` advertised exactly that
  form and `weightmask-reconstruct-sky` honoured it. The spec is now stripped
  before the filesystem is touched.
- **Fixed: a silent trap in the auxiliary inputs.** `--flat_image x.fits[2]` was
  parsed into a variable nothing read, so the flat was matched by index anyway
  and the explicit HDU was silently ignored. An `[N]` on `--flat_image`,
  `--dark_image` or `--badpix_mask` is now rejected, since those are matched to
  the science HDU by index. Also removed the dead binding, and `--hdu` now says
  when it overrides an `[N]` in the input spec.
- **Fixed: a wrong-shaped sky product.** `reconstruct_sky_mesh` returned `(h, 1)`
  when the mesh had a single node column — reachable for any HDU narrower than
  the mesh box, e.g. 30 px wide with `box 32` — and wrote it without complaint.
- **Fixed: a silent repeated cost.** An unwritable bad-mask cache directory (the
  normal case for a read-only VOSpace flat, where the cache cannot live next to
  the file) produced no output at all, while the ~20 s/HDU median filter was
  recomputed on every run. It now warns and names `bad_mask_cache_dir`.
- **Fixed: a partial run exited 0.** `run_pipeline` only failed when *nothing* was
  processed, so a run with a failed CCD wrote fewer data extensions than there
  were science HDUs and still reported success — and from the first skipped HDU
  onward, extension position no longer matched the science HDU. A short run now
  exits non-zero and says how many were written; `EXTNAME` is documented as the
  authoritative source index.
- **Fixed: the contract could launder a mask or a non-finite weight.**
  `canonical_quality_mask` cast an `int64` mask with `astype`, wrapping modulo
  2^32, so any flag at bit >= 32 vanished and that pixel was given **full
  weight** — the exact failure the quality mask exists to prevent. Wider-than-
  uint32 inputs are now refused. `WeightMaskProduct` also accepted `inf` and
  `NaN` weights, because `x < 0` is False for both; the validator now requires
  finite weight and confidence.
- **Documented:** the persistence prior is a prior on the *streak detector* only.
  Those pixels are withheld from streak detection so detector-fixed structure is
  not reported as a trail; they are not bad pixels, keep their normal weight and
  carry no quality bit.

- **Fixed: a silent unit flat.** A flat MEF shorter than the science MEF left
  `hdu_flat_obj = None`, so `process_image` substituted `F = 1` and printed one
  `INFO` line. Every affected CCD got unflat-fielded weights and the run still
  reported success. A short flat or keep-map now fails the HDU with a reason
  and writes no products. This also exposed a flaw in an existing test that had
  been passing *because* of the bug (science written with an empty primary
  against a single-image flat, off by one).
- **Fixed: a silent dark.** A dark frame shorter than the science MEF was
  ignored with no log output at all, losing dark-derived hot-pixel rejection.
- **Fixed: `scale_to_100` produced a mislabelled, then destroyed, product.**
  With `confidence_params.scale_to_100: true` the file holds 0-100 but the
  header claimed `normalized_weight_0_to_1`; and because
  `normalize_scope: per_exposure` is the default, the global rescale then ran
  `np.clip(data * factor, 0, 1)` over it, flattening everything above 1 % of
  the normalisation to exactly 1.0. The clip now follows the map's actual range
  and the semantics card is `normalized_weight_0_to_100` when scaled.
- **Fixed: `detect_objects` raised `UnboundLocalError` on every frame with zero
  detections**, reporting a normal outcome as `ERROR: Object detection failed`.
  The returned mask was always correct, which is why the existing
  empty-input test never caught it — it asserts the mask, not the log.
- **Fixed: `"--5"` in a config value aborted config loading** with a traceback
  instead of passing through as a string.

The two boldest claims from the review that preceded these — that
`ellipse_k: 3.0` empties the `DETECTED` mask, and that `amplifier_gain_map`
cannot handle a `fitsio.FITSHDR` — were both measured and refuted.

### Correctness and performance audit (round one)

A two-round review of every module except `streaks.py` (which is 65 % of per-CCD wall time
and is being left for its own round). Both rounds were about checking that an optimisation
is actually behaviour-preserving, which turned out to matter more than the optimisations.

**Three latent bugs, each invisible to the test suite as it stood:**

- **Flat field silently dropped.** An attempt to skip re-reading the flat when the bad-pixel
  mask was precomputed was wrong: `process_image` uses the flat as the *actual* flat field
  for the variance/weight math, not just for the bad mask, so skipping it substituted a
  unit flat and disabled flat-fielding on every parallel run. Undetectable by the suite
  because every test flat is an array of ones. Pinned by
  `test_process_hdu_still_passes_the_real_flat_when_bad_mask_is_precomputed`.
- **`build_weight_product` mutated the caller's quality mask.** A `copy=False` cast in
  `canonical_quality_mask` aliased a `uint32` input, so the `INVALID_VARIANCE` pass wrote
  bits into the caller's array -- including the mask that gets written to disk. The copy is
  load-bearing and is now documented as such; pinned by
  `test_build_weight_product_does_not_mutate_the_callers_quality_mask`.
- **Stale inverse-variance position in the chip-replica veto.** The raw-weight branch reused
  an `ipos` that was only assigned inside the weight-map branch, so
  `--out-weight-raw` without a weight map raised `NameError` on the first HDU or restored
  from the *previous* HDU on later ones. Pinned by
  `test_raw_weight_restore_does_not_depend_on_the_weight_map`.

**Performance (all verified output-preserving):**

- **Saturation: 1285 ms -> 47 ms per 9.8 Mpix amp.** `estimate_saturation_robust_clump`
  built its 100-bin histogram with `np.histogram(finite_data, bins=<edges>)`. With explicit
  bin edges numpy sorts the entire input while discarding everything outside the edge
  range -- sorting 9,811,968 float32 values in order to count the 510 that lie in the
  saturation tail. Restricting to the tail first and binning only that is exact (counts are
  integers, so there is no summation order to preserve), asserted equal to `np.histogram`
  over 300 fuzzed bin-edge cases. `_estimate_plateau_tail` already did this; the two are
  now consistent. This stage was *absent* from the cProfile rather than cheap, because at
  ~1.3 s/amp it fell below the top-35 cutoff.
- **Sky mesh: 4.4x, bit-identical.** `reconstruct_sky_mesh` built one `CubicSpline` object
  per column and per row; the `axis=0`/`axis=1` vector form is the same spline evaluated
  in bulk. Note this is the mesh<->full-res inverse used when reading a stored sky product,
  not the per-CCD path.
- `variance`: `np.divide(..., where=)` instead of boolean fancy-indexing, which also stops
  dividing by zero outside the valid region.
- `mef`: dropped redundant `np.array(..., copy=True)` around FITS reads in the chip-replica
  veto and used `astype(copy=False)` on reads. `fitsio.read()` returns an owning, writable
  array for both plain and RICE_1 tile-compressed images, so this is not an mmap alias.
- `satur`: the finite-pixel sample is computed once and threaded through instead of
  re-running `np.isfinite` in each of the three estimators.

**Debuggability:**

- The perf harness could report a physically impossible throughput. `--resume` appends each
  checkpointed exposure to the report (so its pixels and stage times count) but `continue`s
  without running it, while `total_wall` times only the checkpoint walk: the committed
  `test_outputs/perf/megacam_perf_after.md` shows `total_wall=0.0s` (really 5.479e-5s, hidden
  by the `:.1f` format) beside `mpix/s=64442323.708`, against a true 0.073. Throughput is now
  refused rather than faked, resumed records are tagged, and `hdu_wall_s > 1.5x total_wall_s`
  raises a disagreement warning. Those "after" artifacts were a mixed-provenance measurement,
  so the earlier round's headline perf numbers are re-measured rather than trusted.
- `cosmics` reports which astroscrappy pass failed instead of one generic message, and the
  faint-CR enhancement mode is validated before any detection so a bad config value raises
  instead of being swallowed. `objects` likewise names the failing SEP pass.
- Previously silent skip paths now warn: chip-replica position/shape mismatches, missing
  individual masks, an invalid global confidence p99, unavailable dark HDUs, unusable
  GAIN/RDNOISE headers, and a weight restore that fails after the mask was already rewritten.
- `WeightMaskProduct` now validates shape, dtype and range on construction.
- New `sep_background.edge_artifact_thresh` (default 50.0) replaces a hard-coded constant in
  the edge-artifact check, which also now uses `nanmedian` so NaNs cannot poison the result.

### Curated real-MegaCam label set (new)

Closes the gap the first two passes named: every detection threshold was still being tuned
against injected trails, which do not reproduce the clutter that drives them.

- Added `benchmarks/curate_trail_truth.py`, which labels real pixels from evidence the
  scored detector cannot produce on its own: four independent proposers, cross-CCD
  corroboration in the shared tangent plane of the MegaCam mosaic, then chip-replication,
  cross-exposure-persistence and axis vetoes, and finally an independent along-line ridge
  measurement in raw counts against a 25-60 px off-line background band.
- Committed `benchmarks/trail_truth/megacam_real_labels.json` (241 labelled real-detector
  regions over 4 exposures and 2 readout formats), its row-by-row review sheet, and
  `benchmarks/score_trail_truth.py` to score any detector against it.
- **Result: no confirmable real trail in the local MegaCam corpus.** Over ten exposures and
  364 HDUs every long bright line resolves to a chip-level defect: CCD `8351-11-4` has 3072
  of its 4644 rows above 20 sigma in one column (66 %), and every chip carries a bright band
  at `y ~ 4590` across the full width. The production detector's earlier positives on
  `1013719p` (30,416 px over 7 CCDs, 19,151 on one) are consistent with a single full-height
  4-px column band, not a trail. The committed set is therefore a false-positive benchmark.
- Measured with it: `houghpeaks` and the production `streaks` path each mask **30 of 241**
  labelled real-clutter regions (12.4 %, ~6 % of artefact pixels) -- mostly chip-fixed
  structure the cross-exposure layer proves is on the detector. The extra ~570 s of
  production work over the prescreen buys nothing on this axis. This is the first
  real-clutter streak measurement in the project; the default gate
  (`--max-artefact-fp-rate 0.10`) documents it as currently failed.
- Fixed three defects the curation exposed in its own tooling, each of which had produced
  convincing wrong labels first: the Radon proposer re-introduced the **mirror** bug in the
  line convention; `line_to_mosaic` canonicalised the line's normal sign but not its offset,
  so mirrored chips let two parallel lines on opposite sides of the mosaic share a
  representation; and the cross-CCD test initially produced sixteen bogus trail groups from
  pairs of bad columns.
- Added `tests/test_trail_truth.py` (22 tests): fixture invariants that make a label
  unaddable without evidence, plus unit tests for the mosaic-geometry and ridge helpers.

Second pass on the same data, verified end-to-end on one **complete 36-CCD MegaCam
exposure** (`1013719p`, 353 Mpix, 4 workers, `--all-products`): **1676 s -> 1180 s wall
(-29.6 %, 46.6 -> 32.8 s/CCD)**, streak stage 5702 -> 3819 CPU-s, and all **11 products x
36 CCDs pixel-identical** to the previous revision (407 HDU comparisons, same EXTNAME, same
dtype, 0 differing pixels) -- the speedups below cost nothing in output on real data.

- Fixed: the Radon rescue built the **mirror** of every candidate line. `radon`
  parameterises a line reflected relative to the Hesse convention
  `_candidate_from_rho_theta` assumes, and the rescue passed radon coordinates straight
  in, so at every oblique angle the strip refiner was handed a line that does not exist
  in the image (rejected as `no_support`). Only near theta = 0 do the two conventions
  agree, which is why the rescue could only ever propose the chip's near-vertical column
  artefacts. Injected-trail recall for this stage went from 0/4 cases to 4/4 (recall
  0.90/0.91/0.36/0.90 for 60/12/6/4 sigma trails); the conversion is pinned by a
  calibration test over eight (angle, offset) injections.
- Streaks: the Radon transform now pads to the true diagonal (`ceil(hypot(h, w))`) instead
  of skimage's `sqrt(2) * max(shape)` -- 5102 vs 6568 per side on a MegaCam CCD, ~40 %
  fewer pixels per angle.
- Streaks: peak significance is measured over the geometrically valid rho range only. The
  old per-column `mad_std` was taken over a column that is mostly zero padding (4628 of
  6568 entries at theta = 0), so its MAD was 0, a hard-coded `1.0` fallback took over, and
  every value in that column read as a million-sigma detection that no threshold could
  reject. A relative floor (`mrt_rescue_params.sigma_rel_floor`) replaces the fixed one.
- Streaks: new `mrt_rescue_params.sinogram_highpass` (default 101 samples) subtracts a
  moving median along rho before significance is measured, removing the broad star bumps
  that otherwise dominate the per-angle MAD (measured 180 -> 9 on a synthetic field, and a
  trail's own significance 51 -> 1468).
- Streaks: new `mrt_rescue_params.bin` (default 1) mean-bins the projection image; 4 gives
  ~1.6 s instead of ~20 s per CCD, with the measured per-case recall table in the config
  comment.
- Streaks: new `satdet_params.skip_when_prescreen_confirmed` (default true) skips the
  full-resolution multi-scale Canny/Hough sweep when the binned-Hough prescreen already
  accepted a trail -- **-24.5 s per CCD**, with bit-identical streak masks (0 differing
  pixels) on a clean field, a bright-trail field and a bright+faint field.
- Background RMS: the `inf` sentinel that `estimate_background` writes for unmeasurable
  pixels (7.1 % of pixels and 150 of 2112 columns on a real MegaCam HDU) now has one
  documented reading per consumer: detection thresholds treat those pixels as inert,
  rejection/quality gates substitute a robust value. This removes the four call sites that
  used `np.nanmedian` on a sentinel-bearing map, which silently flipped meaning once more
  than half a chip was unmeasured (`nanmedian` ignores NaN, not `inf`). SEP's own handling
  of `err=inf` was verified correct and pinned by a test.
- Fixed: a divide-by-zero warning from the `rms_map` variance method on degenerate input.
- Cosmics: new `cosmic_ray.single_pass` (default false) runs one loose L.A.Cosmic pass
  gated by the morphology filter instead of two passes. Measured on a real HDU it is 37 %
  faster with lower false positives but single-pixel completeness collapses from 0.207 to
  0.013, so it is off by default; the numbers are in the audit.
- Benchmarks: `streak_inject.py` is a swept grid with TSV output, `--mask-path`/`--seeds`
  and no hardcoded data paths; `cr_faint_curves.py` gained the same treatment plus the
  config variants the cosmics decision needed. A fast recall-floor / false-positive
  ceiling test (`tests/test_streak_recall_floor.py`) now runs in CI.

Throughput work on real MegaPrime MEFs (measured -32.8 % per-HDU wall time, products
byte-identical apart from the documented naming change).

- Streaks: the mask-independent preparation (15x15 median filter + disk(3) top-hat) is
  computed once per array and shared across the satdet prescreen, the corridor build and
  the unmasked retry, instead of up to four times.
- Streaks: `regionprops`-per-component edge pruning replaced by a vectorized reproduction
  of skimage's perimeter (12x faster per call, identical keep/drop decisions).
- Streaks: the Radon MRT rescue is now switchable via `streak_masking.mrt_rescue_params.enable`
  (~35 s and ~350 MB per 9.8 Mpix HDU); default `true` keeps existing behaviour.
- Flat bad-pixel masks are cached on disk per flat HDU (`flat_masking.bad_mask_cache`,
  `flat_masking.bad_mask_cache_dir`), removing ~20 s per HDU per exposure that shares a flat.
- MEF: each HDU's products are written and released as they are produced; peak memory no
  longer scales with the number of CCDs in the file.
- Output HDUs are named after the CCD identifier (`MAP_8341-7-5`) instead of the HDU index
  (`MAP_HDU1`), falling back to the old scheme when the header carries none.
- Fixed: faint-CR morphology gate used skimage's deprecated axis-length properties
  (removed in skimage 2.0).
- Fixed: fitsio was passed `compress="NOT_SET"` for uncompressed output, which it warns
  about and ignores.

## 0.1.0 - 2026-09-08

First tagged release of the classical weightmask pipeline (`pip install weightmask`).

- CLI: `weightmask` (MEF-capable) and `weightmask-reconstruct-sky`
- Products: weight or confidence, quality mask, inverse-variance, sky, optional per-contaminant masks
- Quality bits: BAD, SAT, CR, DETECTED, STREAK, INVALID_VARIANCE (`set_means_flagged`)
- Theoretical core plane is an F² sensitivity weight `g² F² / (S g + RN²)` (Poisson+RN at F=1). Canonical YAML also enables `flat_rel_noise` and `rescale_variance`.
- Sky mesh encode/decode uses the same clipped SEP node abscissae
- Config: canonical `weightmask.yml`; unknown top-level keys rejected; `WeightMapGenerator` fails closed

Known limitations: one gain/readnoise per HDU; real-data benchmark suites need external labels.
