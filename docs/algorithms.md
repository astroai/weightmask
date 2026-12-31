# Algorithms

weightmask flags contaminants on a detrended FITS image and attaches a
per-pixel weight. Use that weight for stacking or for single-exposure work
(shape measurement, forced photometry, profile fitting, difference imaging).
Processing is per HDU, in this order: bad pixels, saturation cores, a
preliminary sky (for bleed and CRs), bleed grow, cosmic rays, iterative sky and
objects, inverse variance, streaks, then weight and confidence. Config keys
live in the canonical [`weightmask.yml`](../weightmask/weightmask.yml).

Quality bits use `set_means_flagged` polarity. `DETECTED` is informational by
default and does not zero weight. `BAD`, `SAT`, `CR`, `STREAK`,
`INVALID_VARIANCE`, and `NO_DATA` do.

## Bad pixels (`BAD`) and missing data (`NO_DATA`)

**What.** Dead or hot pixels, dead columns and dead CCDs (`BAD`), and pixels
without a measurement (`NO_DATA`): non-finite science pixels, prescan/overscan
regions outside `DATASEC`, and pixels an archive blanked with 0. They have no usable
sky response and receive zero weight.

**Method.** On a real flat, the median of a local box estimates the illumination.
Pixels whose ratio to that median is outside `[local_low_thresh,
local_high_thresh]` are flagged. Counting how many pixels of the box lie above and
below the two limits settles this for nearly every pixel; the median itself is
taken only for the rest. Optional column detection marks low-response
columns from the derivative of the column median. With no flat, the pipeline
uses `F = 1` and skips this flat-based `BAD` step. Pixels outside the header's
`DATASEC` bounding box (when smaller than the HDU array) are flagged as
`NO_DATA` (`detect_non_illuminated`), as are non-finite science values. A `DATASEC`
that reaches beyond the image, or covers half of it or less, is ignored: it describes the frame before it was
trimmed, or one CCD of a mosaic. Non-finite flat pixels remain `BAD`, including entire invalid tiles.

Calibrated archive frames, such as the `p` files of CFHT MegaCam, hold 0 in dead
columns, dead spots and lost readouts. These pixels are `NO_DATA` too
(`detect_blanked_pixels`), or they would pull down the sky and the noise around them.
In a sky-subtracted or very faint frame 0 is an ordinary value, so the rule applies
only when the median of the other pixels is at least `no_data.zero_sky_sigma` (5)
times their robust scatter. 0 switches it off.

A column can also hold a wrong level that the archive does not mark. In MegaCam
exposure 2501491p, over 100 columns, most of them beside a blanked one, hold twice the
sky for up to 4,600 rows. `detect_bad_columns` compares the median of every column with
the columns up to 12 pixels away, in blocks of 64 rows. One or two columns that stand
`bad_columns.sigma` (5) sky RMS or more above or below them over two blocks in a row are
`BAD`, with or without a flat, when the columns beside them hold less than a tenth of
that offset. A pair can also be one dark and one bright column, where the second holds the
charge that the first lacks. In blocks of 512 rows a quarter of `sigma` is enough, because the median of a
long column is known better. That finds dead columns where the sky is so faint that 0 lies
only 4 sky RMS below it, as in the u band. A star arm or a trail along the columns is at
least as wide as the seeing, so its edges are not that sharp. The image must be divided by its flat, as everywhere
in the pipeline: a raw frame shows the response of each column. 0 switches it off.

These extra `BAD` sources run in the CLI/MEF path (`process_all_hdus`), not in
single-array `process_image`:

- `dead_ccd_*`: a CCD whose flat median is a MAD outlier versus its siblings
  is flagged entirely.
- `--dark_image`: dark values above the HDU median plus `hot_sigma` times
  the robust scatter (`1.4826 × MAD`), and non-finite dark values, become `BAD`
  using `dark_masking.hot_sigma` (default 8). When more than half of the pixels of an
  integer dark hold one value, its MAD is 0, and the scatter is the largest that
  rounding can hide in this way (0.74 ADU). A zero dark is valid. This criterion assumes
  a mostly healthy HDU with a uniform pedestal; structured darks need a
  calibrated per-amplifier or local baseline.
- `--badpix_mask`: keep-map (`0` = bad, `1` = good).

**Config.** `flat_masking`, `dark_masking`, `no_data`, `bad_columns`.

## Saturation and bleed (`SAT`)

**What.** Pixels at the analog full well, plus charge that bloomed along the
column.

**Method.** A guarded histogram clump on the high-ADU tail, then the highest value that
many pixels share if that clump fails the guard, then the first present header
keyword in `saturation.keyword` as an advisory fallback, then
`effective_full_scale` / `fallback_level`. The division by the flat and the
subtraction of the sky spread the saturated pixels over a few percent. When they pile up
below the level found this way, the level moves down to the start of the pile-up: the lowest
bin of 2% of full scale with at least 20 pixels and five times as many as the bins
below it. When most pixels lie above full scale and no header gives a level, as in a sum of
many exposures, there is no saturation level and nothing gets `SAT`. Saturated cores
are grown up and down the CCD column until the data fall back toward sky, then
dilated horizontally (`bleed_grow_horizontal`).

**Config.** `saturation`.

## Sky

**What.** A smooth background map used for object detection, streak
detection, and the Poisson term in the weight. Optional compact mesh for
archive storage.

**Method.** Default is SEP's SExtractor-style mesh background
(`sep.Background`) with iterative object masking (`sep_background.iterations`);
zero skips the object-mask refinement while retaining preliminary and final sky
estimation.
The explicit median-filter method fills excluded pixels from their nearest
valid neighbors before filtering. Fallbacks when SEP cannot run: crowded frames (`mask_threshold` is the masked
*fraction* of the pixels that hold data, not an object cut) switch to global SEP. SEP measures a box only when
half of its pixels are free. If no box is, larger boxes are tried up to `max_box_size`.
When these fail too, the sky is the median of the free pixels
(`robust_median_fallback`), then optional `smooth_surface`. `median_filter`
is an explicit method, not a fallback rung. Negative interpolation overshoots
next to bright masks can be filled from neighbors when the science pixels
agree with the fill (`dip_repair_*`). The RMS map dips in the same way beside a box
with a far larger scatter, such as one with overscan in it. Where it falls below half
of the RMS of the boxes around, it gets the smallest of theirs.

The mesh is smooth and cannot follow the step between the two bias levels of a raw
frame. A step of more than the noise of a pixel where two amplifiers of an HDU meet is
measured there, taken out of the working copy of the image, and put back into the sky
product. It needs the amplifiers' sections in the header (see
[Inverse variance](#inverse-variance-weight-and-confidence)). This keeps the line where they meet out of
`STREAK`, but raw frames still show their bad columns and the response of each pixel:
detrend them first.

Mesh codec: `n = (size - 1) // box + 1` nodes at
`clip(rint((k + 0.5) * box))`.
Rebuild with natural cubic splines (`weightmask-reconstruct-sky`). This
matches SEP's node phase, not SEP's C bicubic interpolant.

**Config.** `sep_background`, `output_params.sky_format`.

## Cosmic rays (`CR`)

**What.** Compact, sharp hits from ionizing particles. They get zero weight.

**Method.** [L.A.Cosmic](#references) Laplacian detection via astroscrappy,
with a PSF-peakiness gate so stellar cores are not taken as CRs, a size and
contrast cut on connected components measured above the sky, and an optional fainter second pass
that keeps only elongated multi-pixel “worms”. `sigclip` is a dimensionless
standardized-residual threshold and remains fixed when image units or the ADU
background RMS change. The former raw-ADU RMS adjustment was removed because it
made the threshold more permissive under a pure unit rescaling. The canonical
8.5 is the historical shipped conservative setting; the scale-control evidence
establishes dimensional consistency, not that 8.5 is an optimized threshold.

The noise that L.A.Cosmic compares with is the measured sky RMS plus the photon noise of
the sources above the sky. Its own noise model takes the light from the pixel values, and
that is wrong once the sky has been subtracted.

A star whose light falls on hardly more than one pixel is as sharp as a cosmic ray, so the
PSF gate needs the width of the stars. It is measured on the image, on the bright peaks that
have light on all four sides. The measurement needs 20 such peaks above 100 sky RMS, or above
50 where the brighter ones are too few. On 24 MegaCam CCDs the width agrees with that of the Gaia stars to 1 to 8%. The
gate uses this width, or the one from the header (`SEEING` and a pixel scale) if that is
smaller. `psf_fwhm_guess` counts only where neither is known.

The sharpest of these peaks are the stars, or cosmic rays on galaxies, which are sharper than any
star. Two percentiles of the sharpness tell which, the 75th and the 90th:

- Where both give the same width within 7%, and it is 2 pixels or more, it is the width of the
  stars: galaxies and cosmic rays have no common width.
- Otherwise, where these peaks are at least half of all bright ones, the 90th percentile gives the width.
- Otherwise the 75th percentile gives it, if it is 2.355 pixels or more.

In the first case, and from 2.355 pixels FWHM (a Gaussian sigma of 1 pixel) in the others, L.A.Cosmic
itself does not take the stars for cosmic rays. There `objlim` is multiplied by `objlim_resolved`,
because at its full value most hits on galaxies pass for structure of the galaxy.

Narrower stars are undersampled, and the sharpness of each depends on where in its pixel it is
centered. The gate then also allows for the noise of the pixels, and applies to the second pass.
A real hit as faint and as wide as a star is then lost.

Where no width can be measured, because stars are few, or undersampled and outnumbered by
cosmic rays or galaxies, each peak above 30 sky RMS is judged by itself. It counts as a star when there is
light on all four sides of its 5x5 pixels, and each of its 3x3 pixels rises above the faintest
of the 5x5 by at least 5% of what the peak does. A cosmic ray on a compact galaxy passes this
test too, because the galaxy gives it that light. On two Hubble ACS exposures the rule lets
0.4% of the bright hits go. Some stars sharper than 2 pixels FWHM are still lost: where the
pipeline of the camera flags cosmic rays, prefer its flags.

The charge of a hit diffuses into the pixels beside it (0.4 to 0.5 pixel sigma in
a thick CCD). Two settings follow from that. `objlim` compares the Laplacian of a
pixel with the fine structure around it, and a high value takes such a hit for a
star. The shipped 5 is astroscrappy's own default; the PSF gate above does the
work of keeping stars. `wing_sigma` then adds the
pixels that touch a hit and stand that many sky RMS above the sky, which the
Laplacian does not see. A component over `max_component_area` is kept when it is a
thin track that does not touch the pixels masked before, and half of its pixels pass
the contrast cut.

Pixels more than 5 sky RMS below the sky, such as those of an unmasked dead column, are filled
from their neighbours in the copy of the image that this stage works on. Their edge
would make the good pixels on both sides look like a cosmic ray.

**Config.** `cosmic_ray`.

## Detected objects (`DETECTED`)

**What.** Stars and galaxies. The bit is kept in the mask for downstream
photometry; it does not zero the weight unless
`output_params.mask_detected_in_weight` is true.

**Method.** SEP `extract` on the background-subtracted image, ellipse masks
scaled by object flux (halo), a small binary dilation, and optional
axis-aligned diffraction-spike bars on the brightest compact sources.
Highly elongated detections can be withheld from `DETECTED` and handed to
the streak stage. An object of 1000 pixels or more that covers less than 2.5 times
`pi a b` of its own moments, such as a bright trail blended with a star, is masked
by its pixels and not by an ellipse.

**Config.** `sep_objects`.

## Streaks (`STREAK`)

**What.** Linear trails (satellites, aircraft, meteors). Zero weight.

**Method.** Production mode is `auto_ground` only. Candidates are the union of
two extractors (order does not matter; they OR together), then a
trail-aligned strip is refined on the full-resolution image:

- Binned Hough-peak search.
- Elongated contour morphology.
- Strip profile growth and geometric gates (`mask_params`). The fitted line is
  refined on averages along the trail, so a trail too faint to see in single rows
  is still followed. The width that `max_support_width` limits is the one at half
  of the profile's peak; the mask extends to where the profile falls below
  `profile_sigma_threshold`. The ends come from the last stretch of the trail that
  holds flux in a window of 33 pixels.
- Each fitted line is then judged as a whole. It is dropped when more than
  `max_premasked_fraction` of it was masked by the earlier stages, or when it is
  brighter than `max_component_sigma`. A line brighter than that is still a trail when
  its brightness is steady from end to end and it leaves its pixel row or column by
  more than 12 pixels: a star arm is not steady, and a bad column or a bleed trail
  follows the grid. A line that does follow it is dropped when it is wider than 12
  pixels, as a band of bad columns or rows can be.
- Optional sparse RANSAC on residual bright pixels for dashed trails. A line must
  hold four times as many of them as a band of its width on either side, because
  any line through the halo of a bright star holds many.

A line from any of the three is dropped as a diffraction spike when its light
fades away from a star in the strip whose peak is over 300 times the sky RMS. The
line's measured part is split in three by the light `sum(L / r²)` that spikes
of those stars would have there (`L` is a star's light, `r` the distance from it).
A trail is as bright in the faintest third as in the others. A spike is less than
half as bright there, and no brighter than ten times what `sum(L / r²)` predicts
from the brighter thirds. A dashed trail passes when its dashes are equally bright
in all three. Measured on the figure of
[issue 80](https://github.com/astroai/weightmask/issues/80), the spikes of two
saturated stars on CFHT MegaCam fall as `r` to the power -3 between 230 and 470
pixels from the star, split into arms that leave the pixel rows by 1 to 2.5 degrees.

Some spikes fall more slowly than that close to their star. A line that runs through a
star (within 12 pixels of its centre) and stays within `sqrt(0.2 L)` pixels of it,
which is as far as such spikes were seen on MegaCam, is therefore a spike as soon as
its faintest third has lost a quarter of its brightness, unless all but a fifth of it is
steady: a trail that passes the star is brighter there. A line that RANSAC finds there
must be steady, as it may be the edge of a spike, which can be brightest anywhere.
Several stars on one line cover it together.

A line that covers a part of the frame's chord is scored over its own length when its
brightness is steady from end to end, and over the whole chord otherwise, because the
pieces of a spike are short and uneven.

A line that stays within `edge_band` pixels (32) of a side of the lit area, and is
longer than four times that, is dropped too. The response of a CCD ripples there: on
one chip of a MegaCam exposure the outermost columns stand 0.6 sky RMS above the sky
over their whole height. In the u band the ripples reach 60 pixels inwards, so a line that
keeps its distance to the side within 4 pixels is dropped up to twice as far from it.
Prescan and overscan, masked as `NO_DATA`, are not part of
the lit area.

A line is fitted more than once. A fit that keeps too little support along the trail
does not count. Of two others, the one with more rows wins when the other has less than
90% of them, and the narrower one otherwise. The supplied config groups Hough support across gaps
of at most 24 observed pixels and discards runs shorter than 8 pixels. Masked
strip samples are omitted from Hough run selection. After confirmation, the
fitted band crosses an interior source mask when the same candidate's surviving
support still passes the coherence and occupancy gates and brackets the mask,
and the science and RMS are finite there. Those pixels do not supply detection
evidence. Unknown-noise regions and unmasked gaps are not filled.
Contour candidates cannot bridge gaps; broad dashed-trail recovery remains a
known limitation.

Residual RANSAC searches continue after rejected clutter models. Only accepted
trails count toward `sparse_ransac_params.max_trails`, and consumed inliers are
removed before the next search. The supplied 128-pixel minimum length rejects a
persistent 116-pixel detector feature measured at the same coordinates in three
epochs; the two curated long linear features and the focused synthetic sparse
case are unchanged relative to the former 100-pixel floor.

The following removal record is historical engineering evidence, not current
release qualification. Two further extractors were removed after measurement,
not preference. A
multi-scale Canny/Hough stage accepted nothing on 56 of 56 real amps. An
angle-binned Radon rescue accepted on 3 of 83, all false positives, and changed
`recall_line` by +0.000 across 8 of 8 injected-trail cells spanning 4-12 sigma,
two lengths and two seeds, while costing 121.7 s/amp of a 125.7 s/amp stage.
Those measurements predate the 0.2.1 object-mask fixes. The frozen figures are
retained in [`detector_audit.md`](detector_audit.md) and the corresponding
historical changelog section; current benchmark commands are not reproductions
of that chronology.

Frangi-ridge comparison code is not in the package; it lives in
`benchmarks/frangi_legacy.py`.

**Config.** `streak_masking`.

## Inverse variance, weight, and confidence

**What.** A per-pixel weight and a normalized confidence map. The inverse-variance
FITS product is the same plane after sanitizing non-finite or non-positive
values (`INVALID_VARIANCE`).

**Method.** Default `variance.method: theoretical`, in ADU⁻²:

```
ivar = g² F² / (S g F + r²)
```

`S` is sky in ADU, `F` the flat, `g` gain in e⁻/ADU, `r` read noise in e⁻.
The sky term is `S g F` because a star sitting on a spatially varying flat
(`tests/test_photometry_bias.py`) shifts the weighted aperture by more than
that fixture's read-noise floor. At `F = 1` the two denominators agree.
That expression is the core plane. Canonical `weightmask.yml` then adds
`flat_rel_noise`, the dimensionless fractional flat uncertainty. It contributes
`(S g F · rel)²` before flat division, or `(S · rel)²` to the calibrated ADU²
variance, with `rel` increased where the flat is below its median.
`rescale_variance` then scales the plane so background SNR has robust standard
deviation 1. Set them to `0` and `false` to turn both off. All three
variance methods estimate background-only variance.

The formula needs the light of the sky, also when it is no longer in the image. If `S` is
within 3 sky RMS of 0 and the measured noise is well above what the formula gives, `S`
gets the level that explains that noise.

Weight is masked inverse variance. Confidence is that weight divided by its
configured percentile (default 99th), clipped to `[0, 1]` unless
`confidence_params.scale_to_100` is true. `normalize_scope: per_exposure` is
applied once to unclipped weights by the MEF CLI only when the primary map is confidence
(`output_map_format: confidence`); the canonical YAML writes weight, so that
rescale is a no-op. Single-array `process_image` does not apply it. The other
scope is `per_hdu`. Exposure normalization samples at most 20,000 positive
weights per HDU; it approximates the exposure percentile and gives similar
influence to differently sized HDUs.

Gain and read noise are one scalar per HDU (first present header keyword,
recorded as `GAIN_SRC`; the gain is 1 when `BUNIT` says electrons) unless both `GAINA` and `GAINB` exist and a section
keyword splits the HDU. Then the variance plane uses that gain map.

`g F` is the number of electrons behind one calibrated ADU. Where two amplifiers
of a CCD meet, the light and the quantum efficiency are the same on both sides,
so `g F` has no step. A flat in counts does step there, by the ratio of the two
true gains, and the header's gains cancel that only as far as they are accurate.
With a flat, the step of `g F` is therefore measured where the amplifiers meet
and taken out, half from each side. This needs their sections in the header
(`DETSECA`/`B`, `DATASECA`/`B`, `AMPSECA`/`B`, or CFHT MegaCam's `DSECA`/`B`) and
a flat that leaves no step in the calibrated sky. It serves the variance only:
the bad-pixel search uses the flat as given. Only two amplifiers per HDU, A and
B, are handled. On 155 CCD-nights of MegaCam exposures this leaves 0.2% (median)
between the noise of the two halves and the prediction. The most, about 1%, is
left under a dark sky (2,000 e⁻), where a difference between the amplifiers' read
noises counts, and one read noise is used per HDU.

**Config.** `variance`, `confidence_params`, `output_params`.

## Out of scope

Not modelled: persistence, CTI trails, IPC, amplifier crosstalk, ghosts,
scattered light as a separate class, fringing, correlated read-noise
templates, or a learned detector.

## References

- Bertin, E., & Arnouts, S. 1996, A&AS, 117, 393 (SExtractor background and
  extraction; SEP is a Python implementation of that model).
- Barbary, K. 2016, JOSS, 1, 58, [sep](https://github.com/kbarbary/sep).
- van Dokkum, P. G. 2001, PASP, 113, 1420 (L.A.Cosmic).
- McCully, C., et al., [astroscrappy](https://github.com/astropy/astroscrappy)
  (ASCL:1609.012).
- Duda, R. O., & Hart, P. E. 1972, Commun. ACM, 15, 11 (Hough transform).
- Lorensen, W. E., & Cline, H. E. 1987, SIGGRAPH, 21, 163 (marching contours;
  scikit-image `find_contours`).
- Fischler, M. A., & Bolles, R. C. 1981, Commun. ACM, 24, 381 (RANSAC).
- STScI `acstools.satdet` (HST/ACS satellite-trail tools; weightmask's Hough
  path is inspired by this style of detector, not a verbatim port).
