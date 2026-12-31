# Handoff, 31 December 2026

State of weightmask after the 0.4.0 audit and the 0.4.1 release, for whoever picks
it up next.

## Where things stand

- **0.4.1 is the current release** (25 December 2026): tag `v0.4.1` on `d45a1a7`, on
  GitHub and PyPI. `main` is at the same commit, and CI passed on it.
- 0.4.0 (24 December 2026) came out of a full audit of accuracy and speed: #82, #83,
  #84 and #85. 0.4.1 holds #86 (faster cosmic-ray search, by Cail Daley) and #87
  (faults on unusual input and on shared machines). `CHANGELOG.md` has the details.
- No issue is open, and two pull requests are: #88 and #89. Nothing else is in progress.

## Do this first: #89, which includes #88

[#88](https://github.com/astroai/weightmask/pull/88), by Cail Daley, reports that since
0.4.0 a cosmic ray on a compact galaxy is often taken for a star and not flagged. That is
right: of 618 real hits laid on galaxies of 24 random MegaCam CCDs, 0.4.1 flags 31%, and
#88 flags 66%. Alone, #88 takes undersampled stars for cosmic rays where galaxies
outnumber them.

[#89](https://github.com/astroai/weightmask/pull/89) holds the commits of #88 and flags
85%. It also flags long faint bad columns, drops ripples along the side of a chip, and
takes 5 to 20% less time. The changelog has the figures. A merge commit of #89 merges #88 too.

Left to do, in this order:

1. Merge #89, or #88 first and then #89.
2. Before a release, compare whole exposures and mosaics with 0.4.1, as in
   [releasing.md](releasing.md). So far single CCDs were compared: about 400 of MegaCam,
   and 20 images of other cameras or raw frames.

What the tests showed and #89 does not solve:

- Where undersampled stars are outnumbered by cosmic rays, their width cannot be measured
  and `_star_like` still judges each peak by itself.
- Of labelled trail pieces, all 30 above 5 sky RMS are found, 24 of 40 between 0.6 and 5,
  and none of 109 fainter ones.
- Two exposures through the gri filter keep a false trail on CCD 36, and `2496187p` one on
  the edge of a halo, on CCD 26.

How to repeat the tests: `benchmarks/dark_hits.py` for cosmic rays, which downloads its own data.

## How to test and release

[releasing.md](releasing.md) is the full guide. What cost time in practice:

- No release without tests on real data: whole MegaCam exposures, other cameras and
  stitched mosaics, each against the previous release.
- The science gate's evidence belongs to one commit. Put the figures in the changelog
  first, merge, run the gate on the merged commit (about 13 minutes), then start the
  release workflow with `dry_run=true`, and only then for real.
- The outputs of one whole exposure take about 5.5 GB. Delete them as you go.
- After publishing, PyPI needs about a minute. Install the package in a fresh
  environment and compare its masks with those of the tagged commit.

0.4.1 was compared with 0.4.0 on 11 whole MegaCam exposures (424 CCDs), 25 images of
other cameras or raw frames, and 3 Hubble mosaics. No pixel of the masks or the sky
differs. Weights differ by one factor per CCD, 0.977 to 1.019. An exposure takes 157 s
instead of 273 s with `--nproc 4` on four cores.

Seen once and not explained: a test in `tests/test_release_machinery.py`
(`test_each_artifact_installs_in_its_own_isolated_environment…`) failed one local run
and passed about 20 reruns and all CI runs.

## Known losses, by design

- A trail within a few degrees of a diffraction spike and through its star is dropped
  with the spike.
- A line within 32 pixels of a chip's side and longer than 128 pixels, a line parallel
  to the side within 64 pixels of it, and a trail shorter than about 350 pixels across a
  corner, are not flagged.
- Trails near 1 sky RMS, and trails of about 500 pixels below about 6 sigma, are missed.
- Raw frames without `DATASEC` can get STREAK along the overscan. Detrend first.

## Left for a later version

Each of these can change masks and needs the real-data comparison:

- The empty border of a mosaic shifts `objlim` and the confidence of trails.
- Bright objects with a flat top (a planet, a defocused star) can get SAT.
- A false trail from a star to a galaxy (`2514827p`, HDU 32), and STREAK and
  cosmic-ray pixels on the seams of Pan-STARRS stacks.
- Trails wider than 30 pixels FWHM (#80).
- `cosmic_ray.sigclip` from 8.5 to 6.
- The object threshold jumps from 3.0 to 4.1 sigma on frames with a heavy noise tail
  (`2501491p`).
- Read gain, read noise and exposure time from the primary header of Hubble files, and
  a dark level per amplifier.

These do not:

- Work on the HDUs in processes instead of threads. Four CCDs at once take 8 s each in
  processes and 13 s in threads. It costs memory and affects logs and library users.
- File names: `-o x.fits.fz` names the other products `x.fits.mask.fits`, `.fits.gz`
  output is written uncompressed, and the HDU numbers of the rebuilt sky are shifted.
- Give the science gate confirmed real trails, so that its recall is no longer `n/a`.
- Build and publish in separate jobs of the release workflow.
