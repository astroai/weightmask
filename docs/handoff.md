# Handoff, 31 December 2026

State of weightmask after the 0.4.0 audit and the 0.4.1 release, for whoever picks
it up next.

## Where things stand

- **0.4.1 is the current release** (25 December 2026): tag `v0.4.1` on `d45a1a7`, on
  GitHub and PyPI. `main` is at the same commit, and CI passed on it.
- 0.4.0 (24 December 2026) came out of a full audit of accuracy and speed: #82, #83,
  #84 and #85. 0.4.1 holds #86 (faster cosmic-ray search, by Cail Daley) and #87
  (faults on unusual input and on shared machines). `CHANGELOG.md` has the details.
- No work in progress is left uncommitted. No issue is open, and one pull request is: #88.

## Do this first: #88

[#88](https://github.com/astroai/weightmask/pull/88), by Cail Daley, reports that since
0.4.0 a cosmic ray on a compact galaxy is often taken for a star and not flagged. In
their survey 552 bright galaxies went missing from 995 tiles. By their count 0.4.1
flags 3 of 22 such cosmic rays, and the pull request flags 19 of 22.

**Nobody has reviewed or reproduced it here yet.** What to know before starting:

- The cause they name is `_star_like` in `weightmask/cosmics.py`. It came in with 0.4.0
  to keep the cores of sharp stars, and runs where the width of the stars cannot be
  measured. Their change measures that width on more CCDs (`_fwhm_from_stars`).
- They call it a starting point and possibly not the right fix. CCDs with
  undersampled stars keep the fault.
- It changes masks, so the comparison with 0.4.1 needs the exposures in
  [releasing.md](releasing.md) and the cameras where `_star_like` was needed: ZTF in a
  crowded field, Hubble ACS and WFC3/IR, and a Pan-STARRS stack. A stack and a WFC3/IR
  `_flt` hold no cosmic rays, so every flagged pixel there is false.
- The branch is on their fork, applies cleanly to `main`, and its CI passed.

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
- A line within 32 pixels of a chip's side and longer than 128 pixels, and a trail
  shorter than about 350 pixels across a corner, are not flagged.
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
