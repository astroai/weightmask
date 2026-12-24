# Installation

weightmask supports Python 3.10 or newer on Linux. CI installs the package and
runs its tests on Python 3.10 through 3.14, and the full test suite, with the
benchmark and release tools, on Python 3.14. Runtime dependency floors are
numpy 1.25, astropy 5.0, fitsio 1.3.0, scipy 1.9, scikit-image 0.20, sep 1.2,
PyYAML 6.0, and astroscrappy 1.2.

## pip (PyPI)

```bash
pip install weightmask
weightmask --help
```

On Python 3.14, pip builds `sep` from source, because sep 1.4.1 has no wheel for
it. That needs a C compiler. conda-forge has a build (see [conda](#conda)).

The optional torchfits adapter can be installed with (Python 3.11 or newer):

```bash
pip install "weightmask[torchfits]"
```

The default configuration is included in the package. Copy it into a working
directory without depending on the source tree:

```bash
python -c "from weightmask.config import copy_default_config; copy_default_config('weightmask.yml')"
```

The same resource is available to Python callers as
`weightmask.config.default_config_resource()`.

## Pixi (development)

```bash
git clone https://github.com/astroai/weightmask.git
cd weightmask
pixi install
pixi run test
# the CLI entry point, from the environment
pixi run python -m weightmask.cli --help
```

Pixi's own executable lives outside this repository, typically in
`~/.pixi/bin`, which is on the PATH in a login shell but *not* in the
non-interactive shell pre-commit uses for its hooks. That mismatch is why
git pre-push hooks here go through `benchmarks/run_with_pixi.sh`, which
searches the PATH and then `~/.pixi/bin/pixi` before failing with an install
hint rather than a bare "command not found". Calling `pixi run …` from an
ordinary shell needs no wrapper.

A push runs three parity gates by default: in-place lint, in-place tests, and
`benchmarks/ci_local.py`'s clean export of `HEAD` — what the GitHub runner
actually sees. The in-place pair together take the suite's full runtime; the
clean export adds the same again. When you need a faster iteration loop on a
push you have already validated, skip specific hooks deliberately rather than
bypassing them all:

```bash
SKIP=ci-parity-inplace-tests,ci-parity-clean-export git push
```

pre-commit prints `Skipped` for each named hook id; the remaining gates still
run. To bypass every hook for one push, use `git push --no-verify` — CI will
still run everything the skipped hooks would have. Both are local conveniences:
skipping does not change what CI requires on the pushed commit.

## pip from a clone

```bash
git clone https://github.com/astroai/weightmask.git
cd weightmask
pip install -e .
weightmask --help
```

## conda

```bash
conda create -n weightmask -c conda-forge python=3.14 \
  numpy astropy fitsio scipy scikit-image sep pyyaml astroscrappy
conda activate weightmask
pip install weightmask
weightmask --help
```

The bundled configuration is used unless `--config` overrides part of it.
Unknown keys are rejected.

If `sep` fails to compile, `conda install -c conda-forge sep` has a pre-built one.
Issues: [github.com/astroai/weightmask/issues](https://github.com/astroai/weightmask/issues).
