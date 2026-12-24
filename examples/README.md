# Examples

## Run

From the repository root, with the pixi environment:

```bash
pixi run example-complex
```

That executes `complex_simulation_example.py`. It simulates a CCD with stars, a
saturated star with a bleed trail, dead pixels and a dead column, cosmic rays and a
satellite trail, runs `process_image` on it, and prints how much of each defect lost its
weight. The frame, mask, weight and sky go to `test_outputs/` (gitignored).
`--stars 1500` makes a crowded field.

`cfht_megaprime_example.py` downloads a real 40-CCD CFHT MegaPrime exposure from CADC (about 330 MB) and runs the CLI on it.
`test_real_mef.py` needs external MegaCam files under `benchmark_data/`.

## Quality bits

Bits match the package contract. See [docs/usage.md](../docs/usage.md) and
the per-artefact methods in [docs/algorithms.md](../docs/algorithms.md).
