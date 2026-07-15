---
title: Automated Testing
---

# Automated Testing

The test suite, written with ScalaTest (`AnyFunSuite`), follows the same
strategy consistently across every sprint: wherever a gradient computation
is involved, the analytical value produced by `backward()` is compared
against a numerical derivative computed via central differences. Beyond
satisfying the "mathematical correctness" requirement, this approach means
that any future extension of the engine (new operators, new losses) can be
validated with the exact same test pattern.

| Test file        | What it verifies                                                                 |
|-------------------|-----------------------------------------------------------------------------------|
| `ValueSpec`        | Analytical vs. numerical gradient on base operators and compositions (incl. shared nodes) |
| `DenseSpec`        | Forward pass, output shape, parameter reconstruction (`withParameters`) for `Dense`/`Sequential` |
| `DatasetSpec`      | Batching, train/test split, z-score normalization, shuffling                     |
| `LossSpec`         | Analytical vs. numerical gradient for MSE and binary cross-entropy               |
| `TrainerSpec`      | Training reduces the loss and reaches reasonable accuracy; `SGD.step` immutability |

## Running the suite

```bash
sbt test
```

All 20 tests are expected to pass. If you run into a compilation or
assertion failure, check the exact error message — the numerical tolerance
used throughout (`1e-4`) should be generous enough to avoid false negatives
from floating-point rounding on any standard JVM.
