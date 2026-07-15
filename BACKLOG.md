# Backlog — ScalaDL-Light

SCRUM-inspired process, 4 sprints of ~15 hours each.

## Sprint 1 — Autodiff engine (DAG core)

- [x] sbt project setup (Scala 3.3.4, ScalaTest)
- [x] Immutable `Value` type (data, prev, op, localGradFn)
- [x] Operators: `+`, `*`, `-`, `unary_-`, `pow`
- [x] Activation functions: `relu`, `sigmoid`, `tanh`
- [x] Topological sort + functional `backward()` (Map[Long, Double])
- [x] Demo program (`Main.scala`)
- [x] Test suite with numerical gradient checking (`ValueSpec.scala`)

**Sprint 1 retrospective:**
- What worked: representing the gradient as an immutable `Map` instead of a
  mutable field on the node made the code much easier to reason about and
  test, while staying true to the "purely functional" spirit required by
  the project.
- Points of attention: working on scalar `Value`s (instead of
  tensors/vectors) greatly simplifies the implementation, but will require,
  in Sprint 2, representing layers as collections of scalar `Value`s
  (e.g. `Seq[Seq[Value]]` for the weights of a dense layer).

## Sprint 2 — DSL & data pipeline

- [x] `Layer` trait (forward, parameters, withParameters)
- [x] `Dense` layer with Xavier/Glorot initialization
- [x] `Sequential` to compose multiple layers
- [x] Declarative `Model(...)` DSL to define the model architecture
- [x] `Dataset`/`Sample` with `map`/`zip`/`grouped` for batching, shuffling, splitting, normalization
- [x] Demo (`ModelDemo.scala`) and tests (`DenseSpec`, `DatasetSpec`)

**Sprint 2 retrospective:**
- What worked: representing Layers as case classes makes `withParameters`
  trivial to implement with `copy`, and is consistent with the "purely
  functional" style already adopted in the autodiff engine (Sprint 1):
  updating a model always means constructing a new value, never mutating
  the existing one.
- Points of attention: `withParameters` in `Sequential` requires "splitting"
  the flat list of new values in the same sequence used by `parameters`;
  the ordering must stay consistent between the two methods — a delicate
  point to keep in mind when implementing the SGD update in Sprint 3.
- Known technical debt: the model operates on scalar `Value`s wrapped in
  `Seq`, not on true tensors; this is sufficient for the project's goals
  (linear classifier/regression) and keeps the code simple.

## Sprint 3 — Training loop & validation

- [x] Loss functions (`mse`, `binaryCrossEntropy`)
- [x] `SGD.step`: functional-style parameter update (a new model at every step)
- [x] `Trainer.fit`: training loop with nested `foldLeft`s (epochs/batches), no var/mutable state
- [x] `SyntheticData.linearlySeparable`: synthetic dataset to validate the library
- [x] Extended test suite: `LossSpec` (gradient checking), `TrainerSpec` (end-to-end training + immutability)

**Sprint 3 retrospective:**
- What worked: representing the whole training loop with two nested
  `foldLeft`s (epochs → batches) instead of mutable variables turned out to
  be natural, since both the model and the metrics history were already
  immutable values from Sprint 1/2. No `var` needed to be introduced
  anywhere in production code.
- Points of attention: binary cross-entropy requires `log`, which did not
  yet exist on `Value`; it was added as an additional operator in the core
  (Sprint 1), confirming that the autodiff engine was designed to be
  extended with new operations without touching `backward()`.
- Risk: `TrainerSpec` checks that accuracy exceeds a threshold (0.7) after
  30 epochs of training; since all seeds are fixed the test is
  deterministic, but the threshold would need to be lowered if
  hyperparameters or the model architecture change.

## Sprint 4 — Metrics & polish

- [x] Export of per-epoch loss/accuracy to CSV (`MetricsExporter`)
- [x] End-to-end demo (`TrainDemo.scala`): dataset → training → print metrics → CSV
- [x] Code cleanup, Scaladoc on every public module, final README with a "Known limitations" section
- [x] Backlog updated with retrospectives for all sprints

**Sprint 4 retrospective:**
- What worked: having kept every previous sprint well isolated
  (core / nn / data / train), the final polish pass mostly reduced to
  documentation and a single end-to-end validation script, without having
  to touch the code of previous modules.
- Buffer not used for unexpected bugfixes: no blocking bug emerged in the
  last manual code review pass (since it was not possible to compile in the
  sandbox, a local verification with `sbt test` is still necessary before
  submission).
