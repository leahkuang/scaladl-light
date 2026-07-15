---
title: "Sprint 2 — DSL and Data Pipeline"
---

# Sprint 2 — Declarative DSL and Data Pipeline

## Goal

Wrap the scalar autodiff operators from Sprint 1 into "layers" that can be
composed declaratively into a model.

## Design

The neural network layer (package `scaladl.nn`) is built on top of the
autodiff engine. The `Layer` trait defines a minimal interface:

```scala
trait Layer:
  def forward(input: Seq[Value]): Seq[Value]
  def parameters: Seq[Value]
  def withParameters(newValues: Seq[Double]): Layer
```

`withParameters` is a direct consequence of the architectural choice made in
Sprint 1: since `Value` is immutable, updating weights during training
(Sprint 3) cannot happen by mutation — it must produce a **new** instance of
the layer. Implementing `Dense` as a case class makes this reconstruction
trivial, via `copy()`.

The declarative DSL is realized through the `Model` object, which composes
a sequence of `Layer`s into a `Sequential`:

```scala
val model = Model(
  Dense(inFeatures = 2, outFeatures = 4, activation = Activation.ReLU),
  Dense(inFeatures = 4, outFeatures = 1, activation = Activation.Sigmoid)
)
```

The data pipeline (package `scaladl.data`) is built with `Dataset` and
`Sample`, relying exclusively on Scala's native collections as required by
the base requirements (`map`, `zip`, `grouped`): per-feature z-score
normalization, deterministic shuffling (explicit seed), train/test
splitting, and batching.

## Outcome

`DenseSpec` and `DatasetSpec` cover shape validation, manually-computed
forward-pass checks, and round-trip tests for parameter reconstruction
(`withParameters`). `sbt "runMain scaladl.modelDemo"` builds a small model
via the DSL and runs a forward pass over a mini synthetic dataset.
