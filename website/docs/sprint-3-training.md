---
title: "Sprint 3 — Training Loop and Validation"
---

# Sprint 3 — Training Loop and Validation

## Goal

Make the whole system able to actually train a classifier.

## Design

The `scaladl.train` package introduces loss functions (`Loss.mse`,
`Loss.binaryCrossEntropy`), the optimizer (`SGD`), and the training loop
(`Trainer`).

Loss functions operate directly on `Value`, so the loss itself is a node of
the computational graph and can be differentiated with the same
`backward()` used for any other expression.

`SGD.step` is purely functional: it receives a model, a map of gradients
(id → derivative), and a learning rate, and returns a **new** model, never
mutating the one passed in — a property explicitly checked in
`TrainerSpec`.

```scala
object SGD:
  def step(model: Layer, grads: Map[Long, Double], learningRate: Double): Layer =
    val newValues = model.parameters.map { p =>
      val g = grads.getOrElse(p.id, 0.0)
      p.data - learningRate * g
    }
    model.withParameters(newValues)
```

The full training loop (`Trainer.fit`) is implemented with **two nested
`foldLeft`s** — one over epochs, one over batches — instead of mutable
variables: at every step a new pair `(updated model, metrics history)` is
produced, consistent with the functional style adopted throughout the
project. This is the point where the "purely functional" pitch of the
project extends from data structures to the training control flow itself.

For practical validation, a synthetic dataset generator was implemented
(`SyntheticData.linearlySeparable`): a 2D linearly separable binary
classification problem, with Gaussian noise added to the features to make it
non-trivial. All random seeds used across the project (weight
initialization, dataset generation, per-epoch shuffling) are fixed, so the
whole experiment is deterministic and reproducible identically on every run.

## Outcome

`LossSpec` validates gradient correctness for MSE and binary cross-entropy
via numerical gradient checking. `TrainerSpec` verifies that training
actually reduces the loss over epochs and reaches a reasonable accuracy on a
linearly separable synthetic problem, and explicitly checks that
`SGD.step` does not mutate the original model.
