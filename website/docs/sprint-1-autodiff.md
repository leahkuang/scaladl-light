---
title: "Sprint 1 — Automatic Differentiation Engine"
---

# Sprint 1 — Automatic Differentiation Engine

## Goal

Build a computational core capable of automatically differentiating any
scalar expression.

## Design

The heart of the library is the `Value` type (package `scaladl.core`), an
immutable scalar node in a directed computational graph (DAG). Each `Value`
holds:

- `data`: the result of the forward-pass computation;
- `prev`: the parent nodes it was derived from;
- `op`: the operator name, used only for debugging;
- `localGradFn`: a function that, given the "upstream" gradient, returns the
  local gradient contribution for each parent, following the chain rule.

The most important design decision of this sprint concerns `backward()`:
instead of writing the computed gradient into a mutable field on the node
(as is typically done in similar didactic implementations, e.g. micrograd in
Python), `backward()` builds a topological order of the DAG and walks it in
reverse, accumulating gradient contributions into an **immutable**
`Map[Long, Double]`, indexed by node id. This keeps `Value` free of mutable
state at every point in its lifecycle: the result of differentiation is a
pure value that can be passed around, inspected, and tested without side
effects.

```scala
final class Value private (
    val id: Long,
    val data: Double,
    val prev: Seq[Value],
    val op: String,
    private val localGradFn: Double => Seq[Double]
):
  def backward(): Map[Long, Double] =
    // topological sort, then reverse traversal accumulating
    // gradients into an immutable Map[Long, Double]
    ...
```

Implemented operators: `+`, `*`, `-`, `unary_-`, `pow`, and the activation
functions `relu`, `sigmoid`, `tanh` (a `log` operator was added later, in
Sprint 3, needed for the binary cross-entropy loss).

## Validation

Correctness of the engine was validated in `ValueSpec` through numerical
gradient checking: for each expression, the analytical gradient computed by
`backward()` is compared against a numerical derivative obtained via central
differences, with a tolerance of `1e-4`. A specific test case was included
where the same variable appears more than once in the same expression
(`y = x*x + x`), to explicitly verify that gradient accumulation on shared
nodes is correct.

## Outcome

`sbt run` (the `scaladl.run` entry point) executes `y = relu(x*w+b)` and
prints the correct gradients for `x`, `w`, and `b`. `ValueSpec` passes all
its gradient-checking tests, including the shared-node case.
