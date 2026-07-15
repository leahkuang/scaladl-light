# ScalaDL-Light

A lightweight, purely functional Deep Learning library written in Scala 3.

The primary objective of this project is to demonstrate that a fully-functional automatic differentiation (autodiff) engine, a neural network layer DSL, and an end-to-end training loop can be built elegantly without resorting to mutable states, side effects, or shared variable mutations.

## Key Features

*   **100% Immutable Computational Graph (DAG)**: Nodes in the network do not modify internal state during backpropagation.
*   **Pure Backpropagation**: Gradient computation is a pure function returning an immutable mapping of node IDs to gradients (`Map[Long, Double]`).
*   **Declarative Model DSL**: Define neural network architectures cleanly with structural composition.
*   **Functional Training Loops**: No `while` loops, no `var` counters—entirely powered by nested, state-passing `foldLeft` functional folds.
*   **Strict Math Validation**: Every operator and loss function is verified using automated numerical gradient checking (central differences).

---

## How to Run

### Requirements
*   JDK 11 or higher
*   [sbt](https://www.scala-sbt.org/) installed locally

### Execution
Run the demo programs directly from sbt. There are three entry points:

```bash
# 1. Run the basic scalar autodiff demonstration
sbt "runMain scaladl.run"

# 2. Run the declarative model forward pass demonstration
sbt "runMain scaladl.modelDemo"

# 3. Train a neural network classifier on synthetic data and export metrics to CSV
sbt "runMain scaladl.trainDemo"