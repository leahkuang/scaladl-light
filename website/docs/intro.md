---
title: Introduction
---

# ScalaDL-Light

**A lightweight, purely functional Deep Learning library in Scala 3**

- Student: Yi Kuang — yikuang@studio.unibo.it
- Development process: SCRUM-inspired (4 sprints, ~15 hours each)

## Goal

ScalaDL-Light is a minimal, purely functional library for Deep Learning
written in Scala 3. The goal of the project is not to compete in scale or
performance with existing frameworks (PyTorch, TensorFlow), but to
demonstrate that it is possible to build an automatic differentiation
(autodiff) engine and a small neural network layer while rigorously
following a functional style: immutable data structures, no shared mutable
state, and side effects reduced to the strict minimum (file I/O for
exporting training metrics).

## Requirements

**Base requirements**

- A declarative DSL for defining neural network models (layers, activation
  functions) through immutable configurations.
- A functional differentiation engine based on an immutable computational
  DAG (directed acyclic graph) for automatic gradient computation
  (backpropagation).
- An elementary data pipeline for loading and transforming training data,
  built on Scala's native collections (`map`, `flatMap`, `zip`).
- A practical experiment: training a simple classifier to validate the
  library end-to-end.

**Additional features**

- An automated test suite (ScalaTest) verifying the mathematical
  correctness of gradient computation against numerical differentiation.
- Export of training metrics (loss and accuracy) to a text/CSV file.

## How this report is organized

This site documents the project sprint by sprint, following the same order
in which the library was actually built: each sprint's abstractions are a
prerequisite for the next one. Start with [Development process](./process.md)
for an overview of the whole timeline, or jump directly to a specific
sprint from the sidebar.
