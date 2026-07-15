---
title: "Sprint 4 — Metrics Export and Polish"
---

# Sprint 4 — Metrics Export and Polish

## Goal

Quantify the training process and persist it to disk, then wrap up the
project.

## Design

`MetricsExporter.toCsv` writes one `epoch,loss,accuracy` row per training
epoch to a CSV file, fulfilling the additional "metrics export" requirement.

`TrainDemo` (`@main scaladl.trainDemo`) ties the whole pipeline together:

1. generate the synthetic dataset and normalize it;
2. split it into train/test sets;
3. define a small classifier through the declarative DSL;
4. train it with `Trainer.fit` (SGD + binary cross-entropy);
5. print the per-epoch loss/accuracy history;
6. evaluate accuracy on the held-out test set;
7. export the training history to `metrics/training_history.csv`.

## Wrap-up

The final polish pass focused on documentation: Scaladoc on every public
module, a `README.md` with a dedicated section on design choices and known
limitations, and an updated backlog with retrospectives for all four
sprints — see [Development process](./process.md).

## Outcome

`sbt "runMain scaladl.trainDemo"` runs the full pipeline end-to-end and
produces `metrics/training_history.csv`, which can be opened directly in a
spreadsheet application or plotted with any charting tool.
