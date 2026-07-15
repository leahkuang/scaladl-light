---
title: Final Architecture
---

# Final Architecture

The code is organized into four packages, each corresponding to one logical
layer of the library:

- **`scaladl.core`** — `Value`: DAG node, operators, `backward()`
- **`scaladl.nn`** — `Activation`, `Layer`, `Dense`, `Sequential`, `Model`
- **`scaladl.data`** — `Sample`, `Dataset`, `SyntheticData`
- **`scaladl.train`** — `Loss`, `SGD`, `Trainer`, `MetricsExporter`

Three executable programs (`@main`) progressively demonstrate the library's
capabilities:

| Entry point            | Sprint | Demonstrates                                             |
|-------------------------|--------|-----------------------------------------------------------|
| `scaladl.run`            | 1      | Pure autodiff on a hand-written scalar expression          |
| `scaladl.modelDemo`      | 2      | DSL model definition and a forward pass                    |
| `scaladl.trainDemo`      | 3 / 4  | Full training loop end-to-end, with CSV metrics export     |

## Project layout

```
scaladl-light/
├── build.sbt
├── project/build.properties
├── metrics/                        # training CSV output (created automatically)
├── src/
│   ├── main/scala/scaladl/
│   │   ├── Main.scala                 # Sprint 1 demo (autodiff)
│   │   ├── ModelDemo.scala            # Sprint 2 demo (DSL + forward pass)
│   │   ├── TrainDemo.scala            # Sprint 3/4 demo (training + CSV)
│   │   ├── core/Value.scala           # DAG node + autodiff (+ log)
│   │   ├── nn/
│   │   │   ├── Activation.scala
│   │   │   ├── Layer.scala
│   │   │   ├── Dense.scala
│   │   │   └── Sequential.scala
│   │   ├── data/
│   │   │   ├── Dataset.scala
│   │   │   └── SyntheticData.scala
│   │   └── train/
│   │       ├── Loss.scala
│   │       ├── SGD.scala
│   │       ├── Trainer.scala
│   │       └── MetricsExporter.scala
│   └── test/scala/scaladl/           # ScalaTest suite (see Testing)
├── website/                          # this report site (Docusaurus)
├── BACKLOG.md
└── README.md
```

## Design principles carried through every layer

- **Immutability everywhere** — `Value`, `Layer`, `Dataset` are all
  immutable; there is no shared mutable state anywhere in the public API.
- **Updates produce new values, not mutations** — `Value.backward()`
  returns a fresh `Map`, `Layer.withParameters` returns a new `Layer`,
  `SGD.step` returns a new model.
- **Control flow stays functional too** — the training loop itself uses
  nested `foldLeft`s rather than mutable loop variables (see
  [Sprint 3](./sprint-3-training.md)).
- **The engine is extensible without touching `backward()`** — adding the
  `log` operator for cross-entropy in Sprint 3 required no changes to the
  topological-sort / gradient-accumulation logic written in Sprint 1.
