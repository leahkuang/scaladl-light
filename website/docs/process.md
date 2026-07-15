---
title: Development Process
---

# Development Process

The project was developed following a SCRUM-inspired process, organized in
4 sprints of approximately 15 hours each. Task progress was tracked through
a plain-text backlog (`BACKLOG.md`) kept in the repository, with a
retrospective written at the end of each sprint.

Sprints were designed to depend on each other incrementally: each sprint
builds on the abstractions consolidated in the previous one, so that the
lowest layer — the autodiff engine — could be validated (and, if needed,
corrected) before building application-level layers on top of it.

| Sprint   | Hours (~) | Focus                                                              | Outcome                                                              |
|----------|-----------|----------------------------------------------------------------------|-----------------------------------------------------------------------|
| Sprint 1 | 15h       | Automatic differentiation engine (`Value`, DAG, `backward`)          | Working scalar autodiff, validated with numerical gradient checking   |
| Sprint 2 | 15h       | Declarative DSL (`Layer`, `Dense`, `Sequential`) + data pipeline      | Composable models via `Model(...)`, `Dataset` with `map`/`zip`/`grouped` |
| Sprint 3 | 15h       | Loss functions, SGD optimizer, training loop, synthetic dataset      | Purely functional training loop (`foldLeft`, no mutable variables)    |
| Sprint 4 | 15h       | CSV metrics export, polish, documentation                            | Reproducible end-to-end experiment with CSV export                    |

## Backlog and retrospectives

The full backlog, including per-sprint task checklists and retrospectives,
is kept in [`BACKLOG.md`](https://github.com/yourusername/scaladl-light/blob/main/BACKLOG.md)
at the root of the repository, alongside the source code.
