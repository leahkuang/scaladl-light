---
title: Conclusions
---

# Conclusions

The ScalaDL-Light project demonstrates that an automatic differentiation
engine and a minimal neural network layer can be built in Scala 3 while
rigorously adhering to a functional style — both at the level of data
structures (`Value`, `Layer`, `Dataset` are all immutable) and at the level
of control flow (the training loop itself is free of mutable variables).

The SCRUM-inspired development process, with a backlog and a retrospective
for each of the four sprints, made it possible to incrementally validate
each layer before building the next one on top of it, reducing the risk of
having to revisit architectural decisions late in the project.

## Where to go from here

- Browse the source code and the full commit history in the
  [GitHub repository](https://github.com/leahkuang/scaladl-light).
- Download a packaged build from the
  [Releases page](https://github.com/leahkuang/scaladl-light/releases).
- See [Known Limitations & Future Work](./limitations.md) for what a next
  iteration of this project could tackle.
