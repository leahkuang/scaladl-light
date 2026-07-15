---
title: Known Limitations & Future Work
---

# Known Limitations and Possible Future Work

- **Scalar autodiff, not tensors.** The library operates on scalar `Value`
  nodes rather than true tensors. This choice greatly simplifies the
  implementation and is sufficient for the project's goals (linear
  classification/regression), but it does not scale efficiently to
  realistically sized networks without a native vector/matrix
  representation.
- **Single optimizer.** Only "vanilla" SGD is implemented, without momentum
  or adaptive variants (Adam, RMSProp).
- **Single concrete layer type.** Only `Dense` is implemented; the `Layer`
  trait is nonetheless designed to be extended with other layer types
  (e.g. convolutional layers, dropout) while keeping the same interface.
- **Numerical clipping in binary cross-entropy.** To avoid `log(0)`,
  extreme prediction values are clipped; in the rare cases where this clip
  triggers, the gradient toward that branch of the graph is zeroed out — a
  compromise that is common even in production frameworks.

## Possible extensions

- A `Tensor` abstraction (vector/matrix `Value`) to support larger networks
  without an explosion in the number of scalar nodes.
- Additional optimizers (momentum, Adam).
- Additional layer types (convolution, dropout, batch normalization).
- Multi-class classification (softmax + categorical cross-entropy) instead
  of binary-only.
