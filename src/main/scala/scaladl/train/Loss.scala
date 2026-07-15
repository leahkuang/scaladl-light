package scaladl.train

import scaladl.core.Value

object Loss:

  // Mean squared error, per sample: (pred - target)^2
  def mse(pred: Value, target: Double): Value =
    val diff = pred - Value(target)
    diff * diff

  // Binary cross-entropy: -( target*log(pred) + (1-target)*log(1-pred) )
  // pred must lie in (0, 1) (typically a sigmoid output). Clipped near 0/1
  // for numerical safety; when the clip triggers, the gradient on that
  // branch is zeroed, which in practice almost never happens.
  def binaryCrossEntropy(pred: Value, target: Double): Value =
    val eps = 1e-7
    val p = clamp(pred, eps, 1.0 - eps)
    val t = Value(target)
    val one = Value(1.0)

    ((t * p.log) + ((one - t) * (one - p).log)) * Value(-1.0)

  private def clamp(v: Value, lo: Double, hi: Double): Value =
    val clipped = math.min(math.max(v.data, lo), hi)
    if clipped == v.data then v else Value(clipped)
