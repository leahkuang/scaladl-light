package scaladl.nn

import scaladl.core.Value

enum Activation:
  case ReLU, Sigmoid, Tanh, Identity

  def apply(v: Value): Value = this match
    case ReLU     => v.relu
    case Sigmoid  => v.sigmoid
    case Tanh     => v.tanh
    case Identity => v
