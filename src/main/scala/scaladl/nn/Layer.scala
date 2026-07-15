package scaladl.nn

import scaladl.core.Value

trait Layer:
  def forward(input: Seq[Value]): Seq[Value]

  def parameters: Seq[Value]

  // Rebuilds this layer with new parameter values (same order as `parameters`).
  // Required because Value is immutable: updating weights means returning a
  // new Layer, never mutating the existing one.
  def withParameters(newValues: Seq[Double]): Layer
