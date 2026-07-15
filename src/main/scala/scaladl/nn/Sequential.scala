package scaladl.nn

import scaladl.core.Value

final case class Sequential(layers: Vector[Layer]) extends Layer:

  def forward(input: Seq[Value]): Seq[Value] =
    layers.foldLeft(input)((acc, layer) => layer.forward(acc))

  def parameters: Seq[Value] = layers.flatMap(_.parameters)

  def withParameters(newValues: Seq[Double]): Sequential =
    require(newValues.size == parameters.size, "Sequential: parameter count mismatch")
    val (newLayers, _) = layers.foldLeft((Vector.empty[Layer], newValues)) {
      case ((acc, remaining), layer) =>
        val n = layer.parameters.size
        val (chunk, rest) = remaining.splitAt(n)
        (acc :+ layer.withParameters(chunk), rest)
    }
    Sequential(newLayers)

// Declarative DSL entry point, e.g.:
//   Model(Dense(2, 4, Activation.ReLU), Dense(4, 1, Activation.Sigmoid))
object Model:
  def apply(layers: Layer*): Sequential = Sequential(layers.toVector)
