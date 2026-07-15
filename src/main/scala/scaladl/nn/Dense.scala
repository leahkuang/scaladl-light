package scaladl.nn

import scaladl.core.Value
import scala.util.Random

// Fully-connected layer: output_j = activation(sum_i weights(j)(i) * input(i) + bias(j))
// weights has shape (outFeatures, inFeatures).
final case class Dense(weights: Vector[Vector[Value]], bias: Vector[Value], activation: Activation)
    extends Layer:

  require(weights.nonEmpty, "Dense: weight matrix cannot be empty")
  require(weights.size == bias.size, "Dense: weights/bias outFeatures mismatch")
  require(
    weights.forall(_.size == weights.head.size),
    "Dense: all weight rows must have the same size (inFeatures)"
  )

  val outFeatures: Int = weights.size
  val inFeatures: Int = weights.head.size

  def forward(input: Seq[Value]): Seq[Value] =
    require(input.size == inFeatures, s"Dense: expected $inFeatures inputs, got ${input.size}")
    weights.zip(bias).map { case (row, b) =>
      val z = row.zip(input).map((w, x) => w * x).reduce(_ + _) + b
      activation(z)
    }

  def parameters: Seq[Value] = weights.flatten ++ bias

  def withParameters(newValues: Seq[Double]): Dense =
    require(newValues.size == parameters.size, "Dense: parameter count mismatch")
    val (wFlat, bFlat) = newValues.splitAt(outFeatures * inFeatures)
    val newWeights = wFlat.grouped(inFeatures).map(_.map(Value(_)).toVector).toVector
    val newBias = bFlat.map(Value(_)).toVector
    copy(weights = newWeights, bias = newBias)

object Dense:

  // Xavier/Glorot weight initialization, zero bias.
  def apply(inFeatures: Int, outFeatures: Int, activation: Activation, seed: Long = 42L): Dense =
    val rng = new Random(seed)
    val limit = math.sqrt(6.0 / (inFeatures + outFeatures))
    val weights = Vector.fill(outFeatures, inFeatures)(Value((rng.nextDouble() * 2 - 1) * limit))
    val bias = Vector.fill(outFeatures)(Value(0.0))
    new Dense(weights, bias, activation)
