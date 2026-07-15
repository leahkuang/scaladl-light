package scaladl.data

import scala.util.Random

object SyntheticData:

  // Binary classification: label = 1 if (w . x + b) > 0, else 0,
  // with Gaussian noise added to the features.
  def linearlySeparable(numSamples: Int, seed: Long = 0L, noise: Double = 0.3): Dataset =
    val rng = new Random(seed)
    val trueWeights = Vector(1.5, -2.0)
    val trueBias = 0.5

    val samples = Vector.tabulate(numSamples) { _ =>
      val x1 = rng.nextDouble() * 4 - 2
      val x2 = rng.nextDouble() * 4 - 2
      val score = trueWeights(0) * x1 + trueWeights(1) * x2 + trueBias
      val label = if score > 0 then 1.0 else 0.0

      val noisyX1 = x1 + rng.nextGaussian() * noise
      val noisyX2 = x2 + rng.nextGaussian() * noise
      Sample(Vector(noisyX1, noisyX2), label)
    }
    Dataset(samples)
