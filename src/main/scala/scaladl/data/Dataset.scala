package scaladl.data

import scala.util.Random

final case class Sample(features: Vector[Double], label: Double)

final case class Dataset(samples: Vector[Sample]):

  def map(f: Sample => Sample): Dataset = Dataset(samples.map(f))

  def shuffled(seed: Long = 42L): Dataset = Dataset(new Random(seed).shuffle(samples))

  def batches(size: Int): Iterator[Vector[Sample]] = samples.grouped(size)

  def split(trainRatio: Double): (Dataset, Dataset) =
    require(trainRatio > 0.0 && trainRatio < 1.0, "trainRatio must be in (0, 1)")
    val cut = math.round(samples.size * trainRatio).toInt
    (Dataset(samples.take(cut)), Dataset(samples.drop(cut)))

  // Per-feature z-score normalization: (x - mean) / stddev.
  def normalized: Dataset =
    require(samples.nonEmpty, "Dataset: cannot normalize an empty dataset")
    val numFeatures = samples.head.features.size

    val means = Vector.tabulate(numFeatures) { i =>
      samples.map(_.features(i)).sum / samples.size
    }
    val stds = Vector.tabulate(numFeatures) { i =>
      val variance = samples.map(s => math.pow(s.features(i) - means(i), 2)).sum / samples.size
      math.sqrt(variance) + 1e-8 // avoid division by zero
    }

    Dataset(samples.map { s =>
      val normFeatures = s.features.zip(means).zip(stds).map { case ((x, m), sd) => (x - m) / sd }
      s.copy(features = normFeatures)
    })
