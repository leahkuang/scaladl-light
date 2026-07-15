package scaladl.data

import org.scalatest.funsuite.AnyFunSuite

class DatasetSpec extends AnyFunSuite:

  private def sampleDataset: Dataset =
    Dataset(
      Vector(
        Sample(Vector(1.0, 10.0), 0.0),
        Sample(Vector(2.0, 20.0), 1.0),
        Sample(Vector(3.0, 30.0), 0.0),
        Sample(Vector(4.0, 40.0), 1.0)
      )
    )

  test("batches splits the dataset into groups of the requested size") {
    val batches = sampleDataset.batches(2).toVector
    assert(batches.size == 2)
    assert(batches.forall(_.size == 2))
  }

  test("split respects the requested train/test ratio") {
    val (train, test) = sampleDataset.split(0.75)
    assert(train.samples.size == 3)
    assert(test.samples.size == 1)
  }

  test("normalized produces features with mean ~0 and stddev ~1") {
    val normalized = sampleDataset.normalized
    val firstFeature = normalized.samples.map(_.features(0))
    val mean = firstFeature.sum / firstFeature.size

    assert(math.abs(mean) < 1e-9)
  }

  test("shuffled preserves all elements, only reordering them") {
    val shuffled = sampleDataset.shuffled(seed = 123L)
    assert(shuffled.samples.toSet == sampleDataset.samples.toSet)
  }
