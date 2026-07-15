package scaladl.train

import scaladl.core.Value
import scaladl.nn.Layer
import scaladl.data.{Dataset, Sample}

final case class EpochResult(epoch: Int, loss: Double, accuracy: Double)

// Functional training loop: nested foldLeft (epochs -> batches) instead of
// mutable variables. Each step produces a new (model, history) pair.
object Trainer:

  private def trainOnBatch(model: Layer, batch: Vector[Sample], learningRate: Double): (Layer, Double) =
    val perSampleLosses = batch.map { sample =>
      val input = sample.features.map(Value(_))
      val pred = model.forward(input).head
      Loss.binaryCrossEntropy(pred, sample.label)
    }
    val batchLoss = Value.sum(perSampleLosses) * Value(1.0 / batch.size)
    val grads = batchLoss.backward()
    val updatedModel = SGD.step(model, grads, learningRate)
    (updatedModel, batchLoss.data)

  def fit(
      initialModel: Layer,
      trainSet: Dataset,
      epochs: Int,
      batchSize: Int,
      learningRate: Double
  ): (Layer, Vector[EpochResult]) =
    (1 to epochs).foldLeft((initialModel, Vector.empty[EpochResult])) { case ((model, history), epoch) =>
      val shuffled = trainSet.shuffled(seed = epoch.toLong)

      val (updatedModel, totalLoss, numBatches) =
        shuffled.batches(batchSize).foldLeft((model, 0.0, 0)) { case ((m, lossSum, count), batch) =>
          val (newModel, batchLoss) = trainOnBatch(m, batch, learningRate)
          (newModel, lossSum + batchLoss, count + 1)
        }

      val avgLoss = totalLoss / numBatches
      val acc = accuracy(updatedModel, trainSet)
      (updatedModel, history :+ EpochResult(epoch, avgLoss, acc))
    }

  // Binary classification accuracy (0.5 threshold on the sigmoid output).
  def accuracy(model: Layer, dataset: Dataset): Double =
    val correct = dataset.samples.count { sample =>
      val input = sample.features.map(Value(_))
      val pred = model.forward(input).head.data
      val predictedLabel = if pred >= 0.5 then 1.0 else 0.0
      predictedLabel == sample.label
    }
    correct.toDouble / dataset.samples.size
