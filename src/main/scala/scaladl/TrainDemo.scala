package scaladl

import scaladl.nn.{Activation, Dense, Model}
import scaladl.data.SyntheticData
import scaladl.train.{Trainer, MetricsExporter}

// End-to-end experiment: synthetic dataset -> train/test split -> DSL model
// -> SGD training with binary cross-entropy -> printed metrics -> CSV export.
@main def trainDemo(): Unit =
  val fullDataset = SyntheticData.linearlySeparable(numSamples = 200, seed = 42L).normalized
  val (trainSet, testSet) = fullDataset.shuffled(seed = 1L).split(trainRatio = 0.8)

  val model = Model(
    Dense(inFeatures = 2, outFeatures = 8, activation = Activation.ReLU, seed = 10L),
    Dense(inFeatures = 8, outFeatures = 1, activation = Activation.Sigmoid, seed = 20L)
  )

  println(s"Training set: ${trainSet.samples.size} examples, Test set: ${testSet.samples.size} examples")
  println(s"Model parameters: ${model.parameters.size}\n")

  val (trainedModel, history) = Trainer.fit(
    initialModel = model,
    trainSet = trainSet,
    epochs = 50,
    batchSize = 16,
    learningRate = 0.5
  )

  println(" Epoch |   Loss   | Train Acc")
  println("-------+----------+----------")
  history.foreach { r =>
    if r.epoch % 5 == 0 || r.epoch == 1 then
      println(f"${r.epoch}%6d | ${r.loss}%.6f | ${r.accuracy}%.4f")
  }

  val testAccuracy = Trainer.accuracy(trainedModel, testSet)
  println(f"\nTest set accuracy: $testAccuracy%.4f")

  val outputPath = "metrics/training_history.csv"
  MetricsExporter.toCsv(history, outputPath)
  println(s"\nTraining metrics exported to: $outputPath")
