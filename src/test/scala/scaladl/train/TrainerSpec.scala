package scaladl.train

import org.scalatest.funsuite.AnyFunSuite
import scaladl.nn.{Activation, Dense, Model}
import scaladl.data.SyntheticData

class TrainerSpec extends AnyFunSuite:

  test("il training riduce la loss e produce un'accuratezza ragionevole su un problema linearmente separabile") {
    val dataset = SyntheticData.linearlySeparable(numSamples = 120, seed = 7L).normalized
    val (trainSet, testSet) = dataset.split(trainRatio = 0.8)

    val model = Model(
      Dense(inFeatures = 2, outFeatures = 6, activation = Activation.ReLU, seed = 1L),
      Dense(inFeatures = 6, outFeatures = 1, activation = Activation.Sigmoid, seed = 2L)
    )

    val (trainedModel, history) = Trainer.fit(
      initialModel = model,
      trainSet = trainSet,
      epochs = 30,
      batchSize = 8,
      learningRate = 0.5
    )

    assert(history.size == 30)
    assert(history.last.loss < history.head.loss)

    val testAccuracy = Trainer.accuracy(trainedModel, testSet)
    assert(testAccuracy > 0.7)
  }

  test("SGD.step does not mutate the original model (immutability)") {
    val model = Model(Dense(inFeatures = 2, outFeatures = 1, activation = Activation.Sigmoid, seed = 5L))
    val originalParams = model.parameters.map(_.data)

    val fakeGrads = model.parameters.map(p => p.id -> 1.0).toMap
    val updated = SGD.step(model, fakeGrads, learningRate = 0.1)

    assert(model.parameters.map(_.data) == originalParams)
    assert(updated.parameters.map(_.data) != originalParams)
  }
