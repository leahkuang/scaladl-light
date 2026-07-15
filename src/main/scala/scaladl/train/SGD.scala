package scaladl.train

import scaladl.nn.Layer

// Functional SGD: given a model, its gradients, and a learning rate,
// returns a new model. The input model is never mutated.
object SGD:

  def step(model: Layer, grads: Map[Long, Double], learningRate: Double): Layer =
    val newValues = model.parameters.map { p =>
      val g = grads.getOrElse(p.id, 0.0)
      p.data - learningRate * g
    }
    model.withParameters(newValues)
