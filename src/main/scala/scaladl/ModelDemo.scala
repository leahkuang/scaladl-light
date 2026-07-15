package scaladl

import scaladl.core.Value
import scaladl.nn.{Activation, Dense, Model}
import scaladl.data.{Dataset, Sample}

// Builds a small model via the DSL (2 -> 4 ReLU -> 1 sigmoid) and runs
// a forward pass over a normalized mini dataset.
@main def modelDemo(): Unit =
  val model = Model(
    Dense(inFeatures = 2, outFeatures = 4, activation = Activation.ReLU, seed = 1L),
    Dense(inFeatures = 4, outFeatures = 1, activation = Activation.Sigmoid, seed = 2L)
  )

  println(s"Total model parameters: ${model.parameters.size}")

  val dataset = Dataset(
    Vector(
      Sample(Vector(0.2, 0.8), label = 1.0),
      Sample(Vector(-0.5, 0.3), label = 0.0),
      Sample(Vector(1.1, -0.4), label = 1.0),
      Sample(Vector(-0.9, -0.7), label = 0.0)
    )
  ).normalized

  for sample <- dataset.samples do
    val input = sample.features.map(Value(_))
    val output = model.forward(input)
    println(f"input=${sample.features} label=${sample.label} -> pred=${output.head.data}%.4f")
