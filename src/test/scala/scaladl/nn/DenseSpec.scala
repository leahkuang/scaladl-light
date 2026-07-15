package scaladl.nn

import org.scalatest.funsuite.AnyFunSuite
import scaladl.core.Value

class DenseSpec extends AnyFunSuite:

  test("Dense.forward produces output of the expected size") {
    val layer = Dense(inFeatures = 3, outFeatures = 2, activation = Activation.Identity, seed = 7L)
    val input = Vector(1.0, 2.0, 3.0).map(Value(_))
    val output = layer.forward(input)
    assert(output.size == 2)
  }

  test("Dense.forward computes the correct result with manually set weights") {
    val weights = Vector(Vector(Value(1.0), Value(2.0)), Vector(Value(0.0), Value(-1.0)))
    val bias = Vector(Value(0.5), Value(1.0))
    val layer = Dense(weights, bias, Activation.Identity)

    val input = Vector(Value(3.0), Value(4.0))
    val output = layer.forward(input)

    // output[0] = 1*3 + 2*4 + 0.5 = 11.5
    // output[1] = 0*3 + (-1)*4 + 1.0 = -3.0
    assert(math.abs(output(0).data - 11.5) < 1e-9)
    assert(math.abs(output(1).data - (-3.0)) < 1e-9)
  }

  test("Dense.withParameters correctly rebuilds the weights") {
    val layer = Dense(inFeatures = 2, outFeatures = 2, activation = Activation.Identity, seed = 3L)
    val newValues = Seq(1.0, 2.0, 3.0, 4.0, 0.5, -0.5) // 4 weights + 2 biases
    val updated = layer.withParameters(newValues)

    assert(updated.parameters.map(_.data) == newValues)
  }

  test("Sequential correctly composes multiple layers") {
    val model = Model(
      Dense(inFeatures = 2, outFeatures = 3, activation = Activation.ReLU, seed = 1L),
      Dense(inFeatures = 3, outFeatures = 1, activation = Activation.Sigmoid, seed = 2L)
    )
    val output = model.forward(Vector(Value(1.0), Value(-1.0)))
    assert(output.size == 1)
    assert(output.head.data >= 0.0 && output.head.data <= 1.0) // sigmoid range
  }

  test("Sequential.withParameters updates all layers while preserving structure") {
    val model = Model(
      Dense(inFeatures = 2, outFeatures = 2, activation = Activation.Identity, seed = 1L),
      Dense(inFeatures = 2, outFeatures = 1, activation = Activation.Identity, seed = 2L)
    )
    val zeros = Vector.fill(model.parameters.size)(0.0)
    val updated = model.withParameters(zeros)
    assert(updated.parameters.forall(_.data == 0.0))
  }
