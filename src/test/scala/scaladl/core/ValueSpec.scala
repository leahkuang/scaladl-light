package scaladl.core

import org.scalatest.funsuite.AnyFunSuite

class ValueSpec extends AnyFunSuite:

  // Central-difference numerical gradient, used as a reference for the analytic one.
  private def numericGrad(f: Double => Double, x: Double, eps: Double = 1e-5): Double =
    (f(x + eps) - f(x - eps)) / (2 * eps)

  private val tolerance = 1e-4

  test("gradient of a sum/product combination (y = x*w + b) matches the numerical gradient") {
    def build(xVal: Double): (Value, Value) =
      val x = Value(xVal)
      val w = Value(2.0)
      val b = Value(1.0)
      (x, x * w + b)

    val (x, y) = build(0.5)
    val analytic = y.backward()(x.id)
    val numeric = numericGrad(v => build(v)._2.data, 0.5)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("relu gradient in the positive region") {
    def build(xVal: Double): (Value, Value) =
      val x = Value(xVal)
      (x, (x * Value(3.0)).relu)

    val (x, y) = build(0.7)
    val analytic = y.backward()(x.id)
    val numeric = numericGrad(v => build(v)._2.data, 0.7)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("relu gradient in the negative region should be 0") {
    val x = Value(-1.5)
    val y = x.relu
    val grads = y.backward()

    assert(grads.getOrElse(x.id, 0.0) == 0.0)
  }

  test("sigmoid gradient check") {
    def build(xVal: Double): (Value, Value) =
      val x = Value(xVal)
      (x, x.sigmoid)

    val (x, y) = build(-0.3)
    val analytic = y.backward()(x.id)
    val numeric = numericGrad(v => build(v)._2.data, -0.3)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("tanh gradient check") {
    def build(xVal: Double): (Value, Value) =
      val x = Value(xVal)
      (x, x.tanh)

    val (x, y) = build(0.9)
    val analytic = y.backward()(x.id)
    val numeric = numericGrad(v => build(v)._2.data, 0.9)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("gradients accumulate correctly when a node is reused (y = x*x + x)") {
    def build(xVal: Double): (Value, Value) =
      val x = Value(xVal)
      (x, (x * x) + x)

    val (x, y) = build(1.5)
    val analytic = y.backward()(x.id)
    val numeric = numericGrad(v => build(v)._2.data, 1.5)

    // analytic derivative is 2*x + 1 = 4.0
    assert(math.abs(analytic - 4.0) < 1e-9)
    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("deeper composite expression (y = relu(x*w1 + w2).sigmoid) gradient check") {
    def build(xVal: Double): (Value, Value) =
      val x = Value(xVal)
      val w1 = Value(0.6)
      val w2 = Value(-0.2)
      (x, ((x * w1) + w2).relu.sigmoid)

    val (x, y) = build(2.0)
    val analytic = y.backward()(x.id)
    val numeric = numericGrad(v => build(v)._2.data, 2.0)

    assert(math.abs(analytic - numeric) < tolerance)
  }
