package scaladl.train

import org.scalatest.funsuite.AnyFunSuite
import scaladl.core.Value

class LossSpec extends AnyFunSuite:

  private def numericGrad(f: Double => Double, x: Double, eps: Double = 1e-5): Double =
    (f(x + eps) - f(x - eps)) / (2 * eps)

  private val tolerance = 1e-4

  test("mse has correct gradient with respect to the prediction") {
    def build(predVal: Double): (Value, Value) =
      val pred = Value(predVal)
      (pred, Loss.mse(pred, target = 1.0))

    val (pred, loss) = build(0.3)
    val analytic = loss.backward()(pred.id)
    val numeric = numericGrad(v => build(v)._2.data, 0.3)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("binaryCrossEntropy has correct gradient with respect to the prediction (target=1)") {
    def build(predVal: Double): (Value, Value) =
      val pred = Value(predVal)
      (pred, Loss.binaryCrossEntropy(pred, target = 1.0))

    val (pred, loss) = build(0.7)
    val analytic = loss.backward()(pred.id)
    val numeric = numericGrad(v => build(v)._2.data, 0.7)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("binaryCrossEntropy has correct gradient with respect to the prediction (target=0)") {
    def build(predVal: Double): (Value, Value) =
      val pred = Value(predVal)
      (pred, Loss.binaryCrossEntropy(pred, target = 0.0))

    val (pred, loss) = build(0.4)
    val analytic = loss.backward()(pred.id)
    val numeric = numericGrad(v => build(v)._2.data, 0.4)

    assert(math.abs(analytic - numeric) < tolerance)
  }

  test("binaryCrossEntropy penalizes a confident wrong prediction more than a correct one") {
    val confidentWrong = Loss.binaryCrossEntropy(Value(0.99), target = 0.0)
    val confidentRight = Loss.binaryCrossEntropy(Value(0.99), target = 1.0)
    assert(confidentWrong.data > confidentRight.data)
  }
