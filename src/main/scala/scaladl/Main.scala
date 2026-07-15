package scaladl

import scaladl.core.Value

// Minimal runnable example: y = relu(x * w + b), checking gradients by hand.
@main def run(): Unit =
  val x = Value(2.0)
  val w = Value(-3.0)
  val b = Value(8.0)

  val y = (x * w + b).relu

  println(s"forward result: $y")

  val grads = y.backward()

  println(s"dy/dx = ${grads.getOrElse(x.id, 0.0)}")
  println(s"dy/dw = ${grads.getOrElse(w.id, 0.0)}")
  println(s"dy/db = ${grads.getOrElse(b.id, 0.0)}")
