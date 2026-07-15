package scaladl.core

import java.util.concurrent.atomic.AtomicLong

// Used only to index the gradient map in backward(); doesn't affect immutability.
private object IdGen:
  private val counter = new AtomicLong(0L)
  def next(): Long = counter.getAndIncrement()

/** Immutable node in a scalar computational graph (DAG). */
final class Value private (
    val id: Long,
    val data: Double,
    val prev: Seq[Value],
    val op: String,
    private val localGradFn: Double => Seq[Double]
):

  def +(that: Value): Value =
    Value.make(data + that.data, Seq(this, that), "+", g => Seq(g, g))

  def *(that: Value): Value =
    Value.make(data * that.data, Seq(this, that), "*", g => Seq(g * that.data, g * data))

  def -(that: Value): Value =
    this + (that * Value(-1.0))

  def unary_- : Value =
    this * Value(-1.0)

  def pow(n: Double): Value =
    Value.make(
      math.pow(data, n),
      Seq(this),
      s"pow($n)",
      g => Seq(g * n * math.pow(data, n - 1))
    )

  def relu: Value =
    Value.make(
      math.max(0.0, data),
      Seq(this),
      "relu",
      g => Seq(if data > 0.0 then g else 0.0)
    )

  def sigmoid: Value =
    val s = 1.0 / (1.0 + math.exp(-data))
    Value.make(s, Seq(this), "sigmoid", g => Seq(g * s * (1.0 - s)))

  def tanh: Value =
    val t = math.tanh(data)
    Value.make(t, Seq(this), "tanh", g => Seq(g * (1.0 - t * t)))

  def log: Value =
    require(data > 0.0, s"log: expected a positive value, got $data")
    Value.make(math.log(data), Seq(this), "log", g => Seq(g / data))

  // Topologically sorts the graph, then walks it in reverse accumulating
  // gradients into an immutable map instead of mutating the nodes.
  def backward(): Map[Long, Double] =
    val visited = scala.collection.mutable.Set.empty[Long]
    val order = scala.collection.mutable.ArrayBuffer.empty[Value]

    def topoSort(v: Value): Unit =
      if !visited.contains(v.id) then
        visited += v.id
        v.prev.foreach(topoSort)
        order += v

    topoSort(this)

    var grads: Map[Long, Double] = Map(this.id -> 1.0)

    for node <- order.reverse do
      val upstream = grads.getOrElse(node.id, 0.0)
      if node.prev.nonEmpty then
        val localGrads = node.localGradFn(upstream)
        for (child, lg) <- node.prev.zip(localGrads) do
          grads = grads.updated(child.id, grads.getOrElse(child.id, 0.0) + lg)

    grads

  override def toString: String = f"Value(data=$data%.6f, op=$op, id=$id)"

object Value:

  def apply(data: Double): Value =
    make(data, Seq.empty, "leaf", _ => Seq.empty)

  private def make(
      data: Double,
      prev: Seq[Value],
      op: String,
      localGradFn: Double => Seq[Double]
  ): Value =
    new Value(IdGen.next(), data, prev, op, localGradFn)

  def sum(vs: Seq[Value]): Value =
    vs.reduce(_ + _)

  // Lets you write `2.0 * someValue` (Double on the left).
  extension (d: Double)
    def *(v: Value): Value = Value(d) * v
    def +(v: Value): Value = Value(d) + v
