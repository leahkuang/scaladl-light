package scaladl.train

import java.io.{File, PrintWriter}

object MetricsExporter:

  def toCsv(history: Seq[EpochResult], path: String): Unit =
    val file = new File(path)
    Option(file.getParentFile).foreach(_.mkdirs())

    val writer = new PrintWriter(file)
    try
      writer.println("epoch,loss,accuracy")
      history.foreach { r =>
        writer.println(f"${r.epoch},${r.loss}%.6f,${r.accuracy}%.6f")
      }
    finally
      writer.close()
