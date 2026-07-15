ThisBuild / scalaVersion := "3.3.4"
ThisBuild / version      := "0.1.0-SNAPSHOT"
ThisBuild / organization := "unibo.yikuang"

lazy val root = (project in file("."))
  .settings(
    name := "scaladl-light",
    libraryDependencies += "org.scalatest" %% "scalatest" % "3.2.19" % Test,
    Test / logBuffered := false,
    Test / parallelExecution := false,
    scalacOptions ++= Seq(
      "-deprecation",
      "-feature",
      "-unchecked"
    ),
    // sbt-assembly: builds a single runnable JAR (used by the release workflow).
    assembly / assemblyJarName := "scaladl-light.jar",
    assembly / mainClass := Some("scaladl.trainDemo"),
    assembly / assemblyMergeStrategy := {
      case PathList("META-INF", xs @ _*) => MergeStrategy.discard
      case _                             => MergeStrategy.first
    }
  )
