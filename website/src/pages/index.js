import React from "react";
import clsx from "clsx";
import Link from "@docusaurus/Link";
import Layout from "@theme/Layout";
import styles from "./index.module.css";

function HomepageHeader() {
  return (
    <header className={clsx("hero hero--primary", styles.heroBanner)}>
      <div className="container">
        <h1 className="hero__title">ScalaDL-Light</h1>
        <p className="hero__subtitle">
          A lightweight, purely functional Deep Learning library in Scala 3
        </p>
        <div className={styles.buttons}>
          <Link className="button button--secondary button--lg" to="/docs/intro">
            Read the project report
          </Link>
        </div>
      </div>
    </header>
  );
}

export default function Home() {
  return (
    <Layout
      title="ScalaDL-Light"
      description="Project report for ScalaDL-Light: a lightweight functional Deep Learning library in Scala 3"
    >
      <HomepageHeader />
      <main>
        <div className="container margin-vert--lg">
          <div className="row">
            <div className="col col--8 col--offset-2">
              <h2>What is this?</h2>
              <p>
                ScalaDL-Light is a minimal, purely functional Deep Learning
                library implemented in Scala 3 as a university project. It
                provides a small reverse-mode automatic differentiation
                engine built on an immutable computational DAG, a
                declarative DSL for defining neural network models, a data
                pipeline built on native Scala collections, and a functional
                training loop with CSV metrics export.
              </p>
              <p>
                This site is the project report, organized sprint by sprint
                following the SCRUM-inspired process used to build the
                library. Start with the{" "}
                <Link to="/docs/intro">Introduction</Link>, or jump straight
                to the <Link to="/docs/architecture">architecture overview</Link>.
              </p>
            </div>
          </div>
        </div>
      </main>
    </Layout>
  );
}
