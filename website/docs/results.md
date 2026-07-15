---
title: Experimental Results
---

# Experimental Results

Results below come from an actual local run of `sbt "runMain scaladl.trainDemo"`
and `sbt test`, using the default configuration in `TrainDemo.scala`
(200 synthetic samples, 80/20 train/test split, 50 epochs, batch size 16,
learning rate 0.5). The raw per-epoch data is in
[`metrics/training_history.csv`](https://github.com/yourusername/scaladl-light/blob/main/metrics/training_history.csv).

| Metric                                   | Value                  |
|--------------------------------------------|------------------------|
| Training set size                          | 160 examples           |
| Test set size                              | 40 examples            |
| Total number of model parameters           | 33 (2×8 + 8 + 8×1 + 1) |
| Loss after epoch 1                         | 0.4159                 |
| Loss after epoch 50 (last)                 | 0.1388                 |
| Training accuracy, epoch 1                 | 0.9438                 |
| Training accuracy, epoch 50 (last)         | 0.9313                 |
| Accuracy on the held-out test set          | 0.9500                 |
| `sbt test` outcome                         | All tests passed       |

## Loss curve

Loss drops sharply during the first ~10 epochs (0.42 → 0.15), then plateaus
around 0.13–0.15 for the remaining 40 epochs:

| Epoch | Loss   | Train accuracy |
|-------|--------|-----------------|
| 1     | 0.4159 | 0.9438          |
| 5     | 0.1640 | 0.9313          |
| 10    | 0.1499 | 0.9375          |
| 20    | 0.1428 | 0.9313          |
| 30    | 0.1470 | 0.9250          |
| 40    | 0.1352 | 0.9500          |
| 50    | 0.1388 | 0.9313          |

## Observations

- The loss converges quickly (most of the improvement happens in the first
  10 epochs) and then oscillates in a narrow band (~0.13–0.15) rather than
  continuing to decrease monotonically. This is expected: the training loop
  uses a fixed learning rate (no decay/scheduling) and small batches
  (`batchSize = 16`), so some noise in the loss/accuracy across epochs is
  normal for plain SGD.
- Training accuracy stays consistently in the 92.5%–95% range from very
  early on, consistent with the dataset being linearly separable with a
  moderate amount of injected Gaussian noise.

## Reproducibility

All random seeds used across the experiment (weight initialization in
`Dense`, dataset generation in `SyntheticData.linearlySeparable`, per-epoch
shuffling in `Trainer.fit`) are fixed, so re-running `trainDemo` on the same
toolchain reproduces this exact sequence of numbers.
