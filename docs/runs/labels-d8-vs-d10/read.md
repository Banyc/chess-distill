# Deeper labels, same positions, same budget

Two corpora built from one random walk (seed 4, 100,000 positions, MultiPV 4), one
labelled at depth 8 and one at depth 10, each trained with the composed encoding
for 600,000 samples (18,750 steps at batch 32, lr 3e-4 → 3e-5) and scored on
`holdout-d10-2k`.

| labels | kl | top-1 | overlap | value |
|---|---|---|---|---|
| depth 8 | **1.2135** | 0.4530 | 0.2496 | 0.1188 |
| depth 10 | 1.2380 | 0.4545 | 0.2664 | 0.1202 |

The deeper teacher is 0.0245 *worse* on KL — about 1.3× the 48,000-sample spread —
while overlap rises 0.0168 and top-1 by 0.0015. Relabelling deeper does not buy
KL against a depth-10 holdout; it buys agreement on the tail and loses on the
peak, which is the hedging trade the gate exists to refuse.

The teacher gap measured on the same shard explains why the ceiling is not the
binding term: the depth-8 and depth-10 teachers differ by 0.42-0.48 nats KL on
identical positions (`run.txt` in this directory), and a student that fitted
depth 8 exactly would sit about that far from the scoring teacher. Both arms are
at 1.21-1.24, so the model's own fit is more than twice the label ceiling.

This closes the labels hypothesis at this budget. The corpus's own labels are not
what limits the composed line.

Per-step records: the two runs' `metrics.csv` files are 18,750 rows each and the
repository's snapshot guard refuses files past 1 MiB, so they stay in
`checkpoints/labels-d8/metrics.csv` and `checkpoints/labels-d10/metrics.csv`
(both ignored) rather than in this directory. `d8-eval.txt` and `d10-eval.txt`
hold the two scored lines, and the table above carries the numbers.
