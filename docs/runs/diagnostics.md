# Where the 1.1672 sits: a global temperature and the teacher's own width

Two readings on the then-best line, `792k-slow-2880k/final`, both eval-only: does a
single softmax temperature reduce the holdout KL, and how does the residual
divide across the teacher's own entropy? The raw outputs are in
`diagnostics-792k/`.

## The global temperature

`--logit-scale` divides every logit before the loss; `1.0` is the model's own
scale.

| tau | kl | overlap | top-1 |
|---|---|---|---|
| 0.5 | 1.6526 | 0.3368 | 0.4515 |
| 0.7 | 1.2889 | 0.3035 | 0.4515 |
| 0.85 | 1.1928 | 0.2768 | 0.4515 |
| **1.0** | **1.1672** | 0.2509 | 0.4515 |
| 1.2 | 1.1888 | 0.2196 | 0.4515 |
| 1.5 | 1.2708 | 0.1815 | 0.4515 |
| 2.0 | 1.4304 | 0.1397 | 0.4515 |

The minimum is the model's own scale. The model is already the best single
temperature it can be, on the one number the training objective minimises. Top-1
is constant across the sweep, as a monotone rescaling must be.

![holdout KL against tau](figures/fig-temperature.svg)

## The teacher's width

`--buckets 4` splits the holdout into quartiles of teacher entropy, sharp first.

| bucket | teacher H | loss | kl | top-1 | overlap |
|---|---|---|---|---|---|
| 1/4 | 0.1705 | 1.1736 | **1.0031** | 0.6660 | 0.4513 |
| 2/4 | 0.8224 | 1.8565 | 1.0341 | 0.5040 | 0.2672 |
| 3/4 | 1.1831 | 2.4303 | 1.2471 | 0.3440 | 0.1660 |
| 4/4 | 1.3476 | 2.7320 | 1.3844 | 0.2920 | 0.1191 |

The excess is not the ambiguous tail's. On positions the teacher calls almost
deterministically (H 0.17) the student still pays a full nat of KL — its cross
entropy is 1.17 where the floor is 0.17 — and its best move is the teacher's only
two times in three. On the flattest quartile it is closer to the floor than the
sharp one is, in relative terms.

## The quartiles disagree about temperature

| bucket | tau 1.0 | tau 0.7 | tau 1.5 |
|---|---|---|---|
| 1/4 | 1.0031 | **0.9366** | 1.2766 |
| 2/4 | 1.0341 | 1.1201 | 1.1741 |
| 3/4 | 1.2471 | 1.4646 | 1.2720 |
| 4/4 | 1.3844 | 1.6344 | **1.3605** |

Sharpening buys 0.0665 in the sharp quartile and costs 0.12-0.22 in the other
three; flattening buys 0.0242 in the flattest and costs everywhere else. A single
temperature has nothing to win — which is why the global sweep bottoms out at
1.0 — but the *shape* of the disagreement is informative: the model is
under-committed where the position is decided and over-committed where it is not.

![holdout KL against teacher entropy at tau 0.7, 1.0 and 1.5](figures/fig-buckets.svg)

## What this leaves

The residual is not a global softmax artefact, so no temperature term in the
loss can buy it, and the old "hedging" reading of the 0.77 nats is wrong in the
one place that matters: the student is too flat on decided positions, not too
confident on ambiguous ones. What remains is position-conditional confidence
plus the ranking itself — which is a question about what the net can see. That is
what the five plane groups are for.
