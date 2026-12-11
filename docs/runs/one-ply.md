# One ply of lookahead, inside the forward pass

`src/model/lookahead.rs` (candle) and `Net::forward_with_lookahead` (burn) score a
move by the value of the position it leads to, from the same trunk:

```
score(m) = logit(m) + 4 * (-v(child(p, m)))
```

The negation is the convention: `v` is signed for the side to move, and the
child's side to move is the opponent. Only the top `lookahead` candidates by the
prior are scored, so a step costs `lookahead` extra positions per position
instead of one per legal move. The gradient runs through the children as well as
through the parent's own pass. No parameters are added: both arms below count
813,829.

## The pair

Both arms are freshly initialised on the burn path, 1,500 steps at batch 32
(48,000 samples) on `data/corpus-72k`, lr 3e-4 → 3e-5, warmup 160, weight decay
0.01. The pair differs in the lookahead and the seed.

**The device was shared.** The user's `792k-recipe-2880k` run (PID 4112318,
started 22:33:56) was alive through both arms, by the user's direction after they
reported the GPU free; it was not free. That costs the clocks and cannot move the
numbers: the batch order is the shard order with no shuffle, the schedule is a
function of the step, and the initialisation is drawn per run, so no entry in
either `eval.txt` depends on when a step ran. No clock comparison between the arms
is made anywhere, and the clocks recorded in each `run.txt` come from artifact
timestamps (7m07s for the baseline, 1,000 steps in 6m35s for the lookahead arm),
not from an exclusivity claim.

| arm | lookahead | d10 KL | overlap | top-1 | value | d8 KL | train kl, last 200 |
|---|---|---|---|---|---|---|---|
| `one-ply-off` | none | **1.4716** | 0.2184 | 0.4100 | 0.1694 | **1.4914** | 1.3929 |
| `one-ply-8` | 8 candidates | 1.5065 | **0.2348** | **0.4475** | 0.2785 | 1.5200 | 1.4136 |

## Verdict

**It does not beat the baseline.** +0.0349 nats on the depth-10 holdout, 0.90× the
0.0389 spread measured at 792,000 samples; on the depth-8 holdout, +0.0286,
0.74×. Inside one spread, so this pair cannot separate "no effect" from a small
cost, and it certainly does not show a gain. The 192,000-sample gate is therefore
not climbed: the goal's rule was that only a pilot beyond the spread buys the
next rung.

The shape of the two columns is the interesting part. Lookahead made the student
**sharper on the teacher's best move** — top-1 0.4100 → 0.4475, overlap 0.2184 →
0.2348 — while moving its whole distribution **away** from the teacher's, which
is the KL. That is the KL/overlap divergence this file recorded before at 312k:
KL scores coverage of the teacher's tail, overlap and top-1 score the product of
the two peaks, and a rule that re-ranks by the model's own value sharpens the
peak without widening the tail.

## What this does not settle

- **The candidate set is the prior's own top eight**, so a move the prior ranks
  ninth can never be lifted; the rule confirms the policy it was given.
- **One ply of the model's own value is not a search.** The trunk has four layers
  and no lookahead, so the child values are as myopic as the parent's preference.
  Nothing here tests deeper planning; the earlier arm on the *plane* encoding
  (0.22 nats) was a static feature change, not iteration either.
- The value head gets worse (0.1694 → 0.2785) because every step now also pushes
  gradient through the children; the trunk is shared and the value target is the
  parent's only.
- One pair, unseeded initialisation, on a device shared with another training run. A second pair would put a number on the
  spread at this budget, which has never been measured; the 0.0389 borrowed here
  comes from 792,000 samples. Borrowing it is generous to the arm rather than to
  the baseline: the spread is initialisation noise, initialisation matters more
  the fewer samples a run sees, so the true spread at 48,000 samples is at least
  0.0389 - and +0.0349 fails to clear even the smaller, borrowed one.

## Reproduce

```
chess-distill train-gpu --data data/corpus-72k --model-config docs/runs/one-ply-8/model.toml \
    --train-config docs/runs/one-ply-8/train.toml --out checkpoints/one-ply-8
chess-distill eval-gpu --data data/holdout-d10-2k --checkpoint checkpoints/one-ply-8/final
```

`model.toml` carries `lookahead = 8`; without the key the forward pass is the one
it was, which `eval-gpu` on `arm-34-plane/final` confirms by reproducing the
candle line on all six numbers.
