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
| `72k-single-48k` | none | **1.4716** | 0.2184 | 0.4100 | 0.1694 | **1.4914** | 1.3929 |
| `72k-single-48k-la8` | 8 candidates | 1.5065 | **0.2348** | **0.4475** | 0.2785 | 1.5200 | 1.4136 |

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

![breadth against depth, and the search removed](figures/fig-claim-lookahead.svg)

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
chess-distill train-gpu --data data/corpus-72k --model-config docs/runs/72k-single-48k-la8/model.toml \
    --train-config docs/runs/72k-single-48k-la8/train.toml --out checkpoints/72k-single-48k-la8
chess-distill eval-gpu --data data/holdout-d10-2k --checkpoint checkpoints/72k-single-48k-la8/final
```

`model.toml` carries `lookahead = 8`; without the key the forward pass is the one
it was, which `eval-gpu` on `72k-single-48k-p34/final` confirms by reproducing the
candle line on all six numbers. `data/` and `checkpoints/` are the default
workspace's, where every artifact named in this file lives; the `docs/runs/` paths
are repository-relative.

## Three measurements on the same budget

Every arm below is a fresh initialisation on the burn path, 1,500 steps at
batch 32 (48,000 samples) on `data/corpus-72k`, the same schedule, and 813,829
parameters. They are comparable to each other and not to the CPU lines, which
differ by the initialisation as well as the device.

| arm | candidates × plies | children per position | d10 KL | d8 KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|---|
| `72k-single-48k` | — | 0 | 1.4716 | 1.4914 | 0.2184 | 0.4100 | 0.1694 |
| `72k-single-48k-la8` | 8 × 1 | 8 | 1.5065 | 1.5200 | 0.2348 | 0.4475 | 0.2785 |
| `72k-single-48k-la64` | 64 × 1 | up to 64 | **1.2619** | **1.2724** | 0.2580 | 0.4610 | 0.2118 |
| `72k-single-48k-la8p2` | 8 × 2 | 64 | 1.4775 | 1.4899 | 0.2407 | 0.4555 | 0.1960 |

### 1. The teacher decides how the lookahead looks

`docs/runs/holdout-d1/` scores the first two arms against a **depth-1** teacher
on the same 2,000 positions (FEN-for-FEN identical to `holdout-d10-2k`, checked
with `strings | sort -u | comm`):

| scored against | off | 8 candidates | difference |
|---|---|---|---|
| depth 10 | 1.4716 | 1.5065 | **+0.0349** (0.90× the 0.0389 spread) |
| depth 1 | 1.7381 | 1.7392 | **+0.0011** (0.03×) |

**Verdict: answers the teacher question, and the answer is that the penalty was
never about chess.** Against a myopic teacher the lookahead costs nothing at all,
while its advantages survive both teachers: against depth 10, top-1 +0.0375
(0.4100 → 0.4475) and overlap +0.0164 (0.2184 → 0.2348); against depth 1, top-1
+0.0470 (0.3345 → 0.3815) and overlap +0.0240 (0.1924 → 0.2164). What one ply of
the model's own value produces is *disagreement with search*, and the depth-10
holdout is the only one of the two that can see it.

### 2. The candidate set was the constraint

**Verdict: answers it.** Widening the candidates from the prior's top eight to
every legal move turns a 0.0349-nat loss into a **0.2097-nat gain** at the same
48,000 samples — 5.4× the spread, and 0.2446 better than the eight-candidate arm
for the same number of children per position. The top-8 rule could only ever
re-rank the prior it was given, so it was confirming itself; given every legal
move, one ply of the model's own value is the best result this line has produced.

### 3. Depth without breadth does nothing

**Verdict: answers the plies question, negatively.** Two plies at eight
candidates lands at 1.4775 — **+0.0059, 0.15× the spread**, indistinguishable
from no lookahead at all — and 0.2156 *worse* than spending the same 64 children
on breadth instead of depth (`72k-single-48k-la64`). Deeper search over a narrow
candidate set is not a substitute for wide search over a shallow one here; the
gain in measurement 2 came from breadth, not from the extra ply.

### What this does not settle

- One arm per configuration, unseeded initialisation, so `72k-single-48k-la64`'s −0.2097
  has no within-configuration spread of its own; it is 5.4× the 0.0389 measured
  at 792k, and the next step is a second all-candidates arm rather than a claim.
- The two-ply arm uses 8 candidates at *both* levels. Two plies over all legal
  moves is unmeasured, and it is the combination measurement 2 says is worth
  trying (64 × 64 children, about 16× this arm's cost per step).
- Breadth is not free: `72k-single-48k-la64` ran at 2.15 s/step of its own, from artifact
  timestamps, because each step encodes 64 children per position instead of none.
  No cross-arm clock comparison is made, and no ratio is claimed.
