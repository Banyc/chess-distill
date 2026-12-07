# The objective

Cross entropy against Stockfish's distribution minimizes the divergence between
the teacher's move distribution and the model's. The teacher's own entropy does
not depend on the weights, so it shifts the loss by a constant and disappears
from the gradient: what the weights see is `KL(p ‖ q)`.

## The teacher's distribution

Stockfish's MultiPV mode returns the `k` best moves of a position, best first,
each with a score `s_i` in centipawns from the side to move. A score ranks the
moves; the loss needs a probability for each, so the scores are turned into

\[
p_i = \frac{\exp(s_i / T)}{\sum_{j=1}^{k} \exp(s_j / T)}
\]

`T`, in centipawns, is the temperature: as it grows the target flattens toward
uniform over the `k` ranked moves, and as it shrinks the target concentrates on
the best one. The best move always receives the largest `p_i`, so `T` cannot
change the ranking — only how much of the target is spent on the runner-ups.

Mate scores have no centipawn value, so a mate is projected onto the same axis
with a fixed mate value `M` (10 000 by default): mate in `n` for the side to move
is worth `M - n`, and being mated in `n` is worth `-(M + n)`. Shorter mates then
outrank longer ones on both sides of zero, and every mate outranks every
ordinary score.

## The model's distribution

The encoder emits one logit `z_i` per move index. Only the legal indices `L` of
the position can be played, and the model's distribution is the softmax
restricted to them:

\[
q_i = \frac{\exp(z_i)}{\sum_{j \in L} \exp(z_j)} \quad \text{for } i \in L,
\qquad q_i = 0 \ \text{ otherwise.}
\]

The restriction is not a convenience: an index outside `L` names no move in this
position, so there is nothing for a probability to be assigned to.

## The loss

\[
\mathcal{L} = -\sum_{i \in L} p_i \log q_i
\]

With `p` summing to 1 over the scored moves and `q` summing to 1 over `L`,

\[
\mathcal{L} = H(p) + \mathrm{KL}(p \,\|\, q),
\]

so minimizing `L` minimizes `KL(p ‖ q)`: the model is pushed to reproduce the
teacher's distribution, not merely to agree with its first move. `p` enters the
gradient only as a weight.

Differentiating with respect to a legal logit gives

\[
\frac{\partial \mathcal{L}}{\partial z_k} = q_k - p_k :
\]

the model's own mass on a move minus the teacher's. A move the teacher rates
above the model's current belief is raised, one it rates below is lowered, and
the size of the step is the disagreement. Moves outside the `k` ranked lines
have `p = 0`, so they are pushed down in proportion to the mass the model spends
on them.

## What `p` is not

`p` is a distribution over the `k` ranked lines, not over every legal move. The
`k`-th line gets whatever the softmax over the ranked scores gives it; the
unranked moves get nothing rather than the residual mass. Raising `k` is the
only thing that widens the target's support — the temperature changes its shape,
not its support.

For a mate-free position with scores `0` and `100` centipawns and `T = 100`,
the target is `0.269` on the first move and `0.731` on the second, and a model
whose logits match the scores pays `0.582` nats of entropy: the floor the loss
reaches when the two distributions agree.
