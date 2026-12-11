# Abandoned runs

Three training directories in `checkpoints/` predate the current checkpoint
shape or were smoke tests. Their checkpoints could not be turned into holdout
lines — two fail to load at all, because they are older than the value head —
and no conclusion rested on them, so they are deleted. The last numbers they
logged are kept here rather than dropped, and each says why it was abandoned.

| run | steps | last logged loss | holdout | reason |
|---|---|---|---|---|
| `layernorm` | 1,200 | 2.4981 | not loadable | LayerNorm arm of the norm comparison. `eval` now fails with `no parameter value.weight`: the checkpoint is older than the value head. |
| `rmsnorm` | 1,200 | 2.4766 | not loadable | RMSNorm arm of the same comparison, same failure. |
| `gpu200` | 200 | 2.8723 | kl 2.7062 | A 200-step smoke test of the GPU path before the sinusoid encoding; superseded by `72k-ladder-192k-pre-gpu`, which is the parity run that mattered. |

The two norm arms ran `batch_size 32`, `lr 3e-4`, `warmup_steps 100`, 1,200
steps, and their training data was never recorded in a `run.txt` — which is the
second reason they are not evidence: 0.0216 nats apart at 38,400 samples, they
would have decided nothing. The norm in use was chosen on the structural
argument in `docs/design.md` (one gain vector instead of a gain and a bias), not
on these runs.

A fourth item, `checkpoints/gpu-sinusoids-24k-avg.txt`, was a copy of
`72k-ladder-768k-avg/eval.txt` and was deleted as a duplicate.
