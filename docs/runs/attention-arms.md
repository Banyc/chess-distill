# Attention architecture: a pair-score table, and a tied second pass

Two arms change only the attention, one at a time, at the 48,000-sample shape of
`72k-single-48k`. `--model bias` adds a learned direction-by-distance term to
every attention pair score; `--model loop` runs the four-layer stack twice with
the same parameters. The control is the same recipe, path and budget with
`--model plain`, which is the architecture every earlier run used.

| arm | variant | parameters | holdout KL (d10) | overlap | top-1 | value |
|---|---|---|---|---|---|---|
| `72k-single-48k-plain` | plain | 813,829 | **1.4635** | 0.2163 | 0.4170 | 0.1677 |
| `72k-single-48k-bias` | bias | 814,054 | 1.4744 | 0.2168 | 0.4175 | 0.1617 |
| `72k-single-48k-loop` | loop | 813,829 | 1.4887 | 0.2156 | 0.4135 | 0.1720 |

- **The bias arm sits inside the spread; the loop arm does not, in either
  direction.** The bias arm is +0.0109 nats, 0.56x the 0.0195 spread; the loop arm
  is +0.0252, 1.29x, so it is worse than the control by more than the spread —
  a result in the wrong direction, not a separation in favour of attention.
- **The control is the recorded baseline.** 1.4635 against `72k-single-48k`'s
  1.4716 on the same path (-0.0081, 0.42x) and `72k-single-48k-p34`'s 1.4537 on
  the candle path (+0.0098, 0.50x), so the three-way comparison is the
  architecture, not the backend.
- **The second pass costs compute and buys nothing here.** 0.305 against 0.240
  s/step, on a shared device, for the same parameters and the same 1,500 steps.

![pair bias and tied loop against the plain control](figures/fig-claim-attention.svg)

## What this does not settle

The 48,000-sample spread is 0.0195 across four draws (`gates.md`), and one seed
per arm still cannot separate a 0.01-nat effect from initialisation. The
horizon may also be the whole story: tying the stack doubles the depth that
1,500 steps have to train through, so "no help at 48,000 samples" is not "no
help once there are samples to use it". Both arms need a second seed at this
shape, and the direction that survives needs the 792k recipe, before either is
believed.

Next, in order: a second pair at this budget for a spread; whichever arm holds,
at the 792k recipe.

Reproduce: `chess-distill train-gpu --data data/corpus-72k --model-config
configs/model/default.toml --train-config docs/runs/72k-single-48k-<arm>/train.toml
--out checkpoints/72k-single-48k-<arm> --model <arm>`, then `eval --data
data/holdout-d10-2k --checkpoint checkpoints/72k-single-48k-<arm>/final`.
