# Names

Two trees hold this project's artifacts: `data/` (untracked corpora and the
holdouts) and `docs/runs/` (tracked per-run records). Both are named so that a
path says what it is without opening it.

## Corpora: `corpus-<positions>[-<depth>]`

A corpus is a union of shard sets, assembled by copying with a prefix. Its name
carries the only number that matters for a training run — how many labelled
positions it contains — and a depth suffix when the whole corpus is one depth.

| name | positions | composition |
|---|---|---|
| `corpus-72k` | 72,000 | 12,000 depth-10 (seed 1) + 60,000 depth-8 (seed 3) |
| `corpus-240k-d8` | 240,000 | `vol-d8-240k-s4` |
| `corpus-240k-d10` | 240,200 | 220,000 seed 9 + 15,000 seed 10 + 5,200 seed 11, all depth 10 |
| `corpus-312k` | 312,000 | 12,000 depth-10 + 300,000 depth-8 (seeds 3 and 4) |
| `corpus-552k` | 552,000 | `corpus-312k` + `vol-d8-240k-s5` |
| `corpus-792k` | 792,000 | `corpus-552k` + `vol-d8-240k-s6` |
| `corpus-1192k` | 1,192,000 | `corpus-792k` + `vol-d8-400k-s7` |

## Shard sets: `vol-<depth>-<positions>-s<seed>`

A generated set of positions, named by teacher depth, count and generator seed.

| name | positions | depth | seed |
|---|---|---|---|
| `vol-d10-12k-s1` | 12,000 | 10 | 1 |
| `vol-d8-60k-s3` | 60,000 | 8 | 3 |
| `vol-d8-240k-s4` | 240,000 | 8 | 4 |
| `vol-d8-240k-s5` | 240,000 | 8 | 5 |
| `vol-d8-240k-s6` | 240,000 | 8 | 6 |
| `vol-d8-400k-s7` | 400,000 | 8 | 7 |
| `vol-d10-225k-s9` | 225,138 | 10 | 9 (its twelfth shard is truncated and renamed `.truncated`) |
| `vol-d10-15k-s10` | 15,000 | 10 | 10 |
| `vol-d10-5k-s11` | 5,200 | 10 | 11 |

Holdouts keep the same shape: `holdout-d10-2k` (the scoring set),
`holdout-d8-2k` (a depth-8 sanity set) and `holdout-d1-2k` (a depth-1 teacher on
the same 2,000 positions, so the labels change and the positions do not).
`docs/runs/holdout-d1/` is the record of that measurement and of the two
checkpoints scored against it; it trains nothing, so it carries no protocol.

## Runs: `<corpus>-<protocol>-<samples>[-<variant>]`

`docs/runs/<name>/` and `checkpoints/<name>/` share one name. The three parts
are the corpus, the schedule protocol, and the total training samples consumed
(`steps × batch`), which is the axis the results are compared on.

| protocol | schedule |
|---|---|
| `ladder` | cycles of cosine 3e-4 → 3e-5, one restart per cycle |
| `single` | one cosine 3e-4 → 3e-5 from a fresh initialisation, no restart |
| `slow` | continuation cycles at 1e-4 → 1e-5 |
| `avg` | no training; a merge of two checkpoints |
| `d256` | the wide model (`d_model` 256) instead of 812,805 parameters |

Variants append one token: `seed2` (a fresh replication), `gpu` (the re-run that
pinned the GPU to the candle numbers), `pre` (the runs from before the fixed
sinusoid position encoding landed, kept because their numbers are quoted).
A lookahead variant names the candidate set and the depth: `la<k>` is one ply
over the top `k` candidates, `la64` being the cap, so every legal move in
essentially every position; `la<k>p<n>` states the ply count as well.
`dist<k>` marks an arm trained against the model's own one-ply search as a target,
with the plain forward pass.
`sym` marks the arm trained with half of every batch rotated and colour-swapped.
`p<k>m` and `p<k>a` name a subset of the one-ply planes: the base encoding
plus the material balance, or plus the attack/threat/mobility maps.
`c<k>` states a ladder-style arm's cycle count when the arms differ in
it: `c6` shares one budget over six cycles, `c3` over three.
`p<k>` marks the plane count where an arm tests it: `p26` is the encoding before the
one-ply planes landed, `p34` the current one.
`recipe` marks the batch-128, zero-weight-decay arm.

| name | KL | what it is |
|---|---|---|
| `12k-ladder-38k-pre` | 1.7041 | the 1,200-step baseline |
| `12k-ladder-192k-pre` | 1.7684 | more steps on 12,000 positions (overfits) |
| `72k-ladder-192k-pre` | 1.6739 | the data lever, CPU |
| `72k-ladder-192k-pre-gpu` | 1.6757 | the same run on the Radeon |
| `72k-d256-192k-pre` | 1.6712 | 2.78× parameters at the same budget |
| `72k-ladder-192k` | 1.6281 | first run after the sinusoid encoding |
| `72k-ladder-384k` | 1.5997 | one more cycle |
| `72k-ladder-768k` | 1.5963 | the third cycle |
| `72k-ladder-768k-avg` | 1.5571 | last two checkpoints averaged |
| `72k-slow-1152k` | 1.5675 | the slow cycle that reopened the sample axis |
| `72k-slow-1536k-cpu` | 1.5899 | one more dose of the same corpus |
| `312k-ladder-192k` | 1.6559 | the larger corpus at a fixed sample budget |
| `312k-ladder-768k` | 1.5468 | the ladder on 312,000 positions |
| `312k-ladder-768k-seed2` | 1.5733 | its second seed: 0.0265 spread |
| `312k-d256-768k` | 1.5989 | capacity, again not paying |
| `312k-slow-1152k` | 1.5064 | more samples on the winner |
| `552k-ladder-1360k` | 1.4973 | 552,000 positions |
| `552k-slow-1744k` | 1.4528 | early-stopped, so more epochs |
| `552k-ladder-2496k` | 1.2882 | the confound test: same schedule, fewer positions |
| `792k-ladder-2496k` | 1.2275 | best ladder |
| `792k-ladder-2496k-seed2` | 1.2664 | its second seed: 0.0389 spread |
| `792k-d256-2496k` | 1.5113 | capacity at 2.5M samples |
| `792k-slow-2880k` | **1.1672** | the best line before the encoding work; superseded by `792k-slow-2880k-p34` and `full-792k-composed` |
| `240k-d10-ladder-874k` | 1.5377 | depth 10 at 240,200 positions |
| `240k-d8-ladder-874k` | 1.5468 | depth 8 at the same budget |
| `1192k-ladder-4339k` | 1.1944 | past the corpus knee |
| `72k-single-48k` | 1.4716 | the no-lookahead baseline of the lookahead arms |
| `72k-single-48k-la8` | 1.5065 | one ply over the prior's top eight: worse than none |
| `72k-single-48k-la64` | 1.2619 | one ply over every legal move the cap allows: the arm that pays |
| `72k-single-48k-la8p2` | 1.4775 | two plies over eight candidates: depth without breadth |
| `792k-single-2880k-recipe` | 1.3664 | batch 128, no weight decay, one cycle: the recipe costs 0.1992 |

## Figures: `figures/fig-*.svg`

Two tables feed the figures, and both are tracked beside them: `ladder.csv` is
one row per measured holdout line (`run,corpus,samples,epochs,kl,...`), and
`claims.csv` is one row per claim (`figure,label,value,reference`), where the
reference is the line the claim is measured against. Three more tables carry the
readings whose `x` is not a sample count: `diagnostics-temperature.csv`
(`series,x,y` over the logit scale), `diagnostics-buckets.csv` (the holdout split
by teacher entropy at three temperatures) and `checks-buckets.csv` (the control
and the checks arm on the same quartiles).

| figure | mode | what it draws |
|---|---|---|
| `fig-loss-early.svg` | `plot --run ...` | loss and KL of the pre-encoding runs |
| `fig-loss-792k-ladder.svg` | `plot --run ...` | the 792k ladder alone |
| `fig-loss-ladder.svg` | `plot --run ...` | four ladder runs on one axes |
| `fig-steps-72k.svg` | `plot --scaling --corpus 72000` | KL against samples, 72k only |
| `fig-scaling.svg` | `plot --scaling` | KL against samples, one colour per corpus |
| `fig-scaling-epochs.svg` | `plot --scaling --x epochs` | the same lines against epochs |
| `fig-claim-*.svg` | `plot --compare --figure <name>` | one row per claim: hollow reference, filled measurement, signed delta |
| `fig-temperature.svg` | `plot --curve` | holdout KL against tau, one line per reading |
| `fig-buckets.svg` | `plot --curve` | holdout KL against teacher entropy at tau 0.7, 1.0 and 1.5 |
| `fig-checks-buckets.svg` | `plot --curve` | the control and the checks arm against teacher entropy |
