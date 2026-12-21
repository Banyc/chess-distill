# Runs

Which levers buy held-out KL? One holdout, one change per run: steps, data
volume, capacity, the position encoding, the one-ply facts, schedule shape,
lookahead and attention.

the best line is `full-792k-composed-la64-full`: **KL 0.8804**, top-1 0.5540,
overlap 0.3193 on the holdout; its loss is 1.7613 against that holdout's floor
`H(p) = 0.8809`, so the 0.8804 nats of KL are what is open. It is the 40-plane
composed encoding with lookahead over every legal move (lookahead = 64, one ply)
inside the forward pass, 90,000 steps = 2,880,000 samples = 3.64 epochs, run alone.
Its schedule is not the composed line's ladder: it is a 24,000-step cosine from
scratch followed by a 66,000-step cosine resumed from that final, so it changes the
schedule shape as well as adding the search; a ladder-schedule copy is
`full-792k-composed-la64-ladder` (see below). Against the composed baseline it is
-0.0856 = 2.2x the spread, top-1 +0.0385 and overlap +0.0224: a gate result, the
first arm since the 34-plane encoding to clear the spread at the top budget and
the best line measured here. Behind it is the wide shape at 180,000 steps
(`full-792k-composed-wide-ladder`, 0.9441) and the composed seeds 0.9660, 0.9531,
0.9506 (range 0.0154); and
the composed encoding is the one arm at the top of the budget the gate calls a
result: −0.0592 against the 34-plane line it
builds on, `792k-slow-2880k-p34` (KL 1.0252), which is 1.52× the spread with
top-1 and overlap rising too. The single-group arms sit inside the spread —
`see` 0.9928, `discovered` 0.9969, `checks` 0.9996 — and the 34-plane encoding
is 0.1420 better than the same schedule with 26 planes, 3.65× the spread. The
rest of this file is how each lever was measured and what it cost.

## Design

- **Holdout**: 2,000 positions, Stockfish depth 10, MultiPV 4, seed 2, the first
  8 plies of each game played but not recorded. It is passed to `eval`, never to
  `train`, and shares no position with either corpus.
- **Corpora**: `data/` holds 12,000 positions at depth 10 (seed 1) and
  `data/vol-d8-60k-s3/` 60,000 at depth 8 (seed 3); `data/corpus-72k/` holds both. Seed
  3 rather than 1 because the generator's random walk, not the teacher, fixes
  the positions: seed 1 with the same 100-ply games replays the 12,000-position
  corpus, and a seed-3 walk still shares 111 of the 72,000 records with it, all
  short-opening transpositions.
- **Budget**: the first three runs each saw 192,000 samples, so a difference
  there is a lever difference; later sections state their own budgets. The
  baseline is the 1,200-step run the repo already had.
- **Schedule**: lr 3e-4, cosine to 3e-5, warmup at 8% of the run's steps.

Every figure is drawn from a tracked table beside it. In the claim figures a
hollow circle is the reference and a filled circle the measurement.

## Holdout

| run | change | train samples | parameters | clock | loss | KL | overlap | top1 | value |
|---|---|---|---|---|---|---|---|---|---|
| baseline | — | 38,400 | 820,997 | 8m46s | 2.5851 | 1.7041 | 0.1740 | 0.3660 | 0.6543 |
| 12k-ladder-192k-pre | 5× steps | 192,000 | 820,997 | 39m02s | 2.6493 | 1.7684 | 0.1890 | 0.3640 | 0.3840 |
| b-data | 6× corpus | 192,000 | 820,997 | 39m16s | 2.5548 | 1.6739 | 0.1894 | 0.3740 | 0.3727 |
| 72k-d256-192k-pre | 2.8× parameters | 192,000 | 2,278,085 | 68m36s | 2.5521 | 1.6712 | 0.1866 | 0.3755 | 0.3126 |

`loss` is the policy cross entropy on the holdout; its floor there is
`H(p) = 0.8809`, so `KL = loss - 0.8809` is the distance still open. Every row
is scored on the same 2,000 positions; the `train samples` column counts what
the optimizer saw, not what the eval read.

![loss and KL, running means](figures/fig-loss-early.svg)

## Ranking

Data volume is the lever.

- **Data**: B against A, same steps and same samples, is 0.0945 nats lower
  (1.6739 against 1.7684), 5.3% of A's distance.
- **Steps alone**: A against the 1,200-step baseline is 0.0643 nats *higher*
  (1.7684 against 1.7041). Its training KL over the last 200 steps fell to
  1.4125 while its holdout KL rose, and the train-to-holdout gap widened from
  0.144 to 0.356: five times the steps on the same 12,000 positions fit the
  corpus.
- **Capacity**: C against B is 0.0027 nats lower (1.6712 against 1.6739), 0.16%
  of B's distance, for 2.8× the parameters and 1.75× the clock. That is inside
  one run's noise.
- Against the 12k-ladder-38k-pre, B is 0.0302 nats better and C 0.0329 — and C pays 1.75×
  B's clock for the 0.0027 it adds over B.
- The value head, the least-trained objective, improves in every run: 0.6543 to
  0.3126.

## For future decisions

The numbers to plan against, all on the same 2,000-position holdout with a floor
of `H(p) = 0.8809`:

- 12,000 positions, 1,200 steps: KL 1.7041.
- 12,000 positions, 6,000 steps: KL 1.7684.
- 72,000 positions, 6,000 steps: KL 1.6739.
- 72,000 positions, 3,000 steps at 2.78× parameters: KL 1.6712.

Parameters are not the binding constraint at this budget. Six times the corpus
is worth 0.0945 nats; 2.78× the parameters is worth 0.0027, 35× less, and one
seed per run cannot resolve the latter at all. Buying width before positions is
the wrong order.

Two numbers say the budget is still small: the best run is 1.67 nats from the
teacher, and B has not fitted its own corpus either — its training KL is
1.5654, 0.11 below its holdout KL. More steps on 72,000 positions are untested;
the only reason to expect less overfitting than A showed is that the corpus is
six times larger.

The next buys, in the order these measurements rank them: depth-10 volume, then
a longer run on it, then capacity at that larger sample budget.

The early sections are CPU runs; the later ones train on the Radeon 780M through
burn and Vulkan, 1.55× the CPU path (`gpu.md`). Each record's `run.txt` names the
device its row came from, and no clock is compared across the two.

## Weight interpolation

`chess-distill merge --checkpoint a --checkpoint b --weights 3 1 [--scale-to 1]`
writes the weighted interpolation of same-shape checkpoints, optionally
rescaled so each tensor keeps the length it has in one parent. On the same
holdout, floor `H(p) = 0.8809`:

| merge | KL |
|---|---|
| 12k-ladder-192k-pre alone (6,000 steps, 12k positions) | 1.7684 |
| b-data alone (6,000 steps, 72k positions) | 1.6739 |
| 12k-ladder-192k-pre : b-data = 3:1 | 1.7856 |
| 12k-ladder-192k-pre : b-data = 1:1 | 2.1293 |
| 12k-ladder-192k-pre : b-data = 1:3 | 1.7127 |
| that 1:3 merge, rescaled to b-data's lengths | 1.6961 |
| baseline : b-data = 1:3 | 1.7507 |
| that 1:3 merge, rescaled to b-data's lengths | 1.7001 |
| baseline : 12k-ladder-192k-pre : b-data = 1:1:1 | 2.3537 |
| b-data steps 5,000 and 6,000 | 1.6675 |
| b-data steps 4,000, 5,000 and 6,000 | 1.6693 |
| b-data steps 3,000 and 6,000 | 1.6849 |

Two separate findings.

- Interpolating **different runs** loses. Every cross-run merge is worse than
  its better parent, and the equal-weight merges are far worse (up to +0.55
  nats): the runs started from different weights and followed different
  gradients, so the straight line between them leaves the surface. Rescaling to
  the better parent's tensor lengths recovers part of the damage (1.7127 →
  1.6961, 1.7507 → 1.7001) and still does not beat that parent.
- Interpolating **one run's own checkpoints** gains a little. The mean of
  b-data's last two checkpoints is 0.0064 nats better than the last one alone
  (1.6675 against 1.6739), which makes it the best score measured here; adding
  older checkpoints erodes the gain (1.6693, 1.6849). This is the only
  interpolation that pays, and it costs one merge.

![the last-two average against its parent](figures/fig-claim-merge.svg)

## Position encoding

The square's identity is a fixed 2-D sinusoid table now, not a learned
per-square vector: half of `d_model` for the file over one period, half for the
rank, every dimension centered so it sums to zero across the 64 squares. Same
corpus, schedule, batch size and steps as b-data, one seed each:

| square encoding | holdout loss | holdout KL | overlap | top-1 | value |
|---|---|---|---|---|---|
| learned table, CPU | 2.5548 | 1.6739 | 0.1894 | 0.3740 | 0.3727 |
| learned table, GPU | 2.5566 | 1.6757 | 0.1874 | 0.3770 | 0.3862 |
| fixed sinusoid, GPU | 2.5091 | 1.6281 | 0.1959 | 0.3730 | 0.3731 |

The fixed encoding buys 0.046 nats of KL and 0.0065 of overlap, and removes
8,192 parameters (820,997 → 812,805). Its wall clock was 16m51s against 25m23s
for the learned GPU run; with one seed on a shared machine that difference is
not attributable to the encoding, and no speed claim is made from it.

![the fixed sinusoid against the learned position table](figures/fig-claim-encoding.svg)

## Steps

The sinusoid model continued from its own checkpoint, 6,000 then 12,000 more
steps on the same 72k corpus, each continuation a fresh cosine cycle with the
Adam moments restarted:

| steps | wall clock | parameters | holdout loss | KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|---|
| 6,000 | 16m51s | 812,805 | 2.5091 | 1.6281 | 0.1959 | 0.3730 | 0.3731 |
| 12,000 | 16m16s | 812,805 | 2.4806 | 1.5997 | 0.2096 | 0.3760 | 0.3512 |
| 24,000 | 40m36s | 812,805 | 2.4772 | 1.5963 | 0.2003 | 0.3810 | 0.7097 |
| 24,000, last two averaged | 0.02s merge, 2.38s eval | 812,805 | 2.4380 | 1.5571 | 0.2057 | 0.3810 | 0.4369 |

The 0.0284-nat first continuation, 1.07× the 0.0265 seed spread measured later,
**selected the more-steps branch**: the 24,000-step row is that branch executed.
Its own gain, 0.0034 nats, is 0.13× that spread, and it came with the value head
degrading from 0.3512 to 0.7097, which decided against a third continuation.
Steps stop paying around 12,000 on this corpus — "saturate" is the read, and at
0.13× it is not a measurement — so the next lever was positions, not more of the
same steps.

Averaging the last two checkpoints of the 24,000-step run beats both parents:
1.5571 against 1.5690 and 1.5963, which is 0.0119 below the better parent — 0.45×
the 0.0265 seed spread, so the largest interpolation gain here is not separable
from a second seed. It is still the strongest paying interpolation measured here.
For comparison, 72k-ladder-192k-pre's last-two average paid 0.0064 (1.6675 against 1.6739),
but that pair was measured before the fixed position encoding landed and its
checkpoint scores 2.1149 at the tip, so the comparison is historical.

Capacity stays deferred: 2.78× the parameters did nothing at 192,000 samples and
the corpus holds 72,000, so a width test waits for 750,000.

## Data at a fixed sample budget

Design A: 4.3× the positions, the same 192,000 samples (6,000 steps at batch 32),
the sinusoid encoding on both sides:

| corpus | epochs | holdout loss | KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|
| 72,000 positions | 2.7 | 2.5091 | 1.6281 | 0.1959 | 0.3730 | 0.3731 |
| 312,000 positions | 0.6 | 2.5368 | 1.6559 | 0.2044 | 0.3735 | 0.3733 |

**The data lever has saturated**: at a fixed sample budget 4.3× the positions did
not pay; the run landed 0.0278 nats higher, 1.05× the 0.0265 seed spread, which
is no gain and possibly a cost.

![72k against 312k positions at the same 192,000 samples](figures/fig-claim-fixed-budget.svg)

The sample count is what the larger corpus is short of, not the epoch count. On
the fixed 72k corpus more samples kept improving the holdout — 192,000 samples
(2.7 epochs) 1.6281, 384,000 (5.3) 1.5997, 768,000 (10.7) 1.5963 — while the
312k corpus at 192,000 samples (0.6 epochs) regressed to 1.6559. The 4.3×
diversity was bought with a third of the exposure.

![the 72k corpus against training samples](figures/fig-steps-72k.svg)

So the corpus pays only if the samples grow with it. Design B as the goal framed
it: 28,000 steps at batch 32 on the 312k corpus, 896,000 samples, 2.9 epochs,
about 1.6 h. A sample-matched and cheaper version compares directly with a run
that exists: 24,000 steps on the 312k corpus (768,000 samples, 2.5 epochs, about
40 min) against the 24,000-step 72k run at 1.5963. Neither is run here.

## Samples at a slower schedule

The 24,000-step model (10.7 epochs) continued for 12,000 steps with a peak lr of
1e-4 and a floor of 1e-5 instead of 3e-4 and 3e-5, warmup 500 of 12,000:

| run | samples | epochs | holdout loss | KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|---|
| 24,000 steps, 3e-4 → 3e-5 | 768,000 | 10.7 | 2.4772 | 1.5963 | 0.2003 | 0.3810 | 0.7097 |
| +12,000, 1e-4 → 1e-5 | 1,152,000 | 16.0 | 2.4484 | 1.5675 | 0.2054 | 0.3730 | 0.3094 |

**The sample axis still has room**: 0.0288 nats lower on the same 72,000
positions at 16 epochs — 1.09× the 0.0265 seed spread, so the read is that the
sample axis had room, not that it had a margin. The saturation the
step ladder showed was the schedule's, not the corpus': the parent cycle ended
at 3e-5 and stopped improving, while a slower cycle on the same data kept going.
The train side agrees. Measured the way the sections above measure it — the
mean of the `kl` column over the final 200 steps — the parent reads 1.3916 and
the continuation 1.2634, so the training KL fell too, and the holdout-to-training
gap widened from 0.205 to 0.304, short of the 0.356 gap that marked A's
overfitting. (Averaging `loss - 0.8809` instead gives 1.4074 → 1.2793, 0.016
above the `kl` column.) The 1.5608 paired with the parent elsewhere is the
capacity arm, not the 72k parent: it is exactly the `kl` column mean over steps
2801-3000 of `docs/runs/72k-d256-192k-pre/metrics.csv`. On the 72k corpus the 6,000-step
window is 1.5477.

The same 12,000 steps took 41m49s against the parent cycle's 40m36s — 0.209
against 0.203 s/step, 3% — so the slower schedule is not what cost time.

Both questions the paragraph above left open have since been measured, in the
next section.

## Repetition and distinct positions at equal samples

Two runs, one per device, executing at the same time: a fourth dose of the same
72,000 positions on the CPU path (1e-4 → 1e-5, warmup 500, 12,000 steps) and a
fresh 312,000-position run on the Radeon in the ladder's own cycle shape
(6,000 + 6,000 + 12,000 steps at 3e-4 → 3e-5, warmups 500/500/1,000), each at
batch 32:

| run | corpus | samples | epochs | holdout loss | KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|---|---|
| 24,000 steps | 72,000 | 768,000 | 10.7 | 2.4772 | 1.5963 | 0.2003 | 0.3810 | 0.7097 |
| 36,000 steps, slow | 72,000 | 1,152,000 | 16.0 | 2.4484 | 1.5675 | 0.2054 | 0.3730 | 0.3094 |
| 48,000 steps, slow | 72,000 | 1,536,000 | 21.3 | 2.4708 | 1.5899 | 0.2115 | 0.3810 | 0.2744 |
| 24,000 steps | 312,000 | 768,000 | 2.5 | 2.4277 | **1.5468** | 0.1813 | 0.3990 | 0.2637 |

**Repetition is exhausted.** The fourth dose took the holdout from 1.5675 to
1.5899, 0.0224 *higher* — 0.85× the 0.0265 seed spread, so the read is "no
longer paying", not "worse". The train side names the
mechanism: the last-200 `kl` column fell again, 1.2634 → 1.1504, while the
holdout rose, so the gap widened 0.304 → 0.440 — the model is now memorising
the corpus rather than learning the teacher.

![the fourth dose against the third](figures/fig-claim-repetition.svg)

**Distinct positions beat repetition at equal samples.** At the same 768,000
samples the 312k run reaches 1.5468, 0.0495 below the 72k run's 1.5963 (1.87×
the seed spread), and 0.0207 below the best 72k line at 1,152,000 samples
(0.78×). Its train
`kl` is *higher* than the 72k run's at the same samples — 1.4678 against 1.3916 —
while its holdout is lower, so the train-to-holdout gap falls from 0.205 to
0.079. That is the empty cell paying: 2.5 epochs over 312,000 distinct positions
fit the teacher better than 16 epochs over 72,000.

The overlap column ranks differently from KL, and the detail reading says why.
On the same holdout the 312k model is *flatter* than the 72k one — student
entropy 2.5735 against 2.2775 nats, its largest move probability 0.3022 against
0.3599 — while its top-1 is higher, 0.3990 against 0.3810. The teacher is broad:
its largest move holds 0.6074 on average and `sum q^2` is 0.5181. Overlap is
`sum p q`, so on the positions where the student's best move is the teacher's
it comes to 0.3186 for the 312k run against 0.3603 for the 72k one: the flatter
student spreads mass onto the teacher's tail, which is where its KL improves and
its overlap falls. `0.3990 × 0.3186 + 0.6010 × 0.0902 = 0.1813` reproduces the
column, and `docs/runs/312k-ladder-768k/detail.txt` holds the six means. So KL
scores coverage of the teacher's 0.8809-nat width and overlap scores the product
of two peaks, and the better-covered model is the one that loses the product.

Both runs shared the machine during the first CPU execution, and both sides lost
speed: the GPU ladder took 7,027 s for 24,000 steps, 0.293 s/step against the
0.209 s/step the device does alone, 40% slower; the repetition run took 7,514 s
for 12,000 steps, 0.626 s/step against the 0.431 s/step it took when re-run
alone, 45% slower. That repays no wall clock either: the CPU job was computed
twice for one run's result, so the concurrent window bought nothing at all.
The committed checkpoint and `eval.txt` are the solo execution's, because the
second run overwrote the first one's output directory; `run.txt` records both
clocks.

## Samples, parameters, and the bigger corpus

Four runs on the same 2,000-position holdout. The second seed is what the other
three are now read against: two fresh runs of the same 312k ladder land on
1.5468 and 1.5733, so one seed's spread is **0.0265**, not the 0.002 this file
used before. The earlier sections have been re-read in that unit; where a
verdict rested on the old scale, the sentence now says so.

**Step 1 against the 72k line at the same samples.** The same 1,152,000 samples
on the 72k corpus score 1.5675; the 312k slow cycle scores 1.5064, 0.0611 lower —
2.31× the seed spread — the same corpus effect the equal-768,000-sample
comparison showed, measured again at a larger budget.

| run | corpus | parameters | samples | epochs | loss | KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|---|---|---|
| 312k, 24,000 steps (seed 1) | 312,000 | 812,805 | 768,000 | 2.5 | 2.4277 | 1.5468 | 0.1813 | 0.3990 | 0.2637 |
| 312k, 24,000 steps (seed 2) | 312,000 | 812,805 | 768,000 | 2.5 | 2.4542 | 1.5733 | 0.1804 | 0.3900 | 0.2910 |
| 312k, 24,000 steps, `d_model` 256 | 312,000 | 2,180,613 | 768,000 | 2.5 | 2.4798 | 1.5989 | 0.1769 | 0.3705 | 0.3066 |
| 312k, 36,000 steps, slow | 312,000 | 812,805 | 1,152,000 | 3.7 | 2.3873 | 1.5064 | 0.1927 | 0.3975 | 0.2239 |
| 552k, 42,500 steps | 552,000 | 812,805 | 1,360,000 | 2.46 | 2.3782 | **1.4973** | 0.2068 | 0.3990 | 0.3127 |

**The seed spread re-scales the older claims.** Repetition's +0.0224 is 0.85×
the new spread: the fourth dose on 72k did not improve, but it is not
distinguishable from a second seed either, so "exhausted" should be read as
"no longer paying", not "worse". The 312k corpus against the 72k one at equal
samples is 0.0495, 1.87× the spread, so that verdict stands. The slow cycle's
0.0404 is 1.52×: it pays, narrowly.

![the seed pairs against their first run](figures/fig-claim-seeds.svg)

**Capacity does not pay.** `d_model` 256 gives 2,180,613 parameters, 2.68× the
812,805, on the same corpus, cycles, batch and schedule, and lands 0.0521
*above* its 128-wide twin — 1.97× the seed spread. Its detail reading is the flattest measured — `H(p)`
2.6008, peak 0.2975, against the 128-wide twin's 2.5735 and 0.3022 — which is
what a wider model that has not seen enough samples looks like at 2.5 epochs.

**The 552k corpus pays at equal epochs.** With 240,000 new depth-8 positions
(seed 5, 34m12s; `data/corpus-552k`, 552,000 records in 30 shards, 49,906,627
bytes, 533,382 distinct FENs, zero FEN overlap with either holdout) and 1,360,000
samples at 2.46 epochs, the holdout falls to 1.4973 — 0.0495 below the 312k line
at the same epoch count (1.87× the spread) and 0.0091 below the best 312k line,
which needed 3.7 epochs to get there. Its `detail.txt` reads like the 72k
model (flat, `H(p)` 2.2767, peak 0.3568), and its overlap, 0.2068, is the
highest of the five: the flatter the student, the better its KL here and the
larger its `sum p q` — the same mechanism the previous section measured.

**The gate opened.** Step 1 moved the holdout 0.0404 (1.52× the seed spread) and
step 2 moved it the wrong way by 0.0521 (1.97×), so the two levers did not both
point at parameters: the positions did, and the generation and the 552k run
followed. The clocks: 0.217 s/step (slow cycle), 0.198 (seed 2), 0.249 (the
wide model), 0.234 (552k), all run alone on the Radeon.

## The scaling ladder

Four runs on the same holdout, each gated on the previous one clearing the 0.0265
spread. The winning configuration was then re-seeded, which raises the tolerance
for the last comparison to **0.0389**.

| run | corpus | parameters | samples | epochs | KL | overlap | top-1 | value |
|---|---|---|---|---|---|---|---|---|
| 552k, 42,500 steps | 552,000 | 812,805 | 1,360,000 | 2.46 | 1.4973 | 0.2068 | 0.3990 | 0.3127 |
| 552k, +12,000 slow | 552,000 | 812,805 | 1,744,000 | 3.16 | 1.4528 | 0.2074 | 0.3985 | 0.1999 |
| 792k, 78,000 steps | 792,000 | 812,805 | 2,496,000 | 3.15 | **1.2275** | 0.2366 | 0.4290 | 0.1938 |
| 792k, 78,000 steps, seed 2 | 792,000 | 812,805 | 2,496,000 | 3.15 | 1.2664 | 0.2315 | 0.4315 | 0.1984 |
| 792k, 78,000 steps, `d_model` 256 | 792,000 | 2,180,613 | 2,496,000 | 3.15 | 1.5113 | 0.1973 | 0.3940 | 0.2296 |

![the 792k ladder's loss](figures/fig-loss-792k-ladder.svg)

**The 552k line was early-stopped.** One more slow cycle took it from 1.4973 to
1.4528, 0.0445 = 1.68× the spread, with the train `kl` column falling 1.3853 →
1.2981 as well. The gate therefore carried 3.16 epochs into the corpus phase
rather than 2.46.

**The corpus pays, and by more than the last step did.** 792,000 positions —
240,000 new ones, seed 6, 36m08s, 71,596,933 bytes, 42 shards, 764,221 distinct
FENs, zero FEN overlap with either holdout — reach 1.2275 against the 552k line
at the same epoch count (1.4528): 0.2253, which is 8.5× the 0.0265 spread used to
open the gate and 5.8× the 0.0389 the second seed later measured. One confound is
stated rather than hidden: the 552k 3.16-epoch line is a single slow continuation
(1e-4 → 1e-5), the 792k line is a six-cycle ladder (3e-4 → 3e-5), so part of the
0.2253 is schedule shape, not positions.

**Capacity still does not pay.** `d_model` 256 at the same budget gives
2,180,613 parameters and 1.5113 — 0.2838 *above* its 128-wide twin, 10.7× the
spread, and flatter still (`H(p)` 2.3740 against 2.1112). Parameters have now
lost at 192,000, 768,000 and 2,496,000 samples.

![2.78× and 2.68× parameters at three sample budgets](figures/fig-claim-capacity.svg)

**The best line survives a second seed, with a wider spread.** A fresh 792k
ladder lands on 1.2664 against 1.2275, so this configuration's spread is
**0.0389** — 1.5× the 312k figure. The corpus gain is still 5.8× that spread,
which is what makes it a result rather than a coin flip.

![holdout KL against training samples, one colour per corpus](figures/fig-scaling.svg)

![the same lines against epochs](figures/fig-scaling-epochs.svg)

Both curves leave one row of the table out: `72k-single-48k-dist8`, the
self-distilled arm whose holdout ended at 4.2641, far off this axis and not a
point on a sample curve. Its own figure is `fig-claim-distillation.svg`.

Clocks, all alone on the Radeon: 0.220 s/step (552k slow), 0.249 (792k), 0.294
(`d_model` 256), 0.249 (second seed). The 792k ladder's last 35,500 steps ran as
two cycles of 18,000 and 17,500 because a single 35,500-step cycle exceeded the
shell's four-hour window twice on this host; `run.txt` records the split.

![four ladder runs on one axes](figures/fig-loss-ladder.svg)

## The four gates

Each phase answered one question. The second seed's 0.0389 spread is the
tolerance for the 792,000-sample phases; the 48,000-sample screens use the
0.0195 measured there.

| phase | question | run | result | vs reference | verdict |
|---|---|---|---|---|---|
| A | positions or schedule? | 552k through the 792k ladder, 2,496,000 samples | 1.2882 | +0.0607 vs 1.2275 = 1.56× | positions pay, modestly: 73% of the earlier 0.2253 was schedule |
| B | had 792k converged? | one slow cycle, 2,880,000 samples | **1.1672** | −0.0603 vs 1.2275 = 1.55×, top-1 0.4290 → 0.4515, overlap 0.2366 → 0.2509 | gate: result — early-stopped; 3.64 epochs is the new best |
| C | is depth a better currency? | 240,200 depth-10 against 240,000 depth-8, 873,600 samples | 1.5377 vs 1.5468 | 0.0091 = 0.23× | not separable; teacher depth buys nothing at this budget |
| D | does the corpus pay past 792k? | 1.192M positions at 3.64 epochs, 4,338,880 samples | 1.1944 | +0.0272 vs 1.1672 = 0.70× | no gain; the corpus knee is at 792k for this ratio |

**The confound was real and is now measured.** Re-running the 552k corpus
through the winner's own six-cycle ladder turns the 0.2253 into 0.0607: most of
that gain was the fresh cycle, not the extra 240,000 positions. Positions still
pay at 1.56× the spread, so the previous section's verdict stands in direction
and shrinks in size.

![552k through the 792k ladder against 792k](figures/fig-claim-confound.svg)

**The winner had not converged.** A single slow cycle on the 792k model — the
same test that paid 1.68× at 552k — pays 1.55× here too, and both other columns
rise with it (top-1 0.4290 → 0.4515, overlap 0.2366 → 0.2509), so under the gate
it is a result rather than a hedge: 3.15 epochs was not the model's saturation,
and the best line is now **1.1672** at 3.64 epochs.

**Teacher depth is not the currency.** A 240,200-position depth-10 corpus
(three seed-9/10/11 generations; `corpus.txt` records all three) and a
240,000-position depth-8 corpus, trained on the same 873,600 samples, land 0.0091
apart — a quarter of a seed. Whatever limits this model, it is not the teacher's
search depth at this budget.

![depth 10 against depth 8 at a fixed budget](figures/fig-claim-depth.svg)

**The corpus has passed its knee.** 1,192,000 positions at the same 3.64 epochs
and 1.51× the samples (4,338,880 against B's 2,880,000) land 0.0272 *above* the
792k line — inside the spread, but on the wrong side. Corpus growth bought
nothing between 792,000 and 1,192,000 positions.

![1,192,000 positions against 792,000](figures/fig-claim-knee.svg)

Clocks: 0.274 s/step (phase A), 0.229 (B), 0.183 and 0.182 (the two depth arms),
0.234 (D). Phase D's last two cycles were re-cut into four shorter ones after
one exceeded the shell window; `run.txt` records it and the sample count is
unaffected unless noted.

## One-ply facts, one-ply lookahead, and the recipe

Three questions were put to the same 48,000-sample budget (1,500 steps at batch
32 on `corpus-72k`), one change at a time.

### The encoding: eight one-ply planes

| arm | planes | KL | overlap | top-1 | value |
|---|---|---|---|---|---|
| `72k-single-48k-p26` | 26 | 1.6765 | 0.1876 | 0.3695 | 0.6949 |
| `72k-single-48k-p34` | 34 | **1.4537** | 0.2198 | 0.4070 | 0.1472 |

Planes 26–33 hold squares attacked by each side and by each side's pawns, the
side-to-move's mobility per square, its attacked pieces, the opponent's, and the
material balance — one ply of facts, read off the position once. 0.2228 nats,
11.4× the spread, and the value head moves most, which is what material and attack
maps should do. Nothing here searches: the planes are in the input.

![26 planes against 34 at 48,000 samples](figures/fig-claim-facts.svg)

### The lookahead: which candidates, and how deep

| arm | candidates × plies | KL | overlap | top-1 |
|---|---|---|---|---|
| `72k-single-48k` | none | 1.4716 | 0.2184 | 0.4100 |
| `72k-single-48k-la8` | top eight × 1 | 1.5065 | 0.2348 | 0.4475 |
| `72k-single-48k-la64` | every legal move × 1 | **1.2619** | 0.2580 | 0.4610 |
| `72k-single-48k-la8p2` | top eight × 2 | 1.4775 | 0.2407 | 0.4555 |

Widening the candidate set is what pays. The top-eight rule can only re-rank the
prior it was given and lands 0.0349 *above* no lookahead; every legal move lands
0.2097 *below* it, 10.8× the spread, for the same 64 children per position. A
second ply over eight candidates is +0.0059, three tenths of a spread.

Two further measurements decide what that means. Scored against a depth-1
teacher on the same 2,000 positions (`holdout-d1/`), the top-eight penalty
vanishes (+0.0011 against +0.0349) while its top-1 and overlap advantages survive
both teachers: the penalty is disagreement with *search*, not with chess. And
scored with the lookahead key removed, the 64-candidate weights return 1.5976 —
worse than the arm that never had one (1.4716). The weights did not absorb the
lookahead; they learned to rely on it. The arm is a better searcher, not a better
net, and a single-pass engine cannot ship it as it stands.

![breadth against depth, and the search removed](figures/fig-claim-lookahead.svg)

### The recipe: batch and decay

| run | batch / decay / cycles | samples | KL |
|---|---|---|---|
| `792k-slow-2880k` | 32 / 0.01 / six cycles and a slow tail | 2,880,000 | **1.1672** |
| `792k-single-2880k-recipe` | 128 / 0 / one 22,500-step cycle | 2,880,000 | 1.3664 |

Same corpus and same samples, +0.1992 — 5.1× the spread. Batch size and weight
decay are not the lever; what separates the two runs is the cycle structure, which
is exactly the best line's advantage.

![batch 128 and no weight decay against the best line](figures/fig-claim-recipe.svg)

### After the ladder

The lever that still pays is the encoding, and it is free at inference; the
lookahead pays only if the search runs, and it then costs about nine steps'
encoder work per move. The 48,000-sample screens put the later questions on
record against the measured **0.0195** spread — four draws on one path, 1.4635,
1.4652, 1.4776 and 1.4830 (`gates.md`):

- **Attention does not separate.** The pair-bias arm is 1.4744 (+0.0109, 0.56×) and
  the tied loop 1.4887 (+0.0252, 1.29×) against the plain control's 1.4635 /
  0.4170 / 0.2163; the loop is worse than the spread, in the direction of a loss.

  ![pair bias and tied loop against the plain control](figures/fig-claim-attention.svg)

- **Cycle shape does not pay.** Six shorter cycles land +0.0076 and three
  +0.0302 above the one-cycle arm, 0.39× and 1.6×.

  ![six and three shorter cycles](figures/fig-claim-cycles.svg)

- **Symmetry augmentation costs accuracy.** Mirrored batches land +0.0636,
  3.3×, and top-1 (−0.0150) and overlap (−0.0301) fall with them; the value
  head pays most, 0.1694 → 0.5202, which is what flipping half the batch's
  value sign does when the head has 0.33 epochs to absorb it.

  ![mirrored batches at 48,000 samples](figures/fig-claim-symmetry.svg)

- **Detached search distillation diverges.** The self-distilled target ends at
  4.2641, +2.7925: it fits its own search (target KL 0.0745) and drifts from the
  teacher, because a target built from the moving weights has no teacher anchor
  and the 4× value term dominates the prior it started from.

  ![the self-distilled target](figures/fig-claim-distillation.svg)

- **Material alone does nothing; the attack maps carry the encoding.** The
  material-only arm is 1.6725, inside the 26-plane parent's spread; the
  attack/threat/mobility maps reach 1.4651 and match all 34 planes within 0.0114.

  ![material only against the attack maps](figures/fig-claim-split.svg)

- **Two one-ply groups clear the gate: `discovered` and `see`.** `discovered`
  is the larger (1.4011, 3.2× the spread, top-1 +0.0100, overlap +0.0090); `see`
  follows at 1.4423 with all three columns up. `checks` does not: its KL falls
  2.8 spreads (1.4094) but top-1 falls 0.0015 with it, which is the trade the
  gate exists to refuse - the KL is bought by flattening the peak toward the
  teacher's tail. The five groups, against the plain control's 1.4635 / 0.4170 /
  0.2163:

  | group | planes | KL | top-1 | overlap | ΔKL | × spread |
  |---|---|---|---|---|---|---|
  | `checks` | 36 | 1.4094 | 0.4155 | 0.2242 | −0.0541 | 2.8× |
  | `see` | 35 | 1.4423 | 0.4260 | 0.2236 | −0.0212 | 1.09× |
  | `king` | 36 | 1.4662 | 0.4145 | 0.2214 | +0.0027 | 0.14× |
  | `rays` | 42 | 1.4827 | 0.4070 | 0.2235 | +0.0192 | 0.99× |
  | `pins` | 35 | 1.4921 | 0.4085 | 0.2156 | +0.0286 | 1.47× |

  ![the five one-ply plane groups](figures/fig-claim-groups.svg)

- **The residual is not a global temperature.** On `792k-slow-2880k` the sweep
  bottoms out at the model's own scale, 1.1672 at tau 1.0, and every other value
  in 0.5–2.0 is worse (1.1928 at 0.85, 1.4304 at 2.0; `diagnostics.md`).

  ![holdout KL against tau](figures/fig-temperature.svg)

- **The quartiles want opposite temperatures.** On the same checkpoint,
  sharpening wins the sharpest quartile and flattening wins the flattest, and
  each costs the other three.

  ![holdout KL against teacher entropy at tau 0.7, 1.0 and 1.5](figures/fig-buckets.svg)

- **`checks` gains where the teacher is decided.** Its gain is −0.1087 in the
  sharpest quartile and +0.0024 in the flattest.

  ![control and checks against teacher entropy](figures/fig-checks-buckets.svg)

The 34-plane run at 792,000 positions landed after the screens — not the
batch-128 recipe, which is 1.3664 and 5.1 spreads worse — and it is the one arm
in this record whose lever was still paying at the top of the budget curve.
`792k-slow-2880k-p34` runs the best line's own ladder-then-slow-tail schedule,
2,880,000 samples, no lookahead, and reaches **1.0252** against the 26-plane
line's 1.1672: −0.1420, 3.65× the 0.0389 spread, with top-1 0.4515 → 0.4955 and
overlap 0.2509 → 0.2789 both rising. Under the gate that is a result, not a
hedge, and it is free at inference: eight more planes, nothing added to the
search.

`full-792k-see` adds the `see` group to those planes — 35 in all — and runs the
same schedule: **0.9928**, top-1 0.4980, overlap 0.2885, second only to the
composed encoding below. It is −0.0324 against the 34-plane line, 0.83× the spread, so the
gate records it inside the spread: all three columns move the right way, and KL
is too small at this budget to separate from a seed. `full-792k-discovered`
(37 planes) is 0.9969 with the same three columns up, and `full-792k-checks`
(36 planes) is 0.9996. The `see` group separates at 48,000 samples (0.0212, 1.09×
the spread) and the `discovered` one by more (0.0624, 3.2×); neither separates at
2,880,000, which is what a small effect does as the budget closes the gap.

![the exploit run's training loss, seven cycles](figures/fig-loss-exploit.svg)

![the 34-plane encoding against the 26-plane line at the top of the budget](figures/fig-claim-exploit.svg) Details: `plane-groups.md`, `attention-arms.md`, `diagnostics.md`,
`gates.md`.

The gate is not a strength measure, and the record no longer leaves that to
inference. `strength-compare/` runs 200 games each at Stockfish skill 0, 20 ms a
move, on the cpu device: `full-792k-see` (0.9928) scored 0.300 and the 34-plane
`792k-slow-2880k-p34` (1.0252) 0.207, a 0.093 gap at about 2.2 standard errors in
favour of the lower-KL arm. The direction agrees with the gate; the size is not
established, and an earlier arm scored 0.120 against the same opponent (`strength/`).
So a gate result here is still a statement about the three measured columns, and
the match is the separate reading that says whether they moved play.

## The levers, ranked

The best line is 0.8804, with `loss 1.7613` against the floor `H(p) = 0.8809`.
The levers below are in the order they paid, each read against the spread at its
own budget:

| lever | arm | KL | reference | ΔKL | × spread | gate |
|---|---|---|---|---|---|---|
| corpus, 552k → 792k positions at equal epochs | `792k-ladder-2496k` | 1.2275 | 1.4528 | −0.2253 | 5.8× | result |
| the eight one-ply planes, at 48,000 samples | `72k-single-48k-p34` | 1.4537 | 1.6765 | −0.2228 | 11.4× | result |
| the same planes at the top of the curve | `792k-slow-2880k-p34` | 1.0252 | 1.1672 | −0.1420 | 3.65× | result |
| a slow tail on the ladder | `792k-slow-2880k` | 1.1672 | 1.2275 | −0.0603 | 1.55× | result |
| the four groups composed, at the top of the curve | `full-792k-composed` | 0.9660 | 1.0252 | −0.0592 | 1.52× | result |
| more samples on one corpus | `72k-slow-1152k` | 1.5675 | 1.5963 | −0.0288 | 1.09× | inside the spread |
| the `checks` group at that budget | `full-792k-checks` | 0.9996 | 1.0252 | −0.0256 | 0.66× | inside the spread |

The corpus is the largest single buy and the encoding is the cheapest: forty
planes in all - the eight one-ply facts and then the four groups composed - in the
input, nothing searched, and each step of it a gate result at the top of the
curve (0.1420 for the facts, 0.0592 for the groups). Everything else measured here costs more
than it returns, or returns nothing. The wider model loses at every budget it was tried: 768,000 samples 0.0521 above
its 128-wide twin, 2,496,000 samples 0.2838 above, and at 6,080,000 samples on the
composed encoding it is +0.0002 - flat on KL - with top-1 up 0.0090, which is the
closest it has come and still not a KL win. The batch-128
recipe with no weight decay lands 0.1992 worse than the cycle structure it was
meant to improve on. Restarts at 48,000 samples are inside the spread at six
(+0.0076) and a loss at three (+0.0302, 1.6×). Mirrored batches cost 0.0636 with
both other columns falling, self-distillation on the model's own search drifts
to 4.2641, and planes of material alone are 0.2188 worse than the 34-plane
encoding they were meant to explain. Neither the teacher's depth (0.23×) nor
more corpus past 792,000 positions (0.70×) separates from a seed.

One further lever pays and cannot ship. The 64-candidate one-ply search reaches 1.2619
through breadth, 10.8× the spread, but the same weights with the search removed
score 1.5976: the policy learned to rely on a rescoring step, so the gain
belongs to the searcher and a single forward pass does not carry it.

## The label's own noise

The corpus is mostly depth 8 and the holdout is depth 10, so a student can be
right about chess and still disagree with the teacher it is scored against. On
the same 2,000 positions the two teachers are **0.4014** nats apart (0.3795 the
other way, `noise-floor/gap.txt`), they name the same best move on 0.6898 of the
positions, and each puts about 10% of its mass on a move the other does not
report at MultiPV 4.

That floor is where most of the best line's remaining distance sits. Scored
against the depth-8 teacher instead of depth 10, its KL *rises*, 1.1672 →
1.1902 — 0.0230, 0.6× the 0.0389 spread (`holdout-teacher-scored/`). It is
nearer to neither teacher than the teachers are to each other, so which labels
it is scored on barely moves the number: the label-depth mismatch is not what
limits the student, and 0.77 nats of its 1.1672 is its own.

## Files

Each trained run's `docs/runs/<name>/` holds the configs (`train.toml`, or
`cycle<i>.toml` and `model.toml`), `eval.txt` (the `eval` line, reproducible byte
for byte) and `run.txt` (the command, the device, the shell's wall clock and the
parameter count). `metrics.csv` (one row per step) sits beside them where the run
kept it in this checkout; the runs trained from the default workspace keep it
under `checkpoints/<name>/metrics.csv` instead. `72k-ladder-768k-avg/` trains
nothing, so it holds `eval.txt`,
`parents.txt` with both parents' lines, and `run.txt` for the merge.
`abandoned.md` keeps the last numbers of runs whose checkpoints could not be
salvaged, so nothing was deleted without a trace. `NAMING.md` gives the naming
scheme for both trees — `corpus-<positions>` and
`vol-<depth>-<positions>-s<seed>` under `data/`, `<corpus>-<protocol>-<samples>`
under `docs/runs/` and `checkpoints/` — together with the table that maps the
pre-rename directories onto it.

Everything a reader may want to look at rather than read is in `figures/`; each
figure sits next to the statement it proves, and the section below regenerates
them from the tracked tables.

## Reproduce

```sh
# holdout: 2,000 positions the corpora do not contain
chess-distill generate --out data/holdout-d10-2k --positions 2000 --depth 10 \
    --multipv 4 --max-plies 100 --skip-plies 8 --seed 2 --records-per-shard 2000

# volume corpus: 60,000 positions at depth 8
chess-distill generate --out data/vol-d8-60k-s3 --positions 60000 --depth 8 \
    --multipv 4 --max-plies 100 --seed 3 --records-per-shard 20000

# corpus72k: the 12,000 depth-10 shards plus the 60,000 depth-8 ones
for f in data/vol-d10-12k-s1/*.cdst; do cp "$f" "data/corpus-72k/base-$(basename "$f")"; done
for f in data/vol-d8-60k-s3/*.cdst;  do cp "$f" "data/corpus-72k/volume-$(basename "$f")"; done

# design A corpus: 240,000 more depth-8 positions, seed 4 (35m28s, 21,700,201 bytes)
chess-distill generate --out data/vol-d8-240k-s4 --positions 240000 --depth 8 \
    --multipv 4 --max-plies 100 --seed 4 --records-per-shard 20000

# corpus312k: the 12,000 depth-10 shards plus 300,000 depth-8 ones (18 shards, 28,209,451 bytes)
for f in data/vol-d10-12k-s1/*.cdst; do cp "$f" "data/corpus-312k/base-$(basename "$f")"; done
for f in data/vol-d8-60k-s3/*.cdst;   do cp "$f" "data/corpus-312k/volume-$(basename "$f")"; done
for f in data/vol-d8-240k-s4/*.cdst;  do cp "$f" "data/corpus-312k/volume4-$(basename "$f")"; done

# the three runs, then the scores
chess-distill train --data data --model-config configs/model/default.toml \
    --train-config docs/runs/12k-ladder-192k-pre/train.toml --out checkpoints/12k-ladder-192k-pre
chess-distill train --data data/corpus-72k --model-config configs/model/default.toml \
    --train-config docs/runs/72k-ladder-192k-pre/train.toml --out checkpoints/72k-ladder-192k-pre
chess-distill train --data data/corpus-72k --model-config configs/model/wide.toml \
    --train-config docs/runs/72k-d256-192k-pre/train.toml --out checkpoints/72k-d256-192k-pre
chess-distill eval --data data/holdout-d10-2k --checkpoint checkpoints/72k-ladder-192k-pre/final

# figures: one run's history, the ladder comparison, the exploit's seven cycles,
# and the scaling curve
chess-distill plot --run docs/runs/792k-ladder-2496k \
    --out docs/runs/figures/fig-loss-792k-ladder.svg
chess-distill plot --run docs/runs/full-792k-checks \
    --out docs/runs/figures/fig-loss-exploit.svg
chess-distill plot --run docs/runs/552k-slow-1744k --run docs/runs/792k-ladder-2496k \
    --run docs/runs/792k-d256-2496k --run docs/runs/792k-ladder-2496k-seed2 \
    --out docs/runs/figures/fig-loss-ladder.svg
chess-distill plot --run docs/runs/12k-ladder-38k-pre --run docs/runs/12k-ladder-192k-pre \
    --run docs/runs/72k-ladder-192k-pre --run docs/runs/72k-d256-192k-pre \
    --out docs/runs/figures/fig-loss-early.svg

# the scaling figures, straight from the measured table; the one divergent arm
# is named out of the curves and keeps its own figure
chess-distill plot --scaling docs/runs/ladder.csv --exclude 72k-single-48k-dist8 \
    --out docs/runs/figures/fig-scaling.svg
chess-distill plot --scaling docs/runs/ladder.csv --exclude 72k-single-48k-dist8 \
    --x epochs --out docs/runs/figures/fig-scaling-epochs.svg
chess-distill plot --scaling docs/runs/ladder.csv --exclude 72k-single-48k-dist8 \
    --corpus 72000 --out docs/runs/figures/fig-steps-72k.svg

# one claim figure per row group of claims.csv
for claim in capacity depth encoding merge fixed-budget confound repetition \
    seeds knee facts split lookahead cycles symmetry distillation recipe \
    attention groups exploit; do
    chess-distill plot --compare docs/runs/claims.csv --figure "$claim" \
        --out "docs/runs/figures/fig-claim-$claim.svg"
done

# the teacher gap: how far apart two label sets are on the same positions
chess-distill teacher-gap --a data/holdout-d10-2k --b data/holdout-d8-same

# the two readings whose x is not a sample count
chess-distill plot --curve docs/runs/diagnostics-temperature.csv \
    --xlabel tau --ylabel 'holdout kl' \
    --title 'the logit scale bottoms out at 1.0' \
    --out docs/runs/figures/fig-temperature.svg
chess-distill plot --curve docs/runs/diagnostics-buckets.csv \
    --xlabel 'teacher entropy' --ylabel 'holdout kl' \
    --title 'where the residual sits, by teacher entropy' \
    --out docs/runs/figures/fig-buckets.svg
chess-distill plot --curve docs/runs/checks-buckets.csv \
    --xlabel 'teacher entropy' --ylabel 'holdout kl' \
    --title 'checks gains where the teacher is decided' \
    --out docs/runs/figures/fig-checks-buckets.svg
```

## What this does not settle

- One seed per 48,000-sample arm; the 0.0195 spread is four plain draws, so it is
  a lower bound on the spread, not a variance estimate.
- The 72,000-position corpus mixes two teacher depths: 12,000 targets at depth 10
  and 60,000 at depth 8, so "data" here also weakens the teacher for 83% of the
  records.
- The three columns rank runs by agreement with the teacher's distribution, so a
  gate result means the measurements moved.
- Two arms are gate results and both are carried to the top budget: `discovered`
  (1.4011, all three columns up, 3.2× the spread) and `see` (1.4423, all three
  columns up, 1.09×). `checks` moves KL further than either (2.8×) but the gate
  records it as bought by hedging, and it was carried anyway to see whether that
  reading survives the budget.
- `discovered` is the third plane of that group — the pieces whose departure
  uncovers a check — and it is the strongest screen measured here: 1.4011, top-1
  +0.0100, overlap +0.0090, 3.2× the spread, all three columns up.
- `src/board` is outside this record's arm work and its changes did not come from
  it: `mv::mirror_index` and `position::mirror180` arrived with the symmetry
  feature that was merged from the encoding workspace
  (`20d2fd3 model, train: a plane mask, self-distilled targets, and
  symmetry-mirrored batches`). Every plane group in this record touches
  `src/encode` only.
- The 34-plane encoding is measured once at the top of the curve, on the best
  line's own schedule. Its size at other budgets rests on the 48,000-sample
  screens, one seed each.
- Both top-budget capacity arms carry verdicts in `gates.md`: the tied second
  pass (`full-792k-loop`, 1.0493) and `d_model` 192 with five layers and twelve
  heads (`full-792k-wide`, 1.0363) are each inside the spread against the
  34-plane line (1.0252), on all three columns and on the wrong side of each.
