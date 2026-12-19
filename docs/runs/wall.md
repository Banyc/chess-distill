# Where the encoding plateau is, and what was tried against it

The composed encoding reached 0.9660 at 792k × 2.88M. Everything below was an
attempt to go lower; the record of each is a gate row, and the summary is that
the input and the model are walled at this budget.

## Training longer

`checkpoints/descent-composed/c1`: the composed best line resumed for 12,000 more
steps at lr 1e-4 → 1e-5, saving every 2,000.

| step | kl |
|---|---|
| 2,000 | 0.9601 |
| 4,000 | 0.9645 |
| 6,000 | 0.9609 |
| 8,000 | 0.9654 |
| 10,000 | 0.9539 |
| 12,000 | 0.9616 |

The final is 0.0044 better than the start, 0.11× the 0.0389 spread, and the
saves oscillate by ±0.005 around it: that is the noise floor of a single seed,
not a trend. Training longer is exhausted.

## Four more input planes, at 48,000 samples

Each is the facts encoding plus one plane, read against `72k-single-48k-plain`
(1.4635) and the 0.0195 spread.

| arm | kl | Δ | ×spread | verdict |
|---|---|---|---|---|
| `72k-single-48k-hanging` | 1.4901 | +0.0266 | 1.36× | not a result |
| `72k-single-48k-safe` | 1.4708 | +0.0073 | 0.37× | inside |
| `72k-single-48k-rookfile` | 1.4761 | +0.0126 | 0.65× | inside |
| `72k-single-48k-passed` | 1.4738 | +0.0103 | 0.53× | inside |

Loose pieces, safe mobility, rook files and passed pawns add nothing: the one-ply
facts already carry the information a four-layer net can use at this budget.

## Three model changes, screened against the composed arm

| arm | kl | Δ vs 1.3798 | ×spread | verdict |
|---|---|---|---|---|
| `72k-single-48k-composedmob` | 1.3808 | +0.0010 | 0.05× | inside |
| `72k-single-48k-composed-6l` | 1.3758 | −0.0040 | 0.21× | inside |
| `72k-single-48k-composed-dff1024` | 1.3752 | −0.0046 | 0.24× | inside |

Per-role mobility, a six-layer stack and a twice-wide feed-forward are each
inside the spread. The 48,000-sample screen cannot resolve capacity — the model
sees 0.67 epochs — and the two capacity arms that did reach the full budget
before (`full-792k-wide` 1.0363, `full-792k-loop` 1.0493) both lost, so neither
of these is a candidate worth 5.5 h.

## What is left

The remaining distance is the `KL` itself: 0.9616 nats on a holdout whose
teacher entropy is `H(p) = 0.8809`, so `loss = 0.8809 + 0.9616 = 1.8425`. `H(p)`
floors `loss`, not `KL`; `KL` floors at 0, and 0.9616 is how far from that this
student is. It is better on the depth-10 holdout (0.9616) than on the depth-8
one (0.9885) while its corpus is mostly depth 8, so the labels are the next axis
rather than the architecture: a corpus of the same positions labelled deeper,
and the same positions with more of them. `full-1192k-composed` — the composed
encoding on the 1.19M-position corpus at the same 2.88M samples — was the first
of those; it was stopped at cycle 3 (see below).

## Labels: depth 8 against depth 10, same positions

`docs/runs/labels-d8-vs-d10/`: 100,000 positions from one walk, labelled at depth
8 and at depth 10, trained with the composed encoding for 600,000 samples each,
scored on `holdout-d10-2k`.

| labels | kl | top-1 | overlap |
|---|---|---|---|
| depth 8 | **1.2135** | 0.4530 | 0.2496 |
| depth 10 | 1.2380 | 0.4545 | 0.2664 |

The deeper teacher is 0.0245 worse on KL, better on overlap: the peak-for-tail
trade. And the two teachers are only 0.42-0.48 nats apart on the same positions,
so a student that fitted its labels exactly would still be 0.42 from the scoring
teacher while these arms are at 1.21 — the fitting error is more than twice the
label ceiling. Relabelling is not the lever.

## More distinct positions at fixed samples

`full-1192k-composed` ran the composed encoding on the 1.19M-position corpus for
the same 2.88M samples (2.4 epochs). Its first two cycles were 1.3129 and 1.2641
against the 792k corpus's 1.2968 and 1.2568 at the same steps: worse at every
matched point, which repeats the 26-plane finding that the corpus knee is at
792,000 positions at this sample budget. The run was stopped at cycle 3.

## Search in the loop

`72k-single-48k-composed-la64` (the composed encoding with lookahead = 64, one
ply) scored 1.1434 at 48,000 samples against the composed arm's 1.3798: −0.2364
= 12.1× the spread, top-1 +0.0400, overlap +0.0459. The largest single move
measured here after the 34-plane encoding.

At the top budget it repeats and grows. The quarter-recipe arm `full-792k-composed-la64`,
24,000 steps (768,000 samples, 0.97 epochs) at 5× the per-step cost, landed 0.9554
against the composed line's 0.9660: −0.0106 = 0.27× the spread, overlap −0.0049,
value head traded away. Carried to the full 90,000 steps = 2,880,000 samples,
`full-792k-composed-la64-full` landed **0.8804**, top-1 0.5540, overlap 0.3193:
−0.0856 = 2.2× the spread with both agreement columns rising — a gate result and
the best line here. It costs about 1.6 s/step over the run (1.01 s/step fresh
alone) against 0.34 s/step for the wide shape without search, so roughly 5×, and
its value head is weaker (0.1062 against 0.0823). Search in the loop is the one
lever that beats the encoding at the top budget.

## Capacity with more samples

`full-792k-composed-wide` (d_model 192, 5 layers, 12 heads on 40 planes,
2,194,261 parameters) reached 190,000 steps = 6,080,000 samples (7.68 epochs) and scored 0.9662, top-1
0.5245, overlap 0.3003. The root link ran alone (its last metric write is 12-17
02:15:25, before the tail's first save at 03:20); from 12-17 10:01, when tail2
started, links overlapped until 12-18 04:40 - 18 h 39 m of contention - so no link
from tail2 onward has an alone clock and none is compared. The span from the root's
first save to chunk4's last is 39 h 12 m, of which the four chunks are 9 h 04 m. Against the composed
baseline that is +0.0002 - flat - with top-1 +0.0090 and overlap +0.0034; against
the best seed (0.9506) it is +0.0156 worse. Its own curve is the clearest reading:
0.9600 at 120,000 steps and 0.9662 at 190,000, so the last 70,000 steps (2.24M
samples) moved the KL not at all. Capacity has still not beaten the composed line
at any budget tried; its best top-1 is 0.5310 at the 120,000-step save, 0.5245 by
190,000, so the last 70,000 steps cost top-1 as well as buying no KL; the lookahead
arm holds the best top-1 of all at 0.5325.

The run also exposed a throughput leak: resident memory grew about 8 MB/min and
step time went from 0.38 s to 1.66 s by step 57,000, so it took nine processes -
restarting from the last save each time - to reach 190,000 steps, past the 180,000 the goal asked for. That is recorded in the arm's run.txt with the curve.

## Three seeds at 40 planes

`full-792k-composed` 0.9660, `-seed2` 0.9531, `-seed3` 0.9506: a range of 0.0154,
narrower than the 0.0389 the gate uses; the wide arm run alone at 5.76M samples then
came in at 0.9441, and the lookahead arm at the full recipe then took the best
line at 0.8804 (both below);
all three are inside each other's spread, and the composed arm's result over the
34-plane line (−0.0592, 1.52×) is larger than the seed range.

## The wide arm run alone

`full-792k-composed-wide-ladder`: the same wide configuration and the same ladder
schedule, run with one process at a time (each cycle started only after the
previous exited), scored 0.9644, top-1 0.5275, overlap 0.2946 at 2,880,000
samples, in 38,528 s = 0.43 s/step. Against the composed baseline that is −0.0016
= 0.04× the spread — inside it — and it repeats the contended chain's finding
(0.9662 at 190,000 steps): capacity buys top-1 and no KL. `docs/runs/clock-alone/`
and `full-792k-composed-wide-clean/` hold the two alone measurements: the
uncontended cost of the configuration (0.34 s/step for the wide shape, 1.01 s/step
with the lookahead) and an 18-chunk alone chain to 180,000 steps (1.1070, whose
schedule is a sawtooth and therefore not comparable).

## The wide arm run alone, at the full 180,000 steps

`full-792k-composed-wide-ladder` is the same wide configuration and the same
ladder schedule run twice, one process at a time (74,210 s for 180,000 steps =
0.41 s/step, every cycle's wall in its run.txt): 0.9441, top-1 0.5230, overlap
0.3061 at 5,760,000 samples. It is −0.0219 = 0.56× the spread below the composed
baseline (inside the spread), −0.0065 below the best seed, and it is the lowest
holdout KL measured here. So capacity at 2× the samples does buy a little KL when
it is given the same schedule and no contention — the contended chain at 190,000
steps showed +0.0002, and the clean repeat at 180,000 shows −0.0219 — and the
whole is still inside one spread.
