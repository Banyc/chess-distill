# The gate

Every verdict in this directory is read through one rule, because holdout KL
alone can be bought: a student that spreads its mass over more moves covers the
teacher's tail and lowers KL while getting the teacher's best move right less
often. That divergence is measured here (`312k-ladder-768k` against its flatter
twin), so KL is not allowed to decide on its own.

## The rule

An arm is a **result** only if all three hold against its reference, measured in
the same `eval` run:

1. holdout KL falls by **more than the spread**;
2. top-1 does not fall;
3. overlap does not fall.

Otherwise it is recorded as one of:

| outcome | condition |
|---|---|
| `inside the spread` | the KL difference is within the spread, whatever the other columns say |
| `not a result` | KL rises by more than the spread |
| `bought by hedging` | KL falls by more than the spread but top-1 or overlap falls |

## The spread

| budget | spread | where it comes from |
|---|---|---|
| 312,000 positions | 0.0265 | `312k-ladder-768k` against `-seed2` |
| 792,000 positions | **0.0389** | `792k-ladder-2496k` against `-seed2`; at 40 planes the three `full-792k-composed` seeds give 0.9660, 0.9531 and 0.9506, a range of 0.0154 |
| 48,000 samples | **0.0195** | four `plain` runs on one path: `72k-single-48k-plain` 1.4635 and `72k-single-48k-seed{1,2,3}` 1.4652, 1.4776, 1.4830. Four draws make the range a lower bound on the spread |

The gate uses the spread measured at the budget the arm ran at — **0.0195** at
48,000 samples, **0.0389** at 792,000 positions and any sample count past the
48,000 screen, including the lookahead arm's 768,000 — and nothing else: a fall past that
number with both other columns flat or up is a result, a fall past it with
either falling is `bought by hedging`, a rise past it is `not a result`, and
anything else is `inside the spread`. Four draws at 48,000 keep 0.0195 a lower
bound, which makes the gate strict there, not lenient.

## The arms, read through the gate

ΔKL is **signed so that positive means worse** than the reference. Ten columns,
one row per measured comparison: five rows are references and carry no verdict
(`72k-single-48k-p34`, `72k-single-48k`, `72k-single-48k-plain`,
`792k-ladder-2496k`, `792k-slow-2880k`), and two arms appear twice because they
are measured against two different references — `792k-slow-2880k` once as the
best line's own comparison and once as the exploit run's reference. Every reference a verdict uses is one of these rows,
so the table holds the numbers every verdict is computed from.

| arm | KL | top-1 | overlap | reference | ΔKL | × spread | Δ top-1 | Δ overlap | gate verdict |
|---|---|---|---|---|---|---|---|---|---|
| `72k-single-48k-p26` | 1.6765 | 0.3695 | 0.1876 | `72k-single-48k-p34` | +0.2228 | 11.4× | −0.0375 | −0.0322 | **gate: not a result** — the encoding replaced it: 11.4× worse than the 34-plane arm, both other columns falling |
| `72k-single-48k-p34` | 1.4537 | 0.4070 | 0.2198 | — | — | — | — | — | reference: the 34-plane encoding |
| `72k-single-48k` | 1.4716 | 0.4100 | 0.2184 | — | — | — | — | — | reference: no lookahead, 34 planes |
| `72k-single-48k-plain` | 1.4635 | 0.4170 | 0.2163 | — | — | — | — | — | reference: the `--model plain` control |
| `72k-single-48k-la8` | 1.5065 | 0.4475 | 0.2348 | `72k-single-48k` | +0.0349 | 1.8× | +0.0375 | +0.0164 | **gate: not a result** — KL rises |
| `72k-single-48k-la64` | 1.2619 | 0.4610 | 0.2580 | `72k-single-48k` | −0.2097 | 10.8× | +0.0510 | +0.0396 | **gate: result** — breadth pays, and it is search |
| `72k-single-48k-la8p2` | 1.4775 | 0.4555 | 0.2407 | `72k-single-48k` | +0.0059 | 0.30× | +0.0455 | +0.0223 | **gate: inside the spread** |
| `72k-single-48k-la64-plain` | 1.5976 | 0.3905 | 0.1514 | `72k-single-48k` | +0.1260 | 6.5× | −0.0195 | −0.0670 | **gate: not a result** — removing the search costs more than never having it |
| `792k-slow-2880k-p34` | 1.0252 | 0.4955 | 0.2789 | `792k-slow-2880k` | −0.1420 | 3.65× | +0.0440 | +0.0280 | **gate: result** — the eight planes pay at the top of the curve |
| `72k-single-48k-pins` | 1.4921 | 0.4085 | 0.2156 | `72k-single-48k-plain` | +0.0286 | 1.47× | −0.0085 | −0.0007 | **gate: not a result** — KL rises |
| `72k-single-48k-checks` | 1.4094 | 0.4155 | 0.2242 | `72k-single-48k-plain` | −0.0541 | 2.8× | −0.0015 | +0.0079 | **gate: bought by hedging, not a result** — KL falls 2.8× and top-1 falls with it |
| `72k-single-48k-see` | 1.4423 | 0.4260 | 0.2236 | `72k-single-48k-plain` | −0.0212 | 1.09× | +0.0090 | +0.0073 | **gate: result** — all three clear |
| `72k-single-48k-king` | 1.4662 | 0.4145 | 0.2214 | `72k-single-48k-plain` | +0.0027 | 0.14× | −0.0025 | +0.0051 | **gate: inside the spread** |
| `72k-single-48k-rays` | 1.4827 | 0.4070 | 0.2235 | `72k-single-48k-plain` | +0.0192 | 0.99× | −0.0100 | +0.0072 | **gate: inside the spread** |
| `72k-single-48k-dist8` | 4.2641 | 0.2915 | 0.1949 | `72k-single-48k` | +2.7925 | 143× | −0.1185 | −0.0235 | **gate: not a result** — it distils its own search and drifts from the teacher |
| `72k-single-48k-sym` | 1.5352 | 0.3950 | 0.1883 | `72k-single-48k` | +0.0636 | 3.3× | −0.0150 | −0.0301 | **gate: not a result** — augmentation costs accuracy at 0.67 epochs |
| `72k-single-48k-p26m` | 1.6725 | 0.3705 | 0.1879 | `72k-single-48k-p26` | −0.0040 | 0.21× | +0.0010 | +0.0003 | **gate: inside the spread** — material does nothing for the policy |
| `72k-single-48k-p26m` | 1.6725 | 0.3705 | 0.1879 | `72k-single-48k-p34` | +0.2188 | 11.2× | −0.0365 | −0.0319 | **gate: not a result** — material alone, against all 34 planes |
| `72k-single-48k-p26a` | 1.4651 | 0.4170 | 0.2079 | `72k-single-48k-p26` | −0.2114 | 10.8× | +0.0475 | +0.0203 | **gate: result** — the attack maps carry it |
| `72k-single-48k-p26a` | 1.4651 | 0.4170 | 0.2079 | `72k-single-48k-p34` | +0.0114 | 0.58× | +0.0100 | −0.0119 | **gate: inside the spread** — the maps alone match all 34 on KL |
| `72k-ladder-48k-c6` | 1.4792 | 0.4145 | 0.1954 | `72k-single-48k` | +0.0076 | 0.39× | +0.0045 | −0.0230 | **gate: inside the spread** |
| `72k-ladder-48k-c3` | 1.5018 | 0.4040 | 0.2214 | `72k-single-48k` | +0.0302 | 1.6× | −0.0060 | +0.0030 | **gate: not a result** — KL rises 1.6 spreads |
| `792k-single-2880k-recipe` | 1.3664 | 0.4080 | 0.2245 | `792k-slow-2880k` | +0.1992 | 5.1× | −0.0435 | −0.0264 | **gate: not a result** — the recipe costs |
| `792k-ladder-2496k` | 1.2275 | 0.4290 | 0.2366 | — | — | — | — | — | reference: the six-cycle ladder at 2,496,000 samples |
| `792k-slow-2880k` | 1.1672 | 0.4515 | 0.2509 | — | — | — | — | — | reference: the best line |
| `792k-slow-2880k` | 1.1672 | 0.4515 | 0.2509 | `792k-ladder-2496k` | −0.0603 | 1.55× | +0.0225 | +0.0143 | **gate: result** — the slow tail pays: the same ladder, one more cycle, and all three columns rise |
| `full-792k-checks` | 0.9996 | 0.5060 | 0.2859 | `792k-slow-2880k-p34` | −0.0256 | 0.66× | +0.0105 | +0.0070 | **gate: inside the spread** — the checks group adds nothing the spread can see at this budget |
| `full-792k-checks` | 0.9996 | 0.5060 | 0.2859 | `792k-slow-2880k` | −0.1676 | 4.3× | +0.0545 | +0.0350 | **gate: result** — over the 26-plane line, and it is the cheapest of the two additions |
| `full-792k-wide` | 1.0363 | 0.4870 | 0.2731 | `792k-slow-2880k-p34` | +0.0111 | 0.29× | −0.0085 | −0.0058 | **gate: inside the spread** — capacity at samples falls on all three columns |
| `full-792k-loop` | 1.0493 | 0.5015 | 0.2748 | `792k-slow-2880k-p34` | +0.0241 | 0.62× | +0.0060 | −0.0041 | **gate: inside the spread** — the tied second pass does not pay at this budget |
| `72k-single-48k-discovered` | 1.4011 | 0.4270 | 0.2253 | `72k-single-48k-plain` | −0.0624 | 3.2× | +0.0100 | +0.0090 | **gate: result** — the three check planes, and all three columns rise |
| `full-792k-see` | 0.9928 | 0.4980 | 0.2885 | `792k-slow-2880k-p34` | −0.0324 | 0.83× | +0.0025 | +0.0096 | **gate: inside the spread** — 0.0065 short of the spread |
| `full-792k-discovered` | 0.9969 | 0.4990 | 0.2888 | `792k-slow-2880k-p34` | −0.0283 | 0.73× | +0.0035 | +0.0099 | **gate: inside the spread** — all three columns rise, KL short of the spread |
| `72k-single-48k-composed` | 1.3798 | 0.4360 | 0.2263 | `72k-single-48k-plain` | −0.0837 | 4.3× | +0.0190 | +0.0100 | **gate: result** — the four groups together beat every single group |
| `full-792k-composed` | 0.9660 | 0.5155 | 0.2969 | `792k-slow-2880k-p34` | −0.0592 | 1.52× | +0.0200 | +0.0180 | **gate: result** — the four groups compose, and this is the best line measured |
| `72k-single-48k-hanging` | 1.4901 | 0.4190 | 0.2182 | `72k-single-48k-plain` | +0.0266 | 1.36× | +0.0020 | +0.0019 | **gate: not a result** — loose pieces cost |
| `72k-single-48k-safe` | 1.4708 | 0.4170 | 0.2183 | `72k-single-48k-plain` | +0.0073 | 0.37× | +0.0000 | +0.0020 | **gate: inside the spread** |
| `72k-single-48k-rookfile` | 1.4761 | 0.4150 | 0.2192 | `72k-single-48k-plain` | +0.0126 | 0.65× | −0.0020 | +0.0029 | **gate: inside the spread** |
| `72k-single-48k-passed` | 1.4738 | 0.4080 | 0.2148 | `72k-single-48k-plain` | +0.0103 | 0.53× | −0.0090 | −0.0015 | **gate: inside the spread** |
| `72k-single-48k-composedmob` | 1.3808 | 0.4285 | 0.2329 | `72k-single-48k-composed` | +0.0010 | 0.05× | −0.0075 | +0.0066 | **gate: inside the spread** |
| `72k-single-48k-composed-6l` | 1.3758 | 0.4340 | 0.2233 | `72k-single-48k-composed` | −0.0040 | 0.21× | −0.0020 | −0.0030 | **gate: inside the spread** |
| `72k-single-48k-composed-dff1024` | 1.3752 | 0.4410 | 0.2263 | `72k-single-48k-composed` | −0.0046 | 0.24× | +0.0050 | +0.0000 | **gate: inside the spread** |
| `72k-single-48k-composed-la64` | 1.1434 | 0.4760 | 0.2722 | `72k-single-48k-composed` | −0.2364 | 12.1× | +0.0400 | +0.0459 | **gate: result** — the search in the loop beats every input plane by an order of magnitude |
| `full-792k-composed-la64` | 0.9554 | 0.5325 | 0.2920 | `full-792k-composed` | −0.0106 | 0.27× | +0.0170 | −0.0049 | **gate: inside the spread** — search buys speed, the ceiling moves 0.27× |
| `full-792k-composed-seed2` | 0.9531 | 0.5165 | 0.2992 | `full-792k-composed` | −0.0129 | 0.33× | +0.0010 | +0.0023 | **gate: inside the spread** — the 40-plane seed draw |
| `full-792k-composed-seed3` | 0.9506 | 0.5240 | 0.2988 | `full-792k-composed` | −0.0154 | 0.40× | +0.0085 | +0.0019 | **gate: inside the spread** — the 40-plane seed draw |
| `full-792k-composed-wide` | 0.9662 | 0.5245 | 0.3003 | `full-792k-composed` | +0.0002 | 0.005× | +0.0090 | +0.0034 | **gate: inside the spread** - at 6.08M samples capacity buys top-1, not KL
| `full-792k-composed-wide-ladder` | 0.9441 | 0.5230 | 0.3061 | `full-792k-composed` | −0.0219 | 0.56× | +0.0075 | +0.0092 | **gate: inside the spread** — the wide arm run alone at 5.76M samples, the lowest KL measured |
| `full-792k-composed-wide-clean` | 1.1070 | 0.4735 | 0.2944 | `full-792k-composed` | +0.1410 | 3.6× | −0.0420 | −0.0025 | **gate: not a result** — the alone chain with a sawtooth schedule; the schedule, not the constraint, is what costs |
| `full-792k-composed-la64-full` | 0.8804 | 0.5540 | 0.3193 | `full-792k-composed` | −0.0856 | 2.2× | +0.0385 | +0.0224 | **gate: result** — search in the loop at the full recipe is the best line by 2.2 spreads |
The `72k-single-48k-la8` row is the shape the rule exists for: its top-1 and
overlap both *rise*, 0.0375 and 0.0164, and it is still not a result, because KL
rose by 1.8 spreads. One column cannot carry a verdict here; three are required,
and they disagree.

## What the gate cannot do

It blocks one failure — hedging toward the teacher's tail — and nothing else. It
is not a strength measure: a move can score better on all three columns and still
play worse. The match harness answers that separately and is no longer missing:
`docs/runs/strength-compare/` holds 200 games each against Stockfish skill 0 at
20 ms, and it is read beside the gate, never inside it. `full-792k-see` scored
0.300 (46W 28D 126L) and `792k-slow-2880k-p34` 0.207 (33W 17D 150L), a gap of
about 2.2 standard errors in favour of the arm with the lower KL. So "result"
still means "moved the three measured numbers the right way"; the match is what
says whether that moved play, and here it did not contradict it.
