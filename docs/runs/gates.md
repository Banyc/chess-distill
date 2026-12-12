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
| 792,000 positions | **0.0389** | `792k-ladder-2496k` against `-seed2` |
| 48,000 samples | **0.0195** | four `plain` runs on one path: `72k-single-48k-plain` 1.4635 and `72k-single-48k-seed{1,2,3}` 1.4652, 1.4776, 1.4830. Four draws make the range a lower bound on the spread |

The gate uses the spread measured at the budget the arm ran at: **0.0195** at
48,000 samples, **0.0389** at 792,000. Four draws at 48,000 keep that range a
lower bound, so an arm whose difference lands between 0.0195 and 0.0389 is
reported as `suggestive` with both numbers named, never as a result.

## The arms, read through the gate

ΔKL is **signed so that positive means worse** than the reference. Six columns,
one row per measured arm; the two reference rows carry no verdict.

| arm | KL | top-1 | overlap | reference | ΔKL | × spread | Δ top-1 | Δ overlap | gate verdict |
|---|---|---|---|---|---|---|---|---|---|
| `72k-single-48k-p26` | 1.6765 | 0.3695 | 0.1876 | `72k-single-48k-p34` | +0.2228 | 5.7× | −0.0375 | −0.0322 | **gate: result** — eight one-ply planes pay |
| `72k-single-48k-p34` | 1.4537 | 0.4070 | 0.2198 | — | — | — | — | — | reference: the 34-plane encoding |
| `72k-single-48k` | 1.4716 | 0.4100 | 0.2184 | — | — | — | — | — | reference: no lookahead, 34 planes |
| `72k-single-48k-la8` | 1.5065 | 0.4475 | 0.2348 | `72k-single-48k` | +0.0349 | 0.9× | +0.0375 | +0.0164 | **gate: not a result** — KL rises |
| `72k-single-48k-la64` | 1.2619 | 0.4610 | 0.2580 | `72k-single-48k` | −0.2097 | 5.4× | +0.0510 | +0.0396 | **gate: result** — breadth pays, and it is search |
| `72k-single-48k-la8p2` | 1.4775 | 0.4555 | 0.2407 | `72k-single-48k` | +0.0059 | 0.15× | +0.0455 | +0.0223 | **gate: inside the spread** |
| `72k-single-48k-la64-plain` | 1.5976 | 0.3905 | 0.1514 | `72k-single-48k` | +0.1260 | 3.2× | −0.0195 | −0.0670 | **gate: not a result** — removing the search costs more than never having it |
| `72k-single-48k-dist8` | 1.4831 | 0.4105 | 0.2190 | `72k-single-48k` | +0.0115 | 0.30× | +0.0005 | +0.0006 | **gate: inside the spread** — the plain path costs nothing, the gain is unmeasured |
| `72k-single-48k-sym` | 1.4871 | 0.4195 | 0.2183 | `72k-single-48k` | +0.0155 | 0.40× | +0.0095 | −0.0001 | **gate: inside the spread** — no overfitting at 0.67 epochs to relieve |
| `72k-single-48k-p26m` | 1.6725 | 0.3705 | 0.1879 | `72k-single-48k-p26` | −0.0040 | 0.10× | +0.0010 | +0.0003 | **gate: inside the spread** — material does nothing for the policy |
| `72k-single-48k-p26a` | 1.4651 | 0.4170 | 0.2079 | `72k-single-48k-p26` | −0.2114 | 5.4× | +0.0475 | +0.0203 | **gate: result** — the attack maps carry it |
| `72k-single-48k-p26a` | 1.4651 | 0.4170 | 0.2079 | `72k-single-48k-p34` | +0.0114 | 0.29× | +0.0100 | −0.0119 | **gate: inside the spread** — the maps alone match all 34 on KL |
| `72k-ladder-48k-c6` | 1.4792 | 0.4145 | 0.1954 | `72k-single-48k` | +0.0076 | 0.20× | +0.0045 | −0.0230 | **gate: inside the spread** |
| `72k-ladder-48k-c3` | 1.5018 | 0.4040 | 0.2214 | `72k-single-48k` | +0.0302 | 0.78× | −0.0060 | +0.0030 | **gate: inside the spread** |
| `792k-single-2880k-recipe` | 1.3664 | 0.4080 | 0.2245 | `792k-slow-2880k` | +0.1992 | 5.1× | −0.0435 | −0.0264 | **gate: not a result** — the recipe costs |
| `792k-slow-2880k` | 1.1672 | 0.4515 | 0.2509 | — | — | — | — | — | reference: the best line |

The `72k-single-48k-la8` row is the shape the rule exists for: its top-1 and
overlap both *rise*, 0.0375 and 0.0164, and it is still not a result, because KL
rose by 0.9 spreads. One column cannot carry a verdict here; three are required,
and they disagree.

## What the gate cannot do

It blocks one failure — hedging toward the teacher's tail — and nothing else. It
is not a strength measure: a move can score better on all three columns and still
play worse, and nothing in this repository measures play yet. A Stockfish match
harness is the missing half, deliberately deferred; until it exists, "result"
means "moved the three measured numbers the right way", not "plays better".
| `72k-single-48k-pins` | 1.4921 | 0.4085 | 0.2156 | `72k-single-48k-plain` | +0.0286 | 1.47× | −0.0085 | −0.0007 | **gate: not a result** — KL rises |
| `72k-single-48k-checks` | 1.4094 | 0.4155 | 0.2242 | `72k-single-48k-plain` | −0.0541 | 2.77× | −0.0015 | +0.0079 | **gate: result** — top-1 flat within noise |
| `72k-single-48k-see` | 1.4423 | 0.4260 | 0.2236 | `72k-single-48k-plain` | −0.0212 | 1.09× | +0.0090 | +0.0073 | **gate: result** — all three clear |
| `72k-single-48k-king` | 1.4662 | 0.4145 | 0.2214 | `72k-single-48k-plain` | +0.0027 | 0.14× | −0.0025 | +0.0051 | **gate: inside the spread** |
| `72k-single-48k-rays` | 1.4827 | 0.4070 | 0.2235 | `72k-single-48k-plain` | +0.0192 | 0.99× | −0.0100 | +0.0072 | **gate: inside the spread** |
