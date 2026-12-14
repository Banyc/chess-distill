# Five plane groups, screened at 48,000 samples

Each arm is the facts encoding plus one group appended after the 34 base
planes, selected by the encoding and run with the same recipe, path and budget
as `72k-single-48k-plain`. The control is that arm, kl 1.4635; the tolerance is
the four-run 48k spread measured here, 0.0195.

| arm | planes | kl | Δ vs control | ×spread | top-1 | overlap | gate |
|---|---|---|---|---|---|---|---|
| `72k-single-48k-discovered` | 37 | **1.4011** | −0.0624 | 3.2× | 0.4270 | 0.2253 | result: all three rise, the best screen here |
| `72k-single-48k-checks` | 36 | 1.4094 | −0.0541 | 2.8× | 0.4155 | 0.2242 | bought by hedging: top-1 falls with the KL |
| `72k-single-48k-see` | 35 | 1.4423 | −0.0212 | 1.09× | 0.4260 | 0.2236 | result: clears all three |
| `72k-single-48k-king` | 36 | 1.4662 | +0.0027 | 0.14× | 0.4145 | 0.2214 | inside the spread |
| `72k-single-48k-rays` | 42 | 1.4827 | +0.0192 | 0.99× | 0.4070 | 0.2235 | inside the spread |
| `72k-single-48k-pins` | 35 | 1.4921 | +0.0286 | 1.47× | 0.4085 | 0.2156 | not a result: KL rises |

- **The discovered half is what the check group needed.** `discovered` adds a
  third plane to `checks` — the side-to-move pieces whose departure uncovers a
  check on the opposing king — and it is the only screen whose KL gain and both
  agreement columns rise together: 1.4011, top-1 +0.0100, overlap +0.0090, 3.2×
  the spread. Two planes of check geometry bought the KL by flattening; the
  third buys it by ranking better.
- **The enemy king's attack zone pays.** `checks` adds two planes — whether the
  side to move is in check, and the squares from which the enemy king can be
  attacked — and moves KL 2.77 spreads for 128 parameters per plane. Its top-1
  dips 0.0015 while overlap rises 0.0079, so the gate records it as `bought by
  hedging`: the KL is bought by flattening the peak toward the teacher's tail,
  and a column that falls cannot be licensed by one that rises.
- **Capture values pay, cleanly.** `see`, one plane of swap-list value per
  square, clears all three gates: KL −0.0212, top-1 +0.0090, overlap +0.0073.
  It is the first arm with no caveat; `discovered` is the second and the larger.
- **Pins lose.** The one group aimed at the tied-loop hypothesis is the worst of
  the five (+0.0286) — handing over the pinned squares does not buy what two
  tied passes failed to.
- **Rays cost the most and pay nothing.** Eight planes, the widest encoding,
  inside the spread on the wrong side.

![the five groups against the plain control](figures/fig-claim-groups.svg)

## What this does not settle

One seed per arm, screened at 0.67 epochs. `checks` moves KL furthest but the
rule records it as bought by hedging. The gate makes two arms results -
`discovered` (all three columns up, 3.2× the spread) and `see` (all three up,
1.09×) - and both are carried to the top budget. `checks` was carried as well,
to see whether its 48,000-sample hedging reading survives the bigger budget; its
recovery of top-1 at 2.88M samples does not retroactively make the screen a
result.

## Where `checks` gains

The bucket table (`eval --buckets 4`) says the gain is not uniform: comparing
`72k-single-48k-checks` with the control at the same budget, kl falls in the
three sharper quartiles and barely moves in the flattest.

| teacher H | control kl | checks kl | Δ |
|---|---|---|---|
| 0.1705 | 1.4175 | 1.3088 | −0.1087 |
| 0.8224 | 1.3865 | 1.3165 | −0.0700 |
| 1.1831 | 1.4524 | 1.4122 | −0.0402 |
| 1.3476 | 1.5976 | 1.6000 | +0.0024 |

That is the shape the group was chosen for: the enemy king's attack zone is a
fact about decided positions, and it pays where the teacher is decided. It does
nothing for the ambiguous tail, where the remaining error is not about checks.

![control and checks against teacher entropy](figures/fig-checks-buckets.svg)

## The two encoded arms at the full recipe

Both gate results were carried to 792k × 2.88M and scored against the 34-plane
line (`792k-slow-2880k-p34`: 1.0252, top-1 0.4955, overlap 0.2789).

| arm | planes | kl | Δ vs 34-plane | ×spread | top-1 | overlap | gate |
|---|---|---|---|---|---|---|---|
| `full-792k-see` | 35 | **0.9928** | −0.0324 | 0.83× | 0.4980 | 0.2885 | inside the spread: all three rise |
| `full-792k-discovered` | 37 | 0.9969 | −0.0283 | 0.73× | 0.4990 | 0.2888 | inside the spread: all three rise |

Neither separates from the 34-plane line by the 0.0389 gate: `see` lands 0.0065
short and `discovered` 0.0106 short, both with top-1 and overlap above the
reference. Both move all three columns the right way and both sit inside the spread;
the composed encoding measured later is the only top-budget arm that beats it, and
`docs/runs/full-792k-composed/run.txt` is the record that does so. The
honest summary is that the encoded planes keep paying after 2.88M samples but by
less than one seed's spread, so the effect is real in direction and unproven in
size.
