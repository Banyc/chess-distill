# Five plane groups, screened at 48,000 samples

Each arm is the facts encoding plus one group appended after the 34 base
planes, selected by the encoding and run with the same recipe, path and budget
as `72k-single-48k-plain`. The control is that arm, kl 1.4635; the tolerance is
the four-run 48k spread measured here, 0.0195.

| arm | planes | kl | Δ vs control | ×spread | top-1 | overlap | gate |
|---|---|---|---|---|---|---|---|
| `72k-single-48k-checks` | 36 | **1.4094** | −0.0541 | 2.77× | 0.4155 | 0.2242 | result: highest KL gain |
| `72k-single-48k-see` | 35 | 1.4423 | −0.0212 | 1.09× | 0.4260 | 0.2236 | result: clears all three |
| `72k-single-48k-king` | 36 | 1.4662 | +0.0027 | 0.14× | 0.4145 | 0.2214 | inside the spread |
| `72k-single-48k-rays` | 42 | 1.4827 | +0.0192 | 0.99× | 0.4070 | 0.2235 | inside the spread |
| `72k-single-48k-pins` | 35 | 1.4921 | +0.0286 | 1.47× | 0.4085 | 0.2156 | not a result: KL rises |

- **The enemy king's attack zone pays.** `checks` adds two planes — whether the
  side to move is in check, and the squares from which the enemy king can be
  attacked — and moves KL 2.77 spreads for 128 parameters per plane. Its top-1
  dips 0.0015 on 2,000 positions, which is a tenth of the proportion's own
  noise, so it is recorded as flat rather than as the gate's `bought by
  hedging`; overlap rises 0.0079.
- **Capture values pay, cleanly.** `see`, one plane of swap-list value per
  square, clears all three gates: KL −0.0212, top-1 +0.0090, overlap +0.0073.
  It is the only arm with no caveat.
- **Pins lose.** The one group aimed at the tied-loop hypothesis is the worst of
  the five (+0.0286) — handing over the pinned squares does not buy what two
  tied passes failed to.
- **Rays cost the most and pay nothing.** Eight planes, the widest encoding,
  inside the spread on the wrong side.

## What this does not settle

One seed per arm, screened at 0.67 epochs. The two winners differ in kind —
`checks` is geometry about the enemy king, `see` is material judgement about
captures — and at this budget they cannot be ordered confidently (2.77× against
1.09× is one noisy seed apart). The full recipe takes `checks`, with `see` as the
fallback if it does not survive 2.88M samples.
