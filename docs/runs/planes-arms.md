# One-ply planes: the arm

`encode/planes.rs` was extended from 26 planes to 34: squares attacked by each
side, squares attacked by each side's pawns, the side-to-move's mobility per
square, its attacked pieces, the opponent's attacked pieces, and the material
balance. Nothing else changed — same corpus, same schedule, same batch, same
budget — so a difference is the eight planes and the unseeded initialisation.

| arm | planes | samples | steps | holdout KL (d10) | overlap | top-1 | value | train kl, last 200 |
|---|---|---|---|---|---|---|---|---|
| `72k-single-48k-p26` | 26 | 48,000 | 1,500 | 1.6765 | 0.1876 | 0.3695 | 0.6949 | 1.6144 |
| `72k-single-48k-p34` | 34 | 48,000 | 1,500 | **1.4537** | 0.2198 | 0.4070 | 0.1472 | 1.3654 |

- **0.2228 nats**, 5.7× the 0.0389 spread measured at 792k samples. The arms
  also separate early: at step 200 the training `kl` column reads 2.1861 against
  1.8093, and the gap is still there in the final 200-step mean (1.6144 against
  1.3654).
- The **value head** moves most: 0.6949 → 0.1472. Material and attack maps are
  value information by construction, so this is the expected direction.
- Both arms score *worse* on `holdout-d8-2k` than on `holdout-d10-2k` (arm 26:
  1.6934, arm 34: 1.4697), which repeats what `holdout-teacher-scored/` found on
  the 792k checkpoint: the scoring teacher's depth is not what the number is
  about.

![26 planes against 34 at 48,000 samples](figures/fig-claim-facts.svg)

## What this does not settle

One seed per arm, and the initialisation is unseeded (`Var::randn`, no seed API
in candle 0.11), so this is a single pair. The effect is 5.7× the largest spread
measured anywhere in this repository, but the spread at 48,000 samples has never
been measured. The mechanism is also unattributed: eight planes went in at once,
and the value head's movement says most of the gain could be the material and
attack planes rather than the mobility and threat planes.

Next, in order: the same pair at the 192,000-sample shape (where `72k-ladder-192k`
gives a reference line of 1.6281), a second pair for a spread at this budget, and
then one plane group at a time if the effect holds.

Reproduce: `chess-distill train --data data/corpus-72k --model-config
configs/model/default.toml --train-config docs/runs/arm-{26,34}-plane/train.toml
--out checkpoints/arm-{26,34}-plane`, then `eval --data data/holdout-d10-2k`.
