# chess-distill

A chess move policy in Rust, distilled from Stockfish. A transformer encoder
reads the 64 squares of a position as tokens and emits one logit per legal
move and one value for the side to move; the training objective is the cross
entropy between the model's softmax over the legal moves and the distribution
Stockfish's MultiPV search induces over its best lines, plus the squared error
of the value against the teacher's score.

```
generate ──▶ data/shard-*.cdst ──▶ train ──▶ checkpoints/<run>/final ──▶ play (UCI)
  Stockfish        positions +          cross entropy + value MSE   argmax over
  MultiPV          teacher scores       + AdamW                     legal moves
```

## Quickstart

```sh
cargo build --release

# 1. Label positions with Stockfish (it must be on PATH or passed explicitly).
cargo run --release -- generate \
    --stockfish /usr/games/stockfish \
    --positions 200000 --depth 12 --multipv 4 --out data

# 2. Train on the shards.
cargo run --release -- train --data data --out checkpoints/run

# 3. Play: a UCI engine on stdin/stdout.
cargo run --release -- play --checkpoint checkpoints/run/final
```

`play` speaks UCI (`uci`, `isready`, `position`, `go`, `quit`), so any chess GUI
or `cutechess-cli` can drive it. There is no search: `go` applies a decoding
rule to the policy and answers at once, the highest legal logit by default and
one draw from the policy softmax with `--temperature`.

## Layout

```
src/
  board/          positions (Shakmaty) and the integer index of a move
    position.rs   FEN, legal moves, terminal positions
    mv.rs          index = ((from·64 + to)·5 + promotion), 20480 outputs
  encode/
    planes.rs     the placement and facts encodings, one plane per square
  teacher/
    uci.rs        the Stockfish process, MultiPV lines, PV moves
    distribution.rs  scores → probabilities (softmax over centipawns)
  data/
    shard.rs      the on-disk format, writer and reader
    sample.rs     record → planes + legal mask + target; batching
    loader.rs     batches out of a shard directory
    generate.rs   random games, Stockfish labels, shard rollover
  model/
    config.rs     d_model, n_layers, n_heads, d_ff
    dense.rs      dense layer and RMSNorm, parameters as Vars
    embed.rs      planes → one token per square + position embedding
    attention.rs  multi-head self-attention over the 64 tokens
    encoder.rs    pre-norm encoder layers, residual stream
    head.rs       square pairs → one logit per legal move
    value.rs      pooled tokens → one number in [-1, 1]
  train/
    loss.rs       per-position softmax, cross entropy, entropy, overlap, value MSE
    schedule.rs   warm-up then cosine decay
    mod.rs        the step loop, AdamW, checkpointing
  play/
    engine.rs     the UCI loop
  main.rs         generate / train / play
configs/          model shape and training hyperparameters
docs/             the design and the objective
```

## Configuration

`configs/model/default.toml` sets the network width and depth;
`configs/train/default.toml` sets batch size, step count, learning rate and
checkpoint cadence. Both are passed to `train`; `play` reads the copy stored
next to the weights, so a checkpoint always carries its own shape.

## Status

Implemented: the whole path above — teacher labelling, shard I/O, the
transformer, the cross-entropy loss over each position's legal moves, a value
head trained against the teacher's score, AdamW training with a warm-up and
cosine schedule, checkpoint save/load, and the UCI loop.

`docs/gpu.md` records the GPU route: burn and Vulkan on the Radeon 780M, 1.55×
the 16-thread CPU for the b-data configuration with the same holdout line.

`docs/runs/` holds the measured comparison of steps, data volume and capacity:
at 192,000 training samples, six times the corpus is worth 35× what 2.78× the
parameters is, and the numbers to plan the next run against are recorded there.

Not implemented, and not needed to reproduce the idea:

- a stronger position source than random play (self-play or a PGN corpus would
  only change what `generate` feeds to Stockfish);
- search at inference time: `play` is a single forward pass;
- dropout, data augmentation and symmetry augmentation.

CPU is the default device. `cuda` and `metal` are selected with `--device`, but
need the matching Candle feature enabled in `Cargo.toml`.

## License

GPL-3.0-or-later. The rules are taken from Shakmaty, which is GPL-3.0-or-later,
so a binary that links it is bound by the same terms.
